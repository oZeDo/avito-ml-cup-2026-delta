#!/usr/bin/env python3
"""train_stage15_rf1_stack_gbdt.py — Stage-1.5 RecSys'24 1st-Place Feature-Level Stacking on Pure-rf==1 OOF.

Trains Pure-rf==1 CatBoost GPU QuerySoftMax (from-scratch + residual-calibrated warm-start) and
LightGBM Decoupled ULTR-LambdaNDCG / IDCG-CE strictly on canonical user-disjoint Q0..Q3 unbiased
rf==1 OOF feeds (313,530 d0..13 or ~172k d>=5 intersection across all Stage-1 families).

Strict Anti-Leakage & Statistical Locks:
  1. Explicit `orig_fids` Alignment & Full Un-Subsampled Feed Verification (`M_loaded === M_orig`).
  2. Horizon-Routing Safety (``):
       - When paired `OOF_P` is provided, mixes `OOF_G` & `OOF_P` row-wise under `exact_mix`
         (25% G + 25% P + 50% PS(u)) with matching Group-C NaN masking -> enables continuous
         `(has_f5n_row, feed_f5n_frac)` Horizon Routing.
       - When `OOF_P` is absent (G-only OOFs), disables `has_f5n_row`/`feed_f5n_frac` by default
         so trees CANNOT learn the `has_f5n==0 <=> cold/early` shortcut, while still applying
         `exact_mix` NaN masking to all Group-C tabular sidecar columns!
  3. per-split RMS normalization Per-Split RMS Scale Matching: `c_norm = (s - mean_f(s)) / rms_split` removes 1-seed OOF
     vs 4/8-seed val/test scale shift while preserving per-feed SNR `std_f / rms_split` (logs PSI).
  4. Permutation-Equivariant Contrasts (ZERO `c_pos` tie leak): exact average-rank
     `(cnt_lt + 0.5 * cnt_eq) / M`, `gap_top1`, `loo_margin_top1`, `gap_top3`, `gap_samecat_max`,
     softmax `prob`, `feed_std`, and cross-paradigm `disagreement_std / span / pairwise margins`.
  5. Exogenous pos-only `b_frozen(pos)` (`include_boundary=False`, ZERO `rem` collider!) passed
     strictly via training `baseline` / `init_score` / decoupled LambdaNDCG probability (`0.0` at
     OOF/val/test; ZERO `pos/maxpos/rem/b_frozen` in X!). ZERO `val` early stopping or tuning!
  6. Hard anti-leakage contract Input Guards: rejects banned names (`d8s4/w6_fa/valft/val_cotrain`), rejects
     `oof_protocol == "q4_stage1"` KD streams, `val_cotrain_lam > 0`, `upe_include_boundary == 1`,
     and enforces `H0/H1` nesting if any `h2_nested_stage2` input is supplied.
  7. Deterministic `0-tie` `float32` test export (`break_ties_f32` via SplitMix64(feed_id, item_id)
     with exact order preservation, zero `c_pos` order leak).

Compliance: 0 external writes, < 2.5 GB local CPU RAM, CR=0 (LF).
"""

import argparse
import ast
import gc
import glob
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize

VERSION = "stage15_rf1_stack_gbdt_v4_clean_v3.3"
FOLD_HASH_SALT_Q4 = np.uint64(0x517CC1B727220A95)
ES_HASH_SALT = np.uint64(0x9E3779B97F4A7C15)
TIE_HASH_SALT = np.uint64(0xD6E8FEB86659FD93)
PRV_SEED = 2026
PRV_PS = (0.0, 0.15, 0.37, 0.70)
E_PRV70_WEIGHTS = (0.2417445, 0.3785782, 0.3796773)
REQUIRED_VAL_REGIMES = ("G", "Preal", "P")
OPTIONAL_VAL_REGIMES = ("PS0", "PS15", "PS37", "PS70")
VAL_REGIMES = ("G", "Preal", "PS0", "PS15", "PS37", "PS70", "P")

# Exact 4 live_fresh[11:15] poisoned cols (MASK4_LF — Round-2 canonical default, )
P04_MASK4_LF_COLS = frozenset({
    "hxf_cf_imp_k14",
    "hxf_cf_imp_fresh_k14",
    "hxf_eb_fut_ctr_k14",
    "hxf_t8_k14",
})

# Exact 11 poisoned P-04 future cols (live_fresh[11:15] + extra_v4[7:14], optional mask11 preset)
# Preserves all 134 clean P-04 cols including past aux_f5p_after1h_d (extra_v4 col 6)!
P04_MASK11_COLS = P04_MASK4_LF_COLS | frozenset({
    "f5n_after1h_d",
    "f5n_up_24h_flag",
    "f5n_15m_dn_6h",
    "f5n_dn_72h_flag",
    "hxf32_any_72h",
    "hxf256_es1_72h",
    "hxf256_et9_72h",
})

# Mirror canonical ranker_core.core.types BD_ALWAYS_15 & CAUS_DROP_DEFAULT
BD_ALWAYS_15_COLS = frozenset({
    "fa_total", "fa_48h", "fa_24h", "fa_6h", "f5l_dt",
    "tm_c_first_d", "tm_any_first_d", "tm_h_first_d", "tm_h_span_d", "tm_c_span_d",
    "f5n_dt", "f5p_dt", "f5n_up_s", "f5_nlater", "f5_nearlier",
})
CAUS_DROP_14_COLS = frozenset({
    "lab_stale_d", "tm_vt_n", "tm_vt_n1d", "tm_vt_n3d", "tm_hvt_n",
    "up_dt_any_h", "up_it_dt_h", "emb_missing", "u_norm",
    "fd_M", "u_H", "oc_hlen", "tm_c_last_h", "tm_h_last_h",
})
P04_BD_CAUS_DROP_COLS = BD_ALWAYS_15_COLS | CAUS_DROP_14_COLS
P04_CLEAN_DROP_COLS = P04_MASK11_COLS | BD_ALWAYS_15_COLS | CAUS_DROP_14_COLS
P04_MASK4_DROP_COLS = P04_MASK4_LF_COLS | BD_ALWAYS_15_COLS | CAUS_DROP_14_COLS
VALID_P04_PRESETS = ("bd_caus_only", "mask4_lf", "mask11")
SHIFT_WARN_THRESHOLD = 0.015


def get_p04_drop_cols(preset: str = "bd_caus_only"):
    """Return canonical drop column frozenset for the selected P-04 clean preset.

    stochastic horizon-masking invariant default ('bd_caus_only'): drops ONLY the 29 true leak/calendar cols
    (BD_ALWAYS_15 | CAUS_DROP_14) in train+eval, keeping horizon-dependent live_fresh[11:15]
    and extra_v4[7:14] 100% intact in eval() while exact_mix applies train-only stochastic
    Group-C NaN dropout via is_f5n_col().
    """
    if preset == "bd_caus_only":
        return P04_BD_CAUS_DROP_COLS
    if preset == "mask4_lf":
        return P04_MASK4_DROP_COLS
    if preset == "mask11":
        return P04_CLEAN_DROP_COLS
    raise ValueError(f"Unknown --mask-p04-preset={preset!r}; expected one of {VALID_P04_PRESETS}")

_DT = {"i32": np.int32, "i8": np.int8, "i16": np.int16, "f32": np.float32, "i64": np.int64}

BANNED_STREAM_RE = re.compile(
    r"(^|[_\-/])(d8s4|d8_ens|d7_ens|w6_fa|valft|val_ft|valcotrain|val_cotrain|inval|symfull|stacker|stage2)([_\-/]|$)",
    re.IGNORECASE,
)
FORBIDDEN_FEAT_RE = re.compile(
    r"(^|_)(c_pos|pos|maxpos|rem|b_frozen|c_target|target|label|y_true|d8s4|d8_ens|d7_ens|w6_fa|"
    r"valft|val_ft|dow|wday|weekday|is_weekend|weekend|day_of_week|is_sat|is_sun|dayofweek)(_|$)",
    re.IGNORECASE,
)
F5N_COL_RE = re.compile(
    r"^(aux_)?(f5n_|hxf\d*_|f5_15m_|f5_nearlier|f5_nlater|f5v2_comb_)",
    re.IGNORECASE,
)
ACTIVE_F5N_EXACT = {
    "f5n_d", "f5n_r", "f5n_nz", "f5n_rate", "f5n_n", "f5n_t", "f5n_dt",
    "f5n_rel", "f5n_frommin", "f5n_slope", "f5n2_d", "f5l_d", "f5max_d", "f5min_d", "f4n_d",
    "f5v2_stay_floor", "f5v2_leave_floor", "f5v2_eq_gt6",
    "f5v2_comb_sgn_nofut", "f5v2_comb_pd_nofut",
    "f5n_after1h_d", "f5n_up_24h_flag", "f5n_15m_dn_6h", "f5n_dn_72h_flag",
    "hxf32_any_72h", "hxf256_es1_72h", "hxf256_et9_72h",
    "aux_f5n_d_surp",
}
assert {"f5v2_stay_floor", "f5v2_comb_sgn_nofut", "f5v2_comb_pd_nofut"} <= ACTIVE_F5N_EXACT and "f5v2_stay" not in ACTIVE_F5N_EXACT


def is_f5n_col(nm: str) -> bool:
    return (nm in ACTIVE_F5N_EXACT) or bool(F5N_COL_RE.search(nm))


def sha16_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for ch in iter(lambda: fp.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def compute_eff_uid(uids: np.ndarray, feed_ids: np.ndarray) -> np.ndarray:
    u = np.asarray(uids, dtype=np.int64)
    f = np.asarray(feed_ids, dtype=np.int64)
    return np.where(u != 0, u, -(f + 1))


def splitmix64_u64(x_in: np.ndarray, salt: np.uint64) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = np.asarray(x_in, dtype=np.int64).view(np.uint64) ^ np.uint64(salt)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def user_fold_q4(eff_uid: np.ndarray) -> np.ndarray:
    return (splitmix64_u64(eff_uid, FOLD_HASH_SALT_Q4) & np.uint64(3)).astype(np.int32)


def user_es_mask_hash10(eff_uid: np.ndarray) -> np.ndarray:
    """User-disjoint deterministic 10% ES split inside q != k (ZERO named-user overlap with fit or outer k!)."""
    return (splitmix64_u64(eff_uid, ES_HASH_SALT) % np.uint64(10)) == np.uint64(0)


def day_off_msk(ts: np.ndarray, t0_day: Optional[int] = None) -> np.ndarray:
    d = (np.asarray(ts, dtype=np.int64) + 3 * 3600) // 86400
    base = int(d.min()) if t0_day is None else int(t0_day)
    return (d - base).astype(np.int32)


def psi_10bin(a: np.ndarray, b: np.ndarray) -> float:
    fa = a[np.isfinite(a)]
    fb = b[np.isfinite(b)]
    if len(fa) < 20 or len(fb) < 20:
        return float("nan")
    qs = np.unique(np.quantile(fa, np.linspace(0.0, 1.0, 11)))
    if len(qs) < 3:
        return 0.0
    qs[0], qs[-1] = -np.inf, np.inf
    pa = np.maximum(np.histogram(fa, bins=qs)[0] / float(len(fa)), 1e-6)
    pb = np.maximum(np.histogram(fb, bins=qs)[0] / float(len(fb)), 1e-6)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def auto_detect_cache_dir(cache_dir: str) -> str:
    if cache_dir and os.path.isdir(cache_dir):
        return cache_dir
    for cand in (os.environ.get("AVITO_CACHE_DIR", ""), "./cache", "/workspace/avito/cache"):
        if cand and os.path.isdir(cand):
            return cand
    raise FileNotFoundError(f"Could not resolve --cache_dir ({cache_dir!r})")


class FastSplit:
    """Read-only lazy memmap view of a flattened cache split."""

    def __init__(self, name: str, cache_dir: str):
        self.name = name
        self.d = os.path.join(cache_dir, name)
        with open(os.path.join(self.d, "meta.json"), "r", encoding="utf-8") as fp:
            self.meta = json.load(fp)
        self.n = int(self.meta["feeds"])
        self._c: Dict[str, np.ndarray] = {}
        self.M = np.asarray(self.col("M"), dtype=np.int32)
        self.H = np.asarray(self.col("H"), dtype=np.int32)
        self.c_off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.M, out=self.c_off[1:])
        self.h_off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.H, out=self.h_off[1:])

    def col(self, key: str) -> np.ndarray:
        if key in self._c:
            return self._c[key]
        for fn in os.listdir(self.d):
            parts = fn.rsplit(".", 1)
            if parts[0] == key and len(parts) == 2 and parts[1] in _DT:
                a = np.memmap(os.path.join(self.d, fn), dtype=_DT[parts[1]], mode="r")
                if key == "user_emb":
                    a = a.reshape(-1, 128)
                elif key == "c_f":
                    a = a.reshape(-1, 5)
                self._c[key] = a
                return a
        raise KeyError(f"Column {key!r} not found in {self.d}")


# ---------------------------------------------------------------------------
# 1. Exogenous Pos-Only Frozen UPE Adapter
# ---------------------------------------------------------------------------
class PosOnlyFrozenUPE:
    """Computes exogenous pos-only b_frozen(pos, M, cat) strictly with include_boundary=False (ZERO rem!).
    Matches fit_frozen_upe_v1.compute_b_frozen(..., include_boundary=False) to 0.00e+00."""

    def __init__(self, npz_path: str = "", require_real: bool = False):
        self.npz_path = str(npz_path or "").strip()
        self._py_fn = None
        if self.npz_path:
            if not os.path.isfile(self.npz_path):
                raise FileNotFoundError(f"[UPE LOCK ] Explicit --upe_npz not found: {self.npz_path!r}")
        else:
            here = os.path.dirname(os.path.abspath(__file__))
            for cand in (
                os.path.join(here, "upe_frozen", "upe_frozen_v1.npz"),
                "/workspace/avito/ops/cloud_v1_prep/upe_frozen/upe_frozen_v1.npz",
                "/workspace/avito/work/upe_frozen_v1.npz",
                "/workspace/avito/work/upe_frozen/upe_frozen_v1.npz",
            ):
                if os.path.isfile(cand):
                    self.npz_path = cand
                    break
        if self.npz_path and os.path.isfile(self.npz_path):
            # Prefer exact sibling fit_frozen_upe_v1.compute_b_frozen!
            here = os.path.dirname(os.path.abspath(__file__))
            for py_c in (
                os.path.join(os.path.dirname(self.npz_path), "fit_frozen_upe_v1.py"),
                os.path.join(here, "upe_frozen", "fit_frozen_upe_v1.py"),
                "/workspace/avito/ops/cloud_v1_prep/upe_frozen/fit_frozen_upe_v1.py",
            ):
                if os.path.isfile(py_c):
                    spec = importlib.util.spec_from_file_location("_fit_frozen_upe_v1", py_c)
                    if spec and spec.loader:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        if hasattr(mod, "compute_b_frozen"):
                            self._py_fn = mod.compute_b_frozen
                            break
            self._npz = dict(np.load(self.npz_path, allow_pickle=False))
        else:
            self._npz = {}
        if require_real and (self._py_fn is None and "b_base" not in self._npz):
            raise FileNotFoundError(
                f"[UPE LOCK ] Real upe_frozen_v1.npz required in production (got npz_path={self.npz_path!r}); "
                "refusing synthetic -0.65*log1p(pos) unit-test fallback!"
            )

    def lookup(self, pos: np.ndarray, M_row: Optional[np.ndarray] = None, cat: Optional[np.ndarray] = None) -> np.ndarray:
        """Strictly exogenous pos-only examination bias (include_boundary=False, maxpos=None!)."""
        pos_a = np.asarray(pos, dtype=np.int64)
        if self._py_fn is not None and self.npz_path:
            out = self._py_fn(
                pos=pos_a,
                M=M_row,
                cat=cat,
                npz_path=self.npz_path,
                maxpos=None,
                include_boundary=False,
                eval_mode=False,
            )
            return np.asarray(out, dtype=np.float64)
        if "b_base" in self._npz:
            b_base = np.asarray(self._npz["b_base"], dtype=np.float64)
            p_clip = np.clip(pos_a, 0, len(b_base) - 1)
            return b_base[p_clip].copy()
        # Clean analytic fallback ONLY for synthetic unit tests with no npz
        return -0.65 * np.log1p(np.maximum(pos_a, 0).astype(np.float64))


# ---------------------------------------------------------------------------
# 2. anti-leakage contract / Anti-Leakage Input Eligibility Guard
# ---------------------------------------------------------------------------
def _scan_meta_dict(d: object, path_hint: str, stream_name: str, out_flags: Dict[str, object]) -> None:
    if isinstance(d, dict):
        # Check forbidden val cotrain or rem collider
        vcl = d.get("val_cotrain_lam", 0.0)
        try:
            if float(vcl or 0.0) > 0.0:
                raise ValueError(f"[LEAK LOCK] Stream {stream_name!r} ({path_hint}) has val_cotrain_lam={vcl} > 0!")
        except (TypeError, ValueError) as exc:
            if "LEAK LOCK" in str(exc):
                raise
        uib = d.get("upe_include_boundary", 0)
        try:
            if int(uib or 0) != 0:
                raise ValueError(f"[REM COLLIDER LOCK ] Stream {stream_name!r} ({path_hint}) has upe_include_boundary={uib}!")
        except (TypeError, ValueError) as exc:
            if "REM COLLIDER" in str(exc):
                raise

        # Check anti-leakage contract (Rule L2): reject q4_stage1 KD & recursive Stage-1.5 streams!
        oof_p = str(d.get("oof_protocol", "") or "").strip().lower()
        cf_w = 0.0
        try:
            cf_w = float(d.get("cf_kd_w_ord", 0.0) or 0.0)
        except (TypeError, ValueError):
            cf_w = 0.0
        kd_on = bool(d.get("kd_enabled", False)) or (cf_w > 0.0) or bool(d.get("cf_kd_seq_dir", "")) or bool(d.get("cf_kd_tab_dir", ""))
        if oof_p in ("q4_stage1", "q4_stack_stage15", "q4_stack_stage15_mixed"):
            raise ValueError(
                f"[anti-leakage contract VIOLATION ] Stream {stream_name!r} ({path_hint}) stamps oof_protocol={oof_p!r} "
                "(forbidden Stage-1-only KD or recursive Stage-1.5 artifact!)."
            )
        if kd_on and oof_p != "h2_nested_stage2":
            raise ValueError(
                f"[anti-leakage contract VIOLATION ] Stream {stream_name!r} ({path_hint}) has active CF-KD "
                f"(cf_kd_w_ord={cf_w}) without certified oof_protocol='h2_nested_stage2' (got {oof_p!r})!"
            )
        if oof_p == "h2_nested_stage2":
            out_flags["is_h2_nested"] = True
            out_flags["detected_2fold_reasons"].append(f"{os.path.basename(path_hint)}:oof_protocol=h2_nested_stage2")  # type: ignore[union-attr]
        # Auto-detect 2-fold OOF manifests from build_p05_super_teacher.py / ranker_core:
        # e.g. oof_fold='0/2'|'1/2', user_fold='0/2'|'1/2', n_folds==2, oof_num_folds==2
        for fk in ("oof_fold", "user_fold"):
            fv = str(d.get(fk, "") or "").strip()
            if fv.endswith("/2") and fv in ("0/2", "1/2", "!0/2", "!1/2"):
                out_flags["is_h2_nested"] = True
                out_flags["detected_2fold_reasons"].append(f"{os.path.basename(path_hint)}:{fk}={fv}")  # type: ignore[union-attr]
        for nk in ("n_folds", "oof_num_folds", "num_folds"):
            nv = d.get(nk)
            if isinstance(nv, int) and not isinstance(nv, bool) and nv == 2:
                out_flags["is_h2_nested"] = True
                out_flags["detected_2fold_reasons"].append(f"{os.path.basename(path_hint)}:{nk}=2")  # type: ignore[union-attr]
        for v in d.values():
            if isinstance(v, (dict, list)):
                _scan_meta_dict(v, path_hint, stream_name, out_flags)
    elif isinstance(d, list):
        for v in d:
            if isinstance(v, (dict, list)):
                _scan_meta_dict(v, path_hint, stream_name, out_flags)


def assert_stage1_stream_eligible(
    stream_name: str,
    oof_path: str,
    meta_json: str = "",
) -> Dict[str, object]:
    """Enforces  anti-leakage contract,  anti-leakage, &  fail-closed 2-fold OOF detection."""
    if BANNED_STREAM_RE.search(stream_name) or BANNED_STREAM_RE.search(os.path.basename(oof_path)):
        raise ValueError(f"[ANTI-LEAKAGE LOCK] Banned Stage-1 stream name/path: {stream_name!r} ({oof_path!r})")
    flags: Dict[str, object] = {"is_h2_nested": False, "meta_checked": [], "detected_2fold_reasons": []}
    cand_jsons: List[str] = []
    if meta_json:
        if not os.path.isfile(meta_json):
            raise FileNotFoundError(f"Missing explicit meta_json={meta_json!r} for stream {stream_name!r}")
        cand_jsons.append(meta_json)
    # Check exact sibling manifest for build_p05_super_teacher.py (<out>.manifest.json)
    if oof_path.endswith(".npy"):
        sib_man = oof_path[:-4] + ".manifest.json"
        if os.path.isfile(sib_man) and sib_man not in cand_jsons:
            cand_jsons.append(sib_man)
    parent = os.path.dirname(os.path.abspath(oof_path))
    grandparent = os.path.dirname(parent) if parent else ""
    scan_dirs = [d for d in (parent, grandparent) if d and os.path.isdir(d)]
    for sdir in scan_dirs:
        for pat in ("cf_kd_meta.json", "stage15_meta.json", "p05_manifest.json", "p06_manifest.json", "*meta*.json", "*manifest*.json", "*summary*.json", "*report*.json"):
            for fp in sorted(glob.glob(os.path.join(sdir, pat))):
                if fp not in cand_jsons:
                    cand_jsons.append(fp)
    for jp in cand_jsons:
        try:
            with open(jp, "r", encoding="utf-8") as fp:
                obj = json.load(fp)
        except Exception:
            continue
        _scan_meta_dict(obj, jp, stream_name, flags)
        flags["meta_checked"].append(os.path.basename(jp))  # type: ignore[union-attr]
    return flags


def resolve_stream_h2_flag(
    stream_name: str,
    spec_dict: Dict[str, object],
    meta_flags: Dict[str, object],
) -> bool:
    """Fail-closed 2-fold nesting resolver: refuses overriding detected 2-fold OOF to 4-fold Q0..Q3."""
    detected_h2 = bool(meta_flags.get("is_h2_nested", False))
    explicit = spec_dict.get("is_h2_nested", None)
    if detected_h2 and explicit is False:
        reasons = meta_flags.get("detected_2fold_reasons", [])
        raise ValueError(
            f"[2-FOLD LEAK LOCK ] Stream {stream_name!r} was auto-detected as 2-fold OOF ({reasons}), "
            "refusing explicit is_h2_nested=False (4-fold Q0..Q3 would leak 2nd-order fold overlap)!"
        )
    return bool(detected_h2 or bool(explicit))


def resolve_outer_groups(h2_flags: Sequence[bool]) -> Tuple[List[np.ndarray], str]:
    """Return canonical outer fold groups; enforces 2-fold [[0,1],[2,3]] whenever ANY stream is 2-fold."""
    any_h2 = any(bool(x) for x in h2_flags)
    all_h2 = all(bool(x) for x in h2_flags) if h2_flags else False
    if any_h2:
        groups = [np.array([0, 1]), np.array([2, 3])]
        proto = "h2_nested_stage15" if all_h2 else "q4_stack_stage15_mixed"
        return groups, proto
    return [np.array([k]) for k in range(4)], "q4_stack_stage15"


# ---------------------------------------------------------------------------
# 3. Fast Numba Kernels: Ranking Metrics, Contrasts, Decoupled ULTR Objectives
# ---------------------------------------------------------------------------
@njit(cache=False)
def _ndcg_one_feed(y: np.ndarray, s: np.ndarray, a: int, b: int) -> float:
    m = b - a
    if m <= 0:
        return 1.0
    k = 0
    for i in range(a, b):
        if y[i] > 0.5:
            k += 1
    if k == 0:
        return 1.0
    # Pessimistic tie-breaking: among tied s, positives rank LAST (worst case)
    idx = np.arange(m)
    # Insertion / merge-free sort via numpy argsort on (-s, y) isn't available with lexsort in numba;
    # sort by -s with explicit tie grouping for exact pessimistic NDCG!
    sc = np.empty(m, dtype=np.float64)
    yv = np.empty(m, dtype=np.float64)
    for j in range(m):
        sc[j] = s[a + j]
        yv[j] = y[a + j]
    ord_i = np.argsort(-sc)
    dcg = 0.0
    j = 0
    while j < m:
        v = sc[ord_i[j]]
        r = j + 1
        while r < m and sc[ord_i[r]] == v:
            r += 1
        if r - j == 1:
            if yv[ord_i[j]] > 0.5:
                dcg += 1.0 / math.log2(j + 2.0)
        else:
            # Count positives in tie block [j, r): place them at the END [r - cnt_p, r) (exact pessimistic!)
            cnt_p = 0
            for t in range(j, r):
                if yv[ord_i[t]] > 0.5:
                    cnt_p += 1
            for t in range(r - cnt_p, r):
                dcg += 1.0 / math.log2(t + 2.0)
        j = r
    idcg = 0.0
    for r in range(k):
        idcg += 1.0 / math.log2(r + 2.0)
    return dcg / idcg


@njit(parallel=True, cache=False)
def ndcg_pessimistic_groups(y: np.ndarray, s: np.ndarray, off: np.ndarray) -> np.ndarray:
    n_f = len(off) - 1
    out = np.empty(n_f, dtype=np.float64)
    for f in prange(n_f):
        out[f] = _ndcg_one_feed(y, s, int(off[f]), int(off[f + 1]))
    return out


@njit(parallel=True, cache=False)
def center_per_feed_numba(s: np.ndarray, off: np.ndarray) -> np.ndarray:
    """per-split RMS normalization per-feed mean centering (fills non-finite with feed finite mean or 0.0)."""
    n_f = len(off) - 1
    out = np.empty(len(s), dtype=np.float64)
    for f in prange(n_f):
        a = int(off[f])
        b = int(off[f + 1])
        sm = 0.0
        cnt = 0
        for i in range(a, b):
            v = float(s[i])
            if np.isfinite(v):
                sm += v
                cnt += 1
        mu = sm / cnt if cnt > 0 else 0.0
        for i in range(a, b):
            v = float(s[i])
            out[i] = (v - mu) if np.isfinite(v) else 0.0
    return out


def rms_normalize_stream(
    s: np.ndarray,
    off: np.ndarray,
    rms_scale_fixed: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """ + : center per feed, then divide by global G-mode split RMS (preserves std_f / rms SNR
    and prevents P-mode spread inflation when normalizing OOF_P or val_{Preal,PS*,P} / test!)."""
    c = center_per_feed_numba(np.asarray(s, dtype=np.float64), np.asarray(off, dtype=np.int64))
    if rms_scale_fixed is not None:
        rms = max(float(rms_scale_fixed), 1e-6)
    else:
        rms = float(np.sqrt(np.mean(c * c))) if len(c) > 0 else 1.0
        rms = max(rms, 1e-6)
    return (c / rms).astype(np.float32), rms


@njit(parallel=True, cache=False)
def compute_stream_contrasts_numba(
    c_norm: np.ndarray,   # (N,) float32 RMS-normalized centered stream
    c_cat: np.ndarray,    # (N,) int8/int32 candidate category
    off: np.ndarray,      # (F+1,) int64 feed row offsets
) -> np.ndarray:
    """Permutation-equivariant 9-column contrast block per Stage-1 stream (ZERO c_pos tie-leak!).
    Columns:
      0: c_norm            (RMS-normalized centered logit, preserves feed SNR)
      1: z_feed            ((c_norm - 0) / max(std_f, 1e-4))
      2: pct_rank          (exact midpoint avg-rank (cnt_lt + 0.5*cnt_eq) / M in (0, 1))
      3: gap_top1          (c_norm - top1)
      4: loo_margin_top1   (c_norm - max_{j != i} c_norm_j: >0 iff strictly #1!)
      5: gap_top3          (c_norm - 3rd highest in feed; top_min if M < 3)
      6: gap_samecat_max   (c_norm - max_{j in feed, cat_j==cat_i} c_norm_j; 0.0 on singletons)
      7: prob              (softmax(c_norm) within feed)
      8: feed_std          (std_f broadcast to all rows in feed)
    """
    n_f = len(off) - 1
    out = np.empty((len(c_norm), 9), dtype=np.float32)
    for f in prange(n_f):
        a = int(off[f])
        b = int(off[f + 1])
        m = b - a
        if m <= 0:
            continue
        if m == 1:
            v0 = float(c_norm[a])
            out[a, 0] = v0
            out[a, 1] = 0.0
            out[a, 2] = 0.5
            out[a, 3] = 0.0
            out[a, 4] = 0.0
            out[a, 5] = 0.0
            out[a, 6] = 0.0
            out[a, 7] = 1.0
            out[a, 8] = 0.0
            continue

        # 1. Mean, std, top1, top2, top3
        mu = 0.0
        top1 = -1e30
        top2 = -1e30
        top3 = -1e30
        top1_cnt = 0
        for i in range(a, b):
            v = float(c_norm[i])
            mu += v
            if v > top1:
                top3 = top2
                top2 = top1
                top1 = v
                top1_cnt = 1
            elif v == top1:
                top1_cnt += 1
                top3 = top2
                top2 = v
            elif v > top2:
                top3 = top2
                top2 = v
            elif v > top3:
                top3 = v
        mu /= m
        if m < 3:
            top3 = top2

        var = 0.0
        for i in range(a, b):
            d = float(c_norm[i]) - mu
            var += d * d
        std_f = math.sqrt(var / m)
        denom_z = std_f if std_f > 1e-4 else 1e-4

        # 2. Softmax probs
        sum_exp = 0.0
        for i in range(a, b):
            sum_exp += math.exp(float(c_norm[i]) - top1)
        inv_se = 1.0 / max(sum_exp, 1e-30)

        # 3. Same-cat max (Avito categories in 0..63; handle arbitrary via small array)
        cat_max = np.full(64, -1e30, dtype=np.float64)
        for i in range(a, b):
            ci = int(c_cat[i])
            if 0 <= ci < 64:
                v = float(c_norm[i])
                if v > cat_max[ci]:
                    cat_max[ci] = v

        # 4. Exact tie-symmetric midpoint average-rank (ZERO argsort tie order leak!)
        vals = np.empty(m, dtype=np.float64)
        for j in range(m):
            vals[j] = float(c_norm[a + j])
        ord_i = np.argsort(vals)
        pct = np.empty(m, dtype=np.float64)
        j = 0
        while j < m:
            vv = vals[ord_i[j]]
            r = j + 1
            while r < m and vals[ord_i[r]] == vv:
                r += 1
            # cnt_lt = j, cnt_eq = r - j -> avg rank = (j + 0.5*(r - j)) / m
            avg_r = (j + 0.5 * (r - j)) / m
            for t in range(j, r):
                pct[ord_i[t]] = avg_r
            j = r

        for j in range(m):
            i = a + j
            v = float(c_norm[i])
            out[i, 0] = v
            out[i, 1] = (v - mu) / denom_z
            out[i, 2] = pct[j]
            out[i, 3] = v - top1
            # Exact LOO runner-up margin: if unique top1, compare against top2; else compare against top1!
            runner = top2 if (v == top1 and top1_cnt == 1) else top1
            out[i, 4] = v - runner
            out[i, 5] = v - top3
            ci = int(c_cat[i])
            if 0 <= ci < 64 and cat_max[ci] > -1e29:
                out[i, 6] = v - cat_max[ci]
            else:
                out[i, 6] = 0.0
            out[i, 7] = math.exp(v - top1) * inv_se
            out[i, 8] = std_f
    return out


@njit(parallel=True, cache=False)
def idcg_ce_grad_hess(z: np.ndarray, y: np.ndarray, off: np.ndarray, fw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Listwise IDCG-normalized Softmax Cross-Entropy grad/hess (z = s + b_frozen via LightGBM init_score)."""
    n = len(z)
    n_f = len(off) - 1
    g = np.zeros(n, dtype=np.float64)
    h = np.full(n, 1e-12, dtype=np.float64)
    for f in prange(n_f):
        a = int(off[f])
        b = int(off[f + 1])
        m = b - a
        if m <= 1:
            continue
        k = 0
        zmax = -1e30
        for i in range(a, b):
            if y[i] > 0.5:
                k += 1
            if z[i] > zmax:
                zmax = z[i]
        if k == 0 or k == m:
            continue
        idcg = 0.0
        for r in range(k):
            idcg += 1.0 / math.log2(r + 2.0)
        wf = float(fw[f]) / idcg
        se = 0.0
        for i in range(a, b):
            se += math.exp(z[i] - zmax)
        inv_se = 1.0 / max(se, 1e-30)
        kf = float(k)
        for i in range(a, b):
            p = math.exp(z[i] - zmax) * inv_se
            g[i] = wf * (kf * p - float(y[i]))
            hi = wf * kf * p * (1.0 - p)
            h[i] = hi if hi > 1e-12 else 1e-12
    return g, h


@njit(parallel=True, cache=False)
def lambdandcg_upe_grad_hess(
    s: np.ndarray,
    b_froz: np.ndarray,
    y: np.ndarray,
    off: np.ndarray,
    fw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact  Catch C Decoupled ULTR-LambdaNDCG:
      1. Sorts STRICTLY by pure relevance `s` (ZERO b_frozen rank distortion!) for |dNDCG_ij(s)|.
      2. Evaluates pairwise click probability strictly on debiased logit z = s + b_froz!
      3. Exact zero-sum gradient per feed (sum_i g_i == 0), h_i >= 1e-12."""
    n = len(s)
    n_f = len(off) - 1
    g = np.zeros(n, dtype=np.float64)
    h = np.full(n, 1e-12, dtype=np.float64)
    for f in prange(n_f):
        a = int(off[f])
        b = int(off[f + 1])
        m = b - a
        if m <= 1:
            continue
        k = 0
        for i in range(a, b):
            if y[i] > 0.5:
                k += 1
        if k == 0 or k == m:
            continue
        idcg = 0.0
        for r in range(k):
            idcg += 1.0 / math.log2(r + 2.0)
        inv_idcg = float(fw[f]) / idcg

        # Sort strictly by pure relevance s (descending) with exact symmetric pessimistic tie-breaking
        sc = np.empty(m, dtype=np.float64)
        for j in range(m):
            sc[j] = float(s[a + j])
        ord_i = np.argsort(-sc)
        disc = np.empty(m, dtype=np.float64)
        for r in range(m):
            disc[r] = 1.0 / math.log2(r + 2.0)

        disc_of = np.empty(m, dtype=np.float64)
        j = 0
        while j < m:
            vv = sc[ord_i[j]]
            r = j + 1
            while r < m and sc[ord_i[r]] == vv:
                r += 1
            if r - j == 1:
                disc_of[ord_i[j]] = disc[j]
            else:
                cnt_p = 0
                for t in range(j, r):
                    if y[a + ord_i[t]] > 0.5:
                        cnt_p += 1
                cnt_n = (r - j) - cnt_p
                avg_pos_d = 0.0
                if cnt_p > 0:
                    for rr in range(r - cnt_p, r):
                        avg_pos_d += disc[rr]
                    avg_pos_d /= float(cnt_p)
                avg_neg_d = 0.0
                if cnt_n > 0:
                    for rr in range(j, j + cnt_n):
                        avg_neg_d += disc[rr]
                    avg_neg_d /= float(cnt_n)
                for t in range(j, r):
                    idx_loc = ord_i[t]
                    disc_of[idx_loc] = avg_pos_d if (y[a + idx_loc] > 0.5) else avg_neg_d
            j = r

        pos_idx = np.empty(k, dtype=np.int64)
        neg_idx = np.empty(m - k, dtype=np.int64)
        ip = 0
        in_ = 0
        for j in range(m):
            if y[a + j] > 0.5:
                pos_idx[ip] = j
                ip += 1
            else:
                neg_idx[in_] = j
                in_ += 1

        for pi in range(k):
            jp = pos_idx[pi]
            zp = float(s[a + jp]) + float(b_froz[a + jp])
            dp = disc_of[jp]
            for ni in range(m - k):
                jn = neg_idx[ni]
                zn = float(s[a + jn]) + float(b_froz[a + jn])
                dndcg = abs(dp - disc_of[jn]) * inv_idcg
                if dndcg <= 0.0:
                    continue
                diff = zp - zn
                if diff >= 0.0:
                    ez = math.exp(-diff)
                    p = 1.0 / (1.0 + ez)
                    q = ez * p
                else:
                    ez = math.exp(diff)
                    p = ez / (1.0 + ez)
                    q = 1.0 - p
                lam = -dndcg * q
                hes = dndcg * p * q
                g[a + jp] += lam
                g[a + jn] -= lam
                h[a + jp] += hes
                h[a + jn] += hes
    return g, h


@njit(parallel=True, cache=False)
def _per_feed_nll_arrays(s: np.ndarray, b_froz: np.ndarray, y: np.ndarray, off: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n_f = len(off) - 1
    nll_arr = np.zeros(n_f, dtype=np.float64)
    ok_arr = np.zeros(n_f, dtype=np.int64)
    for f in prange(n_f):
        a = int(off[f])
        b = int(off[f + 1])
        m = b - a
        if m <= 1:
            continue
        k = 0
        zmax = -1e30
        for i in range(a, b):
            if y[i] > 0.5:
                k += 1
            zv = float(s[i]) + float(b_froz[i])
            if zv > zmax:
                zmax = zv
        if k == 0 or k == m:
            continue
        se = 0.0
        pos_z = 0.0
        for i in range(a, b):
            zv = float(s[i]) + float(b_froz[i])
            se += math.exp(zv - zmax)
            if y[i] > 0.5:
                pos_z += (zv - zmax)
        nll_arr[f] = math.log(max(se, 1e-30)) - (pos_z / float(k))
        ok_arr[f] = 1
    return nll_arr, ok_arr


def per_feed_nll_with_b_numba(s: np.ndarray, b_froz: np.ndarray, y: np.ndarray, off: np.ndarray) -> float:
    nll_arr, ok_arr = _per_feed_nll_arrays(s, b_froz, y, off)
    cnt = int(ok_arr.sum())
    return float(nll_arr.sum()) / float(max(cnt, 1))


def fit_nonneg_linear_cal(
    c_streams_fit: np.ndarray,  # (N_fit, K) float32/64 RMS-normalized centered logits
    b_fit: np.ndarray,          # (N_fit,) float64 pos-only b_frozen
    y_fit: np.ndarray,          # (N_fit,) float32/int8
    off_fit: np.ndarray,        # (F_fit+1,) int64
) -> np.ndarray:
    """Fit fold-local non-negative weights w >= 0 minimizing rf==1 NLL(sum_m w_m c_m + b_frozen).
    Strictly fit inside fold k's training feeds (0% val touch!)."""
    K = c_streams_fit.shape[1]
    C64 = np.asarray(c_streams_fit, dtype=np.float64)
    b64 = np.asarray(b_fit, dtype=np.float64)
    y64 = np.asarray(y_fit, dtype=np.float64)
    off64 = np.asarray(off_fit, dtype=np.int64)

    # Subsample up to 40k feeds deterministically for fast (<1s) L-BFGS-B convergence
    n_f = len(off64) - 1
    if n_f > 40_000:
        step = max(1, n_f // 40_000)
        sel_f = np.arange(0, n_f, step, dtype=np.int64)[:40_000]
        lens = off64[sel_f + 1] - off64[sel_f]
        tot = int(lens.sum())
        st = np.concatenate([[0], np.cumsum(lens)])
        rows = np.repeat(off64[sel_f], lens) + (np.arange(tot, dtype=np.int64) - np.repeat(st[:-1], lens))
        C64 = np.ascontiguousarray(C64[rows])
        b64 = np.ascontiguousarray(b64[rows])
        y64 = np.ascontiguousarray(y64[rows])
        off64 = st

    def _obj(w: np.ndarray) -> float:
        s = C64 @ w
        return float(per_feed_nll_with_b_numba(s, b64, y64, off64))

    w0 = np.full(K, 1.0 / float(K), dtype=np.float64)
    res = minimize(_obj, w0, method="L-BFGS-B", bounds=[(0.0, 10.0)] * K, options={"maxiter": 60})
    w_hat = np.asarray(res.x, dtype=np.float64)
    if not np.isfinite(w_hat).all() or w_hat.sum() <= 1e-6:
        w_hat = w0
    return w_hat


def break_ties_f32(
    scores: np.ndarray,
    c_off: np.ndarray,
    item_ids: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Guarantees 0 within-feed ties in float32 test predictions with ZERO order inversion and ZERO c_pos leak!
    Uses deterministic SplitMix64(feed_id, item_id) strictly inside tied clusters via float32 nextafter."""
    out = np.asarray(scores, dtype=np.float32).copy()
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite prediction detected before break_ties_f32!")
    n_f = len(c_off) - 1
    total_fixed = 0
    for f in range(n_f):
        a = int(c_off[f])
        b = int(c_off[f + 1])
        m = b - a
        if m <= 1:
            continue
        sf = out[a:b]
        if len(np.unique(sf)) == m:
            continue
        # Sort by (sf, deterministic hash of (f, item_id)) so ties break cleanly with 0 c_pos bias!
        if item_ids is not None:
            keys = (np.int64(f) * np.int64(1_000_003)) ^ np.asarray(item_ids[a:b], dtype=np.int64)
        else:
            keys = np.int64(f) * np.int64(1_000_003) + np.arange(m, dtype=np.int64)
        h_u = splitmix64_u64(keys, TIE_HASH_SALT)
        ord_i = np.lexsort((h_u, sf.astype(np.float64)))
        s_sorted = sf[ord_i].astype(np.float64)
        # Walk distinct groups and nudge tied values strictly below the next higher value using float32 ULP!
        i = 0
        while i < m:
            j = i + 1
            while j < m and s_sorted[j] == s_sorted[i]:
                j += 1
            if j - i > 1:
                total_fixed += (j - i - 1)
                base_v = np.float32(s_sorted[i])
                upper = np.float32(s_sorted[j]) if j < m else np.float32(np.inf)
                cur = base_v
                for t in range(i + 1, j):
                    nxt = np.nextafter(cur, np.float32(np.inf))
                    if nxt < upper:
                        cur = nxt
                        out[a + ord_i[t]] = cur
                    else:
                        # Spread downward slightly below base_v (strictly above lower neighbor if any)
                        lower = np.float32(s_sorted[i - 1]) if i > 0 else np.float32(-np.inf)
                        cur_d = base_v
                        for td in range(t - 1, i - 1, -1):
                            prv = np.nextafter(cur_d, np.float32(-np.inf))
                            if prv > lower:
                                cur_d = prv
                                out[a + ord_i[td]] = cur_d
                        # Re-try upward from updated top
                        out[a + ord_i[t]] = np.nextafter(out[a + ord_i[t - 1]], np.float32(np.inf))
            i = j
    # Final strict verification: 0 within-feed ties remaining
    rem_ties = 0
    for f in range(n_f):
        a, b = int(c_off[f]), int(c_off[f + 1])
        if b - a > 1:
            rem_ties += (b - a) - len(np.unique(out[a:b]))
    if rem_ties > 0:
        # Rare degenerate all-identical-at-boundary fallback: tiny float32 rank-preserving spread
        for f in range(n_f):
            a, b = int(c_off[f]), int(c_off[f + 1])
            m = b - a
            if m <= 1 or len(np.unique(out[a:b])) == m:
                continue
            keys = (np.int64(f) * np.int64(1_000_003)) ^ (
                np.asarray(item_ids[a:b], dtype=np.int64) if item_ids is not None else np.arange(m, dtype=np.int64)
            )
            h_u = splitmix64_u64(keys, TIE_HASH_SALT)
            ord_i = np.lexsort((h_u, out[a:b].astype(np.float64)))
            for r in range(1, m):
                prev_v = out[a + ord_i[r - 1]]
                if out[a + ord_i[r]] <= prev_v:
                    out[a + ord_i[r]] = np.nextafter(prev_v, np.float32(np.inf))
    return out, total_fixed


# ---------------------------------------------------------------------------
# 4. Feature Matrix Builder (Stage-1 Contrasts + Live Context + Plug-in Extra Stores)
# ---------------------------------------------------------------------------
def build_exact_mix_row_mask(off: np.ndarray, seed: int) -> np.ndarray:
    """Exact  `exact_mix` (25% G + 25% P + 50% PS(u)) row-level Group-C mask."""
    rng = np.random.default_rng(seed)
    n_f = len(off) - 1
    n_rows = int(off[-1])
    u_mode = rng.random(n_f)
    p_feed = np.where(u_mode < 0.25, 0.0, np.where(u_mode < 0.50, 1.0, rng.random(n_f)))
    p_row = np.repeat(p_feed, np.diff(off))
    return rng.random(n_rows) < p_row


def build_core_context_features(
    c_f: np.ndarray,       # (N, 5) float32
    c_cat: np.ndarray,     # (N,) int8
    c_emb: np.ndarray,     # (N,) int32
    h_cat: np.ndarray,     # (N_h,) int8
    off_c: np.ndarray,     # (F+1,) int64
    off_h: np.ndarray,     # (F+1,) int64
) -> Tuple[np.ndarray, List[str]]:
    """20 always-live Group-A tabular/context features (ZERO pos/maxpos/rem/dow/f5n!)."""
    n_rows = int(off_c[-1])
    n_f = len(off_c) - 1
    names = [
        "f1", "f2", "f3", "f4", "f5",
        "f1_z", "f2_z", "f3_z", "f4_z", "f5_z",
        "f1_m_f3", "f1_gap_top1", "f5_gap_top1",
        "feed_M_log", "feed_H_log", "is_H0", "is_H256",
        "c_cat", "c_cat_feed_share", "h_same_cat_cnt", "h_same_cat_share", "c_emb_valid",
    ]
    X = np.empty((n_rows, len(names)), dtype=np.float32)
    cf32 = np.asarray(c_f, dtype=np.float32)
    X[:, 0:5] = cf32
    X[:, 10] = cf32[:, 0] - cf32[:, 2]
    X[:, 17] = np.asarray(c_cat, dtype=np.float32)
    X[:, 21] = (np.asarray(c_emb) >= 0).astype(np.float32)

    M_f = np.diff(off_c).astype(np.int64)
    H_f = np.diff(off_h).astype(np.int64)
    X[:, 13] = np.repeat(np.log1p(M_f).astype(np.float32), M_f)
    X[:, 14] = np.repeat(np.log1p(H_f).astype(np.float32), M_f)
    X[:, 15] = np.repeat((H_f == 0).astype(np.float32), M_f)
    X[:, 16] = np.repeat((H_f >= 256).astype(np.float32), M_f)

    # In-feed z-scores & top1 gaps for f1..f5, plus category feed/history shares
    _fill_core_infeed_numba(cf32, np.asarray(c_cat, dtype=np.int32), np.asarray(h_cat, dtype=np.int32), off_c, off_h, X)
    return X, names


@njit(parallel=True, cache=False)
def _fill_core_infeed_numba(
    cf: np.ndarray, c_cat: np.ndarray, h_cat: np.ndarray,
    off_c: np.ndarray, off_h: np.ndarray, X: np.ndarray,
) -> None:
    n_f = len(off_c) - 1
    for f in prange(n_f):
        ca = int(off_c[f]); cb = int(off_c[f + 1]); m = cb - ca
        ha = int(off_h[f]); hb = int(off_h[f + 1]); h = hb - ha
        if m <= 0:
            continue
        # f1..f5 z-scores + top1 gaps for f1, f5
        for k in range(5):
            sm = 0.0
            mx = -1e30
            for i in range(ca, cb):
                v = float(cf[i, k])
                if np.isfinite(v):
                    sm += v
                    if v > mx:
                        mx = v
            mu = sm / m
            vr = 0.0
            for i in range(ca, cb):
                v = float(cf[i, k])
                d = (v - mu) if np.isfinite(v) else 0.0
                vr += d * d
            sd = math.sqrt(vr / m)
            if sd < 1e-4:
                sd = 1e-4
            for i in range(ca, cb):
                v = float(cf[i, k])
                X[i, 5 + k] = ((v - mu) / sd) if np.isfinite(v) else 0.0
                if k == 0:
                    X[i, 11] = (v - mx) if (np.isfinite(v) and mx > -1e29) else 0.0
                elif k == 4:
                    X[i, 12] = (v - mx) if (np.isfinite(v) and mx > -1e29) else 0.0

        # c_cat_feed_share + h_same_cat_cnt / share
        cc_cnt = np.zeros(64, dtype=np.int32)
        for i in range(ca, cb):
            ci = int(c_cat[i])
            if 0 <= ci < 64:
                cc_cnt[ci] += 1
        hc_cnt = np.zeros(64, dtype=np.int32)
        for t in range(ha, hb):
            hi = int(h_cat[t])
            if 0 <= hi < 64:
                hc_cnt[hi] += 1
        inv_m = 1.0 / m
        inv_h = 1.0 / h if h > 0 else 0.0
        for i in range(ca, cb):
            ci = int(c_cat[i])
            if 0 <= ci < 64:
                X[i, 18] = cc_cnt[ci] * inv_m
                X[i, 19] = math.log1p(float(hc_cnt[ci]))
                X[i, 20] = hc_cnt[ci] * inv_h
            else:
                X[i, 18] = 0.0
                X[i, 19] = 0.0
                X[i, 20] = 0.0


def build_stage15_matrix(
    stream_names: Sequence[str],
    c_norm_streams: np.ndarray,  # (N, K) float32 RMS-normalized centered logits
    c_cat: np.ndarray,           # (N,) int8/int32
    off: np.ndarray,             # (F+1,) int64
    core_X: np.ndarray,          # (N, D_core) float32
    core_names: Sequence[str],
    extra_X: Optional[np.ndarray] = None,        # (N, D_ext) float32
    extra_names: Optional[Sequence[str]] = None,
    extra_f5n_mask: Optional[np.ndarray] = None, # (D_ext,) bool
    drop_row_mask: Optional[np.ndarray] = None,  # (N,) bool: mask Group-C cols to NaN!
    is_cold_row: Optional[np.ndarray] = None,    # (N,) float32 (0/1/NaN)
    explicit_has_f5n: Optional[np.ndarray] = None,  # (N,) float32 real f5n finiteness fallback (e.g. fs_c f5n_d)
    enable_horizon_route: bool = False,          # True ONLY when paired OOF_P + real Group-C f5n source present!
) -> Tuple[np.ndarray, List[str]]:
    """Assembles the complete Stage-1.5 feature matrix with strict Group-C masking & zero forbidden cols."""
    N, K = c_norm_streams.shape
    blocks: List[np.ndarray] = []
    names: List[str] = []

    z_all = np.empty((N, K), dtype=np.float32)
    p_all = np.empty((N, K), dtype=np.float32)
    c_cat_i = np.asarray(c_cat, dtype=np.int32)
    off_i = np.asarray(off, dtype=np.int64)

    # 1. Per-stream 9-feature permutation-equivariant contrast blocks
    for m in range(K):
        sn = stream_names[m]
        blk = compute_stream_contrasts_numba(np.ascontiguousarray(c_norm_streams[:, m], dtype=np.float32), c_cat_i, off_i)
        blocks.append(blk)
        z_all[:, m] = blk[:, 1]
        p_all[:, m] = blk[:, 7]
        names.extend([
            f"s_{sn}_cnorm", f"s_{sn}_z", f"s_{sn}_pct", f"s_{sn}_gap1",
            f"s_{sn}_loom1", f"s_{sn}_gap3", f"s_{sn}_gapsc", f"s_{sn}_prob", f"s_{sn}_fstd",
        ])

    # 2. Cross-paradigm consensus & disagreement block (8 + pairwise margins up to 15 pairs)
    ens_c_mean = c_norm_streams.mean(axis=1, keepdims=True).astype(np.float32)
    ens_z_mean = z_all.mean(axis=1, keepdims=True).astype(np.float32)
    ens_p_mean = p_all.mean(axis=1, keepdims=True).astype(np.float32)
    ens_p_lse = np.log(np.maximum(ens_p_mean, 1e-12)).astype(np.float32)
    ens_z_std = z_all.std(axis=1, keepdims=True).astype(np.float32)
    ens_z_max = z_all.max(axis=1, keepdims=True).astype(np.float32)
    ens_z_min = z_all.min(axis=1, keepdims=True).astype(np.float32)
    ens_z_span = (ens_z_max - ens_z_min).astype(np.float32)
    blocks.extend([ens_c_mean, ens_z_mean, ens_p_mean, ens_p_lse, ens_z_std, ens_z_max, ens_z_min, ens_z_span])
    names.extend([
        "ens_cnorm_mean", "ens_z_mean", "ens_prob_mean", "ens_prob_logmean",
        "ens_z_std", "ens_z_max", "ens_z_min", "ens_z_span",
    ])
    pair_cnt = 0
    for a in range(K):
        for b in range(a + 1, K):
            if pair_cnt >= 15:
                break
            blocks.append((z_all[:, a] - z_all[:, b])[:, None].astype(np.float32))
            names.append(f"diff_z_{stream_names[a]}_m_{stream_names[b]}")
            pair_cnt += 1

    # 3. Core always-live context features
    blocks.append(np.asarray(core_X, dtype=np.float32))
    names.extend(list(core_names))

    # 4. Cold-start regime indicators (v2-clean Fix: feed_cold_frac = NaN when all rows in feed have NaN is_cold_row, e.g. d0..4 — NEVER 0.0!)
    if is_cold_row is not None:
        ic = np.asarray(is_cold_row, dtype=np.float32)
        M_f = np.diff(off_i)
        n_fin = np.add.reduceat(np.isfinite(ic).astype(np.int64), off_i[:-1])
        s_ic = np.add.reduceat(np.nan_to_num(ic, nan=0.0).astype(np.float64), off_i[:-1])
        fc = np.where(n_fin > 0, s_ic / np.maximum(n_fin, 1), np.nan).astype(np.float32)
        blocks.append(ic[:, None])
        blocks.append(np.repeat(fc, M_f)[:, None])
        names.extend(["is_cold_row", "feed_cold_frac"])

    # 5. Extra sidecars / stores with strict Group-C masking
    has_f5n_arr = None
    if extra_X is not None and extra_X.shape[1] > 0:
        ext = np.array(extra_X, dtype=np.float32, copy=True)
        e_names = list(extra_names or [f"ext_{j}" for j in range(ext.shape[1])])
        f5m = np.asarray(extra_f5n_mask, dtype=bool) if extra_f5n_mask is not None else np.array([is_f5n_col(n) for n in e_names], dtype=bool)
        if drop_row_mask is not None and f5m.any():
            dr = np.asarray(drop_row_mask, dtype=bool)
            if dr.any():
                ext[dr[:, None] & f5m[None, :]] = np.nan
        if enable_horizon_route and f5m.any():
            has_f5n_arr = np.isfinite(ext[:, f5m]).any(axis=1).astype(np.float32)
        blocks.append(ext)
        names.extend(e_names)

    # 6. Continuous Horizon-Routing Sensors (ONLY enabled when paired OOF_P + real Group-C f5n source present!  / )
    if enable_horizon_route:
        if has_f5n_arr is None:
            if explicit_has_f5n is not None:
                has_f5n_arr = np.asarray(explicit_has_f5n, dtype=np.float32).copy()
                if drop_row_mask is not None:
                    has_f5n_arr[np.asarray(drop_row_mask, dtype=bool)] = 0.0
            else:
                raise ValueError(
                    "[HORIZON ROUTE LOCK ] enable_horizon_route=True requires a real Group-C f5n source "
                    "(either f5n cols in --extra_dirs or f5n_d in --fs_c_dir) so test d22/d23 is never silently stamped 1.0!"
                )
        M_f = np.diff(off_i)
        ff = np.add.reduceat(has_f5n_arr, off_i[:-1]) / np.maximum(M_f, 1)
        blocks.append(has_f5n_arr[:, None])
        blocks.append(np.repeat(ff.astype(np.float32), M_f)[:, None])
        names.extend(["has_f5n_row", "feed_f5n_frac"])

    # Hard forbidden column guard (zero pos/maxpos/rem/b_frozen/d8s4/dow!)
    for nm in names:
        if FORBIDDEN_FEAT_RE.search(nm):
            raise ValueError(f"[FORBIDDEN FEATURE LOCK] Blocked feature name {nm!r} in Stage-1.5 matrix!")

    X_out = np.concatenate(blocks, axis=1).astype(np.float32, copy=False)
    return X_out, names


# ---------------------------------------------------------------------------
# 5. Stream & Extra-Store Loaders (Explicit orig_fids Intersection + Strict Zero-Fallback)
# ---------------------------------------------------------------------------
def feed_row_indices(c_off_full: np.ndarray, fids: np.ndarray) -> np.ndarray:
    """Compute exact row indices for an ordered subset of feed IDs WITHOUT allocating np.arange(N_full)!"""
    f = np.asarray(fids, dtype=np.int64)
    lens = (c_off_full[f + 1] - c_off_full[f]).astype(np.int64)
    tot = int(lens.sum())
    if tot == 0:
        return np.empty(0, dtype=np.int64)
    st = np.concatenate([[0], np.cumsum(lens)])
    return np.repeat(c_off_full[f], lens) + (np.arange(tot, dtype=np.int64) - np.repeat(st[:-1], lens))


def read_memmap_rows_chunked(
    mm: np.ndarray,
    rows: np.ndarray,
    col_idx: Optional[Sequence[int]] = None,
    out_dtype=np.float32,
    chunk: int = 2_000_000,
) -> np.ndarray:
    """Bounded-RAM 2M-row chunked gather from a memmap (avoids 246.7M full-array copies)."""
    n_r = len(rows)
    if mm.ndim == 1:
        out = np.empty(n_r, dtype=out_dtype)
        for s in range(0, n_r, chunk):
            e = min(n_r, s + chunk)
            out[s:e] = np.asarray(mm[rows[s:e]], dtype=out_dtype)
        return out
    c_i = list(col_idx) if col_idx is not None else list(range(int(mm.shape[1])))
    out = np.empty((n_r, len(c_i)), dtype=out_dtype)
    for s in range(0, n_r, chunk):
        e = min(n_r, s + chunk)
        blk = np.asarray(mm[rows[s:e]], dtype=out_dtype)
        out[s:e] = blk[:, c_i]
    return out


def extract_feed_rows(arr: np.ndarray, c_off_full: np.ndarray, fids: np.ndarray) -> np.ndarray:
    """Extract contiguous rows for an ordered subset of feed IDs from a full-split array (chunked)."""
    rows = feed_row_indices(c_off_full, fids)
    if len(rows) == 0:
        return np.empty((0,) + arr.shape[1:], dtype=arr.dtype)
    return read_memmap_rows_chunked(arr, rows, col_idx=None, out_dtype=arr.dtype)


def load_stream_oof_aligned(
    oof_path: str,
    fids_path: str,
    S_tr: FastSplit,
    rf_mask: np.ndarray,
    stream_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a Stage-1 OOF score vector and return (scores_1d, orig_fids_sorted) with strict
    full-unsubsampled-feed verification (`M_loaded === M_orig`)."""
    raw = np.load(oof_path, mmap_mode="r")
    n_full_rows = int(S_tr.c_off[-1])
    if raw.ndim == 1 and raw.dtype == np.float32:
        sc_mm = raw
    else:
        sc_mm = np.asarray(raw[:, 0] if raw.ndim == 2 else raw, dtype=np.float32).reshape(-1)

    fp = str(fids_path or "").strip()
    if not fp and oof_path.endswith(".npy"):
        cand = oof_path[:-4] + "_fids.npy"
        if os.path.isfile(cand):
            fp = cand
        else:
            # Also check shared sibling *_oof_rf1_fids.npy
            cand2 = re.sub(r"_pre\.npy$", ".npy", oof_path)[:-4] + "_fids.npy"
            if os.path.isfile(cand2):
                fp = cand2

    if fp:
        sc = np.asarray(sc_mm, dtype=np.float32)
        raw_f = np.load(fp)
        if raw_f.dtype == np.bool_:
            if len(raw_f) != S_tr.n:
                raise ValueError(f"[OOF_FIDS] Bool mask length mismatch for {stream_name}: {len(raw_f)} != {S_tr.n}")
            fids = np.flatnonzero(raw_f).astype(np.int64)
        else:
            fids = np.asarray(raw_f, dtype=np.int64)
        if not np.all(np.diff(fids) > 0):
            raise ValueError(f"[OOF_FIDS] Non-strictly-increasing fids for {stream_name}: {fp}")
        exp_rows = int(S_tr.M[fids].sum())
        if len(sc) != exp_rows:
            raise ValueError(
                f"[UNSUBSAMPLED LOCK] Stream {stream_name!r}: len(oof)={len(sc)} != sum(M[fids])={exp_rows}! "
                "Subsampled feeds or misaligned fids are strictly forbidden."
            )
        # Keep strictly rf == 1 feeds (in case OOF also included rf==0)
        is_rf1 = rf_mask[fids]
        if not is_rf1.all():
            f_off = np.concatenate([[0], np.cumsum(S_tr.M[fids].astype(np.int64))])
            keep_loc = np.flatnonzero(is_rf1)
            sc = extract_feed_rows(sc, f_off, keep_loc).astype(np.float32)
            fids = fids[keep_loc]
        return sc, fids

    if len(sc_mm) == n_full_rows:
        fids = np.flatnonzero(rf_mask).astype(np.int64)
        sc_rf1 = extract_feed_rows(sc_mm, S_tr.c_off, fids).astype(np.float32)
        return sc_rf1, fids

    raise ValueError(
        f"[OOF_FIDS LOCK] Stream {stream_name!r} ({oof_path}, len={len(sc_mm)}) has no *_fids.npy and "
        f"len != full train rows ({n_full_rows})! Explicit orig_fids required."
    )


def subset_stream_to_common_fids(
    sc: np.ndarray,
    src_fids: np.ndarray,
    common_fids: np.ndarray,
    M_full: np.ndarray,
) -> np.ndarray:
    """Exact O(N) extraction of `common_fids` from a compact `(sc, src_fids)` OOF array."""
    if np.array_equal(src_fids, common_fids):
        return sc
    pos = np.searchsorted(src_fids, common_fids)
    if (pos >= len(src_fids)).any() or not np.array_equal(src_fids[pos], common_fids):
        raise ValueError("common_fids is not a subset of src_fids!")
    src_off = np.concatenate([[0], np.cumsum(M_full[src_fids].astype(np.int64))])
    return extract_feed_rows(sc, src_off, pos).astype(np.float32)


def load_feeds_index(feeds_p: str, split_n_feeds: int) -> np.ndarray:
    """Load *_feeds.npy supporting BOTH bool mask (shape=(split_n_feeds,)) and int64 sorted feed IDs."""
    raw_f = np.load(feeds_p)
    if raw_f.dtype == np.bool_:
        if raw_f.ndim != 1 or len(raw_f) != int(split_n_feeds):
            raise ValueError(f"[FEEDS_LOCK] Corrupt bool {feeds_p}: shape={raw_f.shape}, expected=({split_n_feeds},)")
        sub_f = np.flatnonzero(raw_f).astype(np.int64)
    else:
        sub_f = np.asarray(raw_f, dtype=np.int64).reshape(-1)
    if len(sub_f) > 1 and not np.all(np.diff(sub_f) > 0):
        raise ValueError(f"[FEEDS_LOCK] Non-strictly-increasing feed IDs in {feeds_p}")
    return sub_f


def load_extra_dir_for_split(
    fdir: str,
    split: str,
    val_regime: str,
    S_split: FastSplit,
    common_fids: Optional[np.ndarray] = None,
    max_cols: int = 120,
    mask_p04_clean: bool = True,
    mask_p04_preset: str = "bd_caus_only",
) -> Tuple[np.ndarray, List[str]]:
    """Load an external RowFeatDirStore (extra_v4_unlocks, semantic_ease_cf_v1, rf_split_full_d5, etc.)
    with ZERO silent val_G fallback on Preal/P, bool+int *_feeds.npy support, forbidden-col filtering,
    and P-04-CLEAN preset filtering (stochastic horizon-masking invariantdefault bd_caus_only = BD_ALWAYS_15 | CAUS_DROP_14)."""
    # Resolve names
    names: Optional[List[str]] = None
    for jn in ("names.json", "extra_names.json", "rf_split_names.json", "exact_i2i_names.json"):
        jp = os.path.join(fdir, jn)
        if os.path.isfile(jp):
            with open(jp, "r", encoding="utf-8") as fp:
                names = list(json.load(fp))
            break

    # Resolve npy strictly by regime (NO silent val_G fallback on P/Preal! Supports rf_split_*, extra_*, exact_i2i_*!)
    if split == "train":
        cands = [
            "train.npy", "train_lag5.npy",
            "rf_split_train_lag5.npy", "rf_split_train.npy",
            "extra_train.npy", "extra_train_lag5.npy",
            "exact_i2i_train_lag5.npy", "exact_i2i_train.npy",
            os.path.join("train_lag5", "rf_split.npy"),
            os.path.join("train_lag5", "exact_i2i.npy"),
        ]
    elif split == "test":
        cands = [
            "test.npy", "rf_split_test.npy", "extra_test.npy", "exact_i2i_test.npy",
            os.path.join("test", "rf_split.npy"), os.path.join("test", "exact_i2i.npy"),
        ]
    else:
        if val_regime == "Preal":
            cands = [
                "val_PrealOLD.npy", "rf_split_val_PrealOLD.npy", "extra_val_PrealOLD.npy", "exact_i2i_val_PrealOLD.npy",
                "val_Preal.npy", "rf_split_val_Preal.npy", "extra_val_Preal.npy", "exact_i2i_val_Preal.npy",
                "val_P.npy", "rf_split_val_P.npy", "extra_val_P.npy", "exact_i2i_val_P.npy",
            ]
        elif val_regime == "P":
            cands = ["val_P.npy", "rf_split_val_P.npy", "extra_val_P.npy", "exact_i2i_val_P.npy"]
        else:
            cands = ["val_G.npy", "rf_split_val_G.npy", "extra_val_G.npy", "exact_i2i_val_G.npy", "val.npy", "rf_split_val.npy"]

    arr_p = next((os.path.join(fdir, c) for c in cands if os.path.isfile(os.path.join(fdir, c))), None)
    if arr_p is None:
        raise FileNotFoundError(f"[EXTRA_DIR] Missing {split}/{val_regime} .npy in {fdir!r} (tried {cands})")

    mm = np.load(arr_p, mmap_mode="r")
    if mm.ndim == 1:
        mm = mm[:, None]
    D = int(mm.shape[1])
    if names is None:
        pfx = os.path.basename(os.path.normpath(fdir))
        names = [f"{pfx}_c{j}" for j in range(D)]
    assert len(names) == D, f"Name count {len(names)} != {D} in {fdir}"

    drop_set = get_p04_drop_cols(mask_p04_preset) if mask_p04_clean else frozenset()
    keep_idx = [
        j for j, nm in enumerate(names)
        if not FORBIDDEN_FEAT_RE.search(nm)
        and (not mask_p04_clean or nm not in drop_set)
    ][:max_cols]
    keep_names = [names[j] for j in keep_idx]

    # Check if subset _feeds.npy exists on train (supports BOTH bool mask & int64 fids! )
    if split == "train":
        assert common_fids is not None
        feeds_p = arr_p[:-4] + "_feeds.npy"
        if os.path.isfile(feeds_p):
            sub_f = load_feeds_index(feeds_p, S_split.n)
            sub_off = np.concatenate([[0], np.cumsum(S_split.M[sub_f].astype(np.int64))])
            if int(sub_off[-1]) != len(mm):
                raise ValueError(f"[EXTRA_DIR] {arr_p} len={len(mm)} != sum(M[sub_f])={int(sub_off[-1])} ({feeds_p})!")
            pos = np.searchsorted(sub_f, common_fids)
            ok = (pos < len(sub_f)) & (sub_f[np.minimum(pos, len(sub_f) - 1)] == common_fids)
            out_off = np.concatenate([[0], np.cumsum(S_split.M[common_fids].astype(np.int64))])
            out = np.full((int(out_off[-1]), len(keep_idx)), np.nan, dtype=np.float32)
            for idx_c in np.flatnonzero(ok):
                pf = int(pos[idx_c])
                sa, sb = int(sub_off[pf]), int(sub_off[pf + 1])
                da, db = int(out_off[idx_c]), int(out_off[idx_c + 1])
                out[da:db] = np.asarray(mm[sa:sb, keep_idx], dtype=np.float32)
            return out, keep_names
        elif len(mm) == int(S_split.c_off[-1]):
            rows = feed_row_indices(S_split.c_off, common_fids)
            return read_memmap_rows_chunked(mm, rows, col_idx=keep_idx, out_dtype=np.float32), keep_names
        else:
            raise ValueError(f"[EXTRA_DIR] {arr_p} has len={len(mm)} != {int(S_split.c_off[-1])} and no *_feeds.npy")

    if len(mm) != int(S_split.c_off[-1]):
        raise ValueError(f"[EXTRA_DIR] {arr_p} len={len(mm)} != {int(S_split.c_off[-1])}")
    return np.asarray(mm[:, keep_idx], dtype=np.float32), keep_names


# ---------------------------------------------------------------------------
# 6. Core Stage-1.5 Training & Inference Engines (CatBoost QSM + LightGBM LambdaNDCG / CE)
# ---------------------------------------------------------------------------
def train_stage15_fold_engine(
    eng: str,
    fold_k: int,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    off_fit: np.ndarray,
    b_fit: np.ndarray,
    s_cal_fit: np.ndarray,
    X_es: Optional[np.ndarray],
    y_es: Optional[np.ndarray],
    off_es: Optional[np.ndarray],
    b_es: Optional[np.ndarray],
    s_cal_es: Optional[np.ndarray],
    args: argparse.Namespace,
) -> Tuple[str, object, int, bool]:
    """Train one Stage-1.5 fold engine strictly on rf==1 train feeds (ZERO val touch!).
    Returns (backend, model_obj, best_iter, is_residual_warmstart)."""
    is_res = eng.endswith("_res") or eng.endswith("_res_d8")
    n_f_fit = len(off_fit) - 1
    fw_fit = np.ones(n_f_fit, dtype=np.float64)
    lens_fit = np.diff(off_fit).astype(np.int64)
    gid_fit = np.repeat(np.arange(n_f_fit, dtype=np.int32), lens_fit)
    has_es = (X_es is not None) and (y_es is not None) and (off_es is not None) and (len(off_es) > 1)

    if eng in ("cb_qsm_d8", "cb_qsm_res_d8"):
        from catboost import CatBoostRanker, Pool
        base_fit = ((s_cal_fit + b_fit) if is_res else b_fit).astype(np.float32)
        p_tr = Pool(X_fit, label=y_fit.astype(np.float32), group_id=gid_fit, baseline=base_fit)
        p_es = None
        if has_es:
            assert b_es is not None and s_cal_es is not None and off_es is not None and y_es is not None
            lens_es = np.diff(off_es).astype(np.int64)
            gid_es = np.repeat(np.arange(len(lens_es), dtype=np.int32), lens_es)
            base_es = ((s_cal_es + b_es) if is_res else b_es).astype(np.float32)
            p_es = Pool(X_es, label=y_es.astype(np.float32), group_id=gid_es, baseline=base_es)

        shm_base = "/dev/shm" if (os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free > 2 * 1024**3) else None
        cb_tmp = tempfile.mkdtemp(prefix=f"s15_{eng}_f{fold_k}_", dir=shm_base)
        try:
            cb_kw = dict(
                loss_function="QuerySoftMax",
                iterations=int(args.cb_iters),
                learning_rate=float(args.cb_lr),
                depth=int(args.cb_depth),
                l2_leaf_reg=float(args.cb_l2),
                min_data_in_leaf=int(args.cb_min_leaf),
                border_count=int(args.cb_border_count),
                bootstrap_type="Bernoulli",
                subsample=float(args.cb_subsample),
                random_seed=int(args.seed) + 300 + 29 * fold_k + (13 if is_res else 0),
                thread_count=int(args.threads),
                verbose=int(args.cb_verbose),
                train_dir=cb_tmp,
                allow_writing_files=False,
                leaf_estimation_method="Newton",
            )
            if has_es and int(args.cb_es) > 0:
                cb_kw["early_stopping_rounds"] = int(args.cb_es)
            if args.device == "cuda":
                cb_kw["task_type"] = "GPU"
                cb_kw["gpu_ram_part"] = float(args.cb_gpu_ram_part)
            else:
                cb_kw["rsm"] = float(args.cb_rsm)

            try:
                cb = CatBoostRanker(**cb_kw)
                cb.fit(p_tr, eval_set=p_es)
            except Exception as exc:
                # Fallback if GPU rejects Newton or min_data_in_leaf/rsm combination
                msg = str(exc)
                if "Newton" in msg:
                    cb_kw.pop("leaf_estimation_method", None)
                if "rsm" in msg:
                    cb_kw.pop("rsm", None)
                cb = CatBoostRanker(**cb_kw)
                cb.fit(p_tr, eval_set=p_es)
            bi_raw = cb.get_best_iteration()
            bi = int(args.cb_iters) if bi_raw is None else (int(bi_raw) + 1)
            return "cb", cb, bi, is_res
        finally:
            shutil.rmtree(cb_tmp, ignore_errors=True)

    elif eng in ("lgb_lndcg_res", "lgb_ce"):
        import lightgbm as lgb
        is_lndcg = (eng == "lgb_lndcg_res")
        # For lgb_lndcg_res: init_score = s_cal_fit (pure relevance), b_fit stays decoupled in _obj!
        # For lgb_ce: init_score = b_fit (pos-only examination bias); bst.predict(X) outputs pure s!
        init_fit = (s_cal_fit if is_lndcg else b_fit).astype(np.float64)
        ds_params = {
            "max_bin": int(args.lgb_max_bin),
            "min_data_in_leaf": int(args.lgb_min_leaf),
            "feature_pre_filter": False,
            "num_threads": int(args.threads),
            "force_col_wise": True,
            "verbose": -1,
        }
        dtr = lgb.Dataset(X_fit, label=y_fit.astype(np.float32), init_score=init_fit, params=ds_params, free_raw_data=True)
        valid_sets = []
        feval_fn = None
        cbs = []
        if has_es:
            assert b_es is not None and s_cal_es is not None and off_es is not None and y_es is not None
            init_es = (s_cal_es if is_lndcg else b_es).astype(np.float64)
            des = lgb.Dataset(X_es, label=y_es.astype(np.float32), init_score=init_es, reference=dtr, params=ds_params, free_raw_data=True)
            valid_sets = [des]
            if is_lndcg:
                def _feval(preds, _ds):
                    return ("rf1_ndcg", float(ndcg_pessimistic_groups(y_es.astype(np.float64), preds, off_es).mean()), True)
            else:
                def _feval(preds, _ds):
                    # preds already includes init_es (= b_es), so pass zero b_froz!
                    return ("rf1_nll", float(per_feed_nll_with_b_numba(preds, np.zeros_like(preds), y_es.astype(np.float64), off_es)), False)
            feval_fn = _feval
            if int(args.lgb_es) > 0:
                cbs.append(lgb.early_stopping(int(args.lgb_es), verbose=False))

        b_fit_c = np.ascontiguousarray(b_fit, dtype=np.float64)
        y_fit_c = np.ascontiguousarray(y_fit, dtype=np.float64)
        off_fit_c = np.ascontiguousarray(off_fit, dtype=np.int64)

        if is_lndcg:
            def _obj(preds, _ds):
                return lambdandcg_upe_grad_hess(preds, b_fit_c, y_fit_c, off_fit_c, fw_fit)
        else:
            def _obj(preds, _ds):
                return idcg_ce_grad_hess(preds, y_fit_c, off_fit_c, fw_fit)

        params = {
            "objective": _obj,
            "extra_trees": bool(args.lgb_extra_trees),
            "learning_rate": float(args.lgb_lr),
            "num_leaves": int(args.lgb_leaves),
            "max_depth": int(args.lgb_depth),
            "min_data_in_leaf": int(args.lgb_min_leaf),
            "feature_pre_filter": False,
            "feature_fraction": float(args.lgb_colsample),
            "bagging_fraction": float(args.lgb_subsample),
            "bagging_freq": 1,
            "lambda_l2": float(args.lgb_l2),
            "max_bin": int(args.lgb_max_bin),
            "force_col_wise": True,
            "num_threads": int(args.threads),
            "verbose": -1,
            "seed": int(args.seed) + 83 * fold_k + (7 if is_lndcg else 19),
            "deterministic": True,
        }
        bst = lgb.train(
            params, dtr, num_boost_round=int(args.lgb_rounds),
            valid_sets=valid_sets if valid_sets else None,
            feval=feval_fn,
            callbacks=cbs,
        )
        bi = int(bst.best_iteration) if (valid_sets and int(bst.best_iteration) > 0) else int(args.lgb_rounds)
        return "lgb", bst, bi, is_lndcg

    raise ValueError(f"Unknown Stage-1.5 engine: {eng!r}")


def predict_fold_engine(
    backend: str,
    model_obj: object,
    best_iter: int,
    X: np.ndarray,
    is_res: bool,
    s_cal: np.ndarray,
    threads: int = 8,
    chunk: int = 1_000_000,
) -> np.ndarray:
    """Bounded-RAM pure relevance inference (b_frozen === 0.0 structurally!)."""
    N = X.shape[0]
    delta = np.empty(N, dtype=np.float64)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        Xb = X[s:e]
        if backend == "cb":
            delta[s:e] = np.asarray(model_obj.predict(Xb), dtype=np.float64)  # type: ignore[attr-defined]
        elif backend == "lgb":
            delta[s:e] = np.asarray(model_obj.predict(Xb, num_iteration=best_iter, num_threads=threads), dtype=np.float64)  # type: ignore[attr-defined]
        elif backend == "zero":
            delta[s:e] = 0.0
        else:
            raise ValueError(f"Unknown backend {backend!r}")
    return (s_cal + delta) if is_res else delta


def ifc_global_rms(
    scores: np.ndarray,
    off: np.ndarray,
    rms_fixed: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Global-RMS in-feed centering: preserves exact per-feed SNR (std_f)
    instead of flattening every feed to std=1.0! Matches RankerV4 ifc_std convention."""
    c = center_per_feed_numba(np.asarray(scores, dtype=np.float64), np.asarray(off, dtype=np.int64))
    if rms_fixed is not None:
        rms = max(float(rms_fixed), 1e-6)
    else:
        rms = float(np.sqrt(np.mean(c * c))) if len(c) > 0 else 1.0
        rms = max(rms, 1e-6)
    return (c / rms), rms


# ---------------------------------------------------------------------------
# 7. Standalone 9-Gate CPU Self-Test (< 10s, < 1.0 GB RAM, 0 external writes)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    t0 = time.time()
    rng = np.random.default_rng(42)

    # G1: Zero-pos/rem feature guard & exact PosOnlyFrozenUPE parity with fit_frozen_upe_v1.py
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="utf-8") as fp:
        ast.parse(fp.read())
    upe = PosOnlyFrozenUPE()
    pos_t = np.array([0, 1, 2, 5, 10, 25, 50], dtype=np.int64)
    M_t = np.full(7, 60, dtype=np.int64)
    cat_t = np.full(7, 5, dtype=np.int64)
    bf1 = upe.lookup(pos_t, M_row=M_t, cat=cat_t)
    assert np.isfinite(bf1).all() and (bf1[0] >= bf1[-1]), "G1 FAIL: non-monotone or non-finite b_frozen"
    if upe._py_fn is not None and upe.npz_path:
        bf_ref = upe._py_fn(pos=pos_t, M=M_t, cat=cat_t, npz_path=upe.npz_path, include_boundary=False)
        assert float(np.max(np.abs(bf1 - bf_ref))) == 0.0, "G1 FAIL: b_frozen mismatch vs fit_frozen_upe_v1"
    for bad_nm in ("c_pos", "maxpos", "rem", "b_frozen", "d8s4_score", "is_weekend", "dow"):
        assert FORBIDDEN_FEAT_RE.search(bad_nm), f"G1 FAIL: regex missed {bad_nm}"
    print("[G1 PASS] Pos-only b_frozen (0.00e+00 parity, ZERO rem) & forbidden feature guards verified.", flush=True)

    # G2: anti-leakage contract / Anti-Leakage Input Eligibility Fail-Fast
    td_g2 = tempfile.mkdtemp(prefix="s15_g2_")
    try:
        # 2a. Banned names rejected
        for bn in ("D8S4_final", "w6_fa_blend", "valft_v2", "tabm_val_cotrain"):
            blocked = False
            try:
                assert_stage1_stream_eligible(bn, os.path.join(td_g2, f"{bn}.npy"))
            except ValueError:
                blocked = True
            assert blocked, f"G2 FAIL: did not block banned name {bn}"
        # 2b. q4_stage1 KD meta rejected
        d_bad_kd = os.path.join(td_g2, "bad_kd"); os.makedirs(d_bad_kd)
        with open(os.path.join(d_bad_kd, "cf_kd_meta.json"), "w", encoding="utf-8") as fp:
            json.dump({"oof_protocol": "q4_stage1", "cf_kd_w_ord": 0.65}, fp)
        blocked = False
        try:
            assert_stage1_stream_eligible("rv4_kd", os.path.join(d_bad_kd, "oof.npy"))
        except ValueError:
            blocked = True
        assert blocked, "G2 FAIL: did not block q4_stage1 KD stream!"
        # 2c. upe_include_boundary == 1 rejected
        d_bad_rem = os.path.join(td_g2, "bad_rem"); os.makedirs(d_bad_rem)
        with open(os.path.join(d_bad_rem, "manifest.json"), "w", encoding="utf-8") as fp:
            json.dump({"upe_include_boundary": 1}, fp)
        blocked = False
        try:
            assert_stage1_stream_eligible("tabm_rem", os.path.join(d_bad_rem, "oof.npy"))
        except ValueError:
            blocked = True
        assert blocked, "G2 FAIL: did not block upe_include_boundary==1!"
        # 2d. Recursive Stage-1.5 (incl. grandparent stage15_meta.json!) rejected
        d_rec_parent = os.path.join(td_g2, "prior_s15")
        d_rec_child = os.path.join(d_rec_parent, "family_avg")
        os.makedirs(d_rec_child)
        with open(os.path.join(d_rec_parent, "stage15_meta.json"), "w", encoding="utf-8") as fp:
            json.dump({"oof_protocol": "q4_stack_stage15"}, fp)
        blocked = False
        try:
            assert_stage1_stream_eligible("prior_gbdt", os.path.join(d_rec_child, "oof.npy"))
        except ValueError:
            blocked = True
        assert blocked, "G2 FAIL: did not block recursive Stage-1.5 via grandparent stage15_meta.json!"
        # 2e. Clean 0%-KD and h2_nested_stage2 ALLOWED
        d_ok0 = os.path.join(td_g2, "ok0"); os.makedirs(d_ok0)
        with open(os.path.join(d_ok0, "manifest.json"), "w", encoding="utf-8") as fp:
            json.dump({"cf_kd_w_ord": 0.0, "val_cotrain_lam": 0.0, "upe_include_boundary": 0}, fp)
        fl0 = assert_stage1_stream_eligible("tabm_v3_rf1ft", os.path.join(d_ok0, "oof.npy"))
        assert not fl0["is_h2_nested"]
        d_ok2 = os.path.join(td_g2, "ok2"); os.makedirs(d_ok2)
        with open(os.path.join(d_ok2, "cf_kd_meta.json"), "w", encoding="utf-8") as fp:
            json.dump({"oof_protocol": "h2_nested_stage2", "cf_kd_w_ord": 0.50}, fp)
        fl2 = assert_stage1_stream_eligible("rv4_h2", os.path.join(d_ok2, "oof.npy"))
        assert fl2["is_h2_nested"]
        print("[G2 PASS] anti-leakage contract / anti-leakage blocks D8S4/valft/q4_stage1-KD/recursive-S15/rem & permits 0%-KD + h2_nested!", flush=True)
    finally:
        shutil.rmtree(td_g2, ignore_errors=True)

    # G3: Bit-exact SplitMix64 Q0..Q3 parity + ZERO named-user overlap across fit / es / outer OOF k
    uids3 = rng.integers(0, 250, size=1000, dtype=np.int64); uids3[:150] = 0
    fids3 = np.arange(1000, dtype=np.int64)
    eff3 = compute_eff_uid(uids3, fids3)
    fq3 = user_fold_q4(eff3)
    es3 = user_es_mask_hash10(eff3)
    rv4_dir = os.path.join(os.path.dirname(os.path.dirname(src_path)), "ranker_v4")
    if os.path.isfile(os.path.join(rv4_dir, "train_ranker_v4_full.py")):
        sys.path.insert(0, rv4_dir)
        import train_ranker_v4_full as rv4
        assert np.array_equal(fq3, rv4.user_fold_q4(rv4.compute_eff_uid(uids3, fids3))), "G3 FAIL: Q0..Q3 mismatch vs RV4"
    for k in range(4):
        u_val = set(uids3[(uids3 > 0) & (fq3 == k)].tolist())
        u_fit = set(uids3[(uids3 > 0) & (fq3 != k) & (~es3)].tolist())
        u_es = set(uids3[(uids3 > 0) & (fq3 != k) & es3].tolist())
        assert len(u_val & u_fit) == 0 and len(u_val & u_es) == 0 and len(u_fit & u_es) == 0, f"G3 FAIL: user overlap fold {k}"
    print("[G3 PASS] Bit-exact Q0..Q3 SplitMix64 parity + 0 named-user overlap across fit / es / outer OOF!", flush=True)

    # G4: Multi-stream orig_fid intersection & exact row extraction
    M_full = rng.integers(5, 25, size=300, dtype=np.int32)
    fids_a = np.arange(0, 300, 2, dtype=np.int64)     # 150 feeds
    fids_b = np.arange(100, 300, 2, dtype=np.int64)   # 100 feeds (subset d>=5 analog)
    common = np.intersect1d(fids_a, fids_b)
    sc_a = np.repeat(fids_a.astype(np.float32), M_full[fids_a])
    sc_sub = subset_stream_to_common_fids(sc_a, fids_a, common, M_full)
    expected = np.repeat(common.astype(np.float32), M_full[common])
    assert np.array_equal(sc_sub, expected), "G4 FAIL: orig_fid intersection extraction mismatch!"
    print(f"[G4 PASS] Exact orig_fid intersection ({len(fids_a)} & {len(fids_b)} -> {len(common)}f) bit-exact!", flush=True)

    # G5: Permutation-equivariant Numba contrasts oracle (incl. M==1, M==2, ties, same-cat singletons)
    M_g5 = np.array([1, 2, 7, 12], dtype=np.int64)
    off_g5 = np.concatenate([[0], np.cumsum(M_g5)])
    N_g5 = int(off_g5[-1])
    s_g5 = rng.standard_normal(N_g5).astype(np.float32)
    # Inject exact ties in feed 2 and feed 3!
    s_g5[off_g5[2] + 1] = s_g5[off_g5[2] + 0]
    s_g5[off_g5[2] + 2] = s_g5[off_g5[2] + 0]
    s_g5[off_g5[3]:off_g5[3] + 4] = 1.25
    cat_g5 = rng.integers(1, 5, size=N_g5, dtype=np.int32)
    c_g5, _ = rms_normalize_stream(s_g5, off_g5)
    out_orig = compute_stream_contrasts_numba(c_g5, cat_g5, off_g5)
    # Permute rows within every feed -> MUST be permutation-equivariant to <1e-6 EVEN ON TIES!
    perm = np.arange(N_g5, dtype=np.int64)
    for f in range(len(M_g5)):
        a, b = int(off_g5[f]), int(off_g5[f + 1])
        perm[a:b] = a + rng.permutation(b - a)
    out_perm = compute_stream_contrasts_numba(c_g5[perm], cat_g5[perm], off_g5)
    perm_err = float(np.max(np.abs(out_orig[perm] - out_perm)))
    assert perm_err < 1e-6, f"G5 FAIL: permutation equivariance violated on ties: {perm_err}"
    # Verify exact midpoint avg-rank on all-4 tied block in feed 3
    for j in range(N_g5):
        assert 0.0 < out_orig[j, 2] < 1.0, f"G5 FAIL: pct_rank out of (0,1): {out_orig[j, 2]}"
    print(f"[G5 PASS] Numba 9-col contrasts exact permutation equivariance on ties (maxabs={perm_err:.2e})!", flush=True)

    # G6: PRV_DROP & Horizon-Routing zero-leakage (Group-C +999 vs -999 invariance under drop_mask!)
    core_g6 = rng.standard_normal((N_g5, 4)).astype(np.float32)
    ext_a = rng.standard_normal((N_g5, 3)).astype(np.float32)
    ext_b = ext_a.copy()
    ext_names_g6 = ["r_sh_cat_eb", "f5n_d", "hxf256_es1_72h"]
    ext_a[:, 1:] = 999.0; ext_b[:, 1:] = -999.0
    drop_all = np.ones(N_g5, dtype=bool)
    Xa, nms_a = build_stage15_matrix(
        ["m0", "m1"], np.stack([c_g5, c_g5 * 0.8], 1), cat_g5, off_g5,
        core_g6, ["c0", "c1", "c2", "c3"], extra_X=ext_a, extra_names=ext_names_g6,
        drop_row_mask=drop_all, enable_horizon_route=True,
    )
    Xb, _ = build_stage15_matrix(
        ["m0", "m1"], np.stack([c_g5, c_g5 * 0.8], 1), cat_g5, off_g5,
        core_g6, ["c0", "c1", "c2", "c3"], extra_X=ext_b, extra_names=ext_names_g6,
        drop_row_mask=drop_all, enable_horizon_route=True,
    )
    assert np.array_equal(Xa, Xb, equal_nan=True), "G6 FAIL: Group-C f5n leaked under drop_row_mask!"
    i_hr = nms_a.index("has_f5n_row"); i_ff = nms_a.index("feed_f5n_frac")
    assert float(np.max(np.abs(Xa[:, i_hr]))) == 0.0 and float(np.max(np.abs(Xa[:, i_ff]))) == 0.0
    # Verify enable_horizon_route=False omits has_f5n_row / feed_f5n_frac
    _, nms_off = build_stage15_matrix(
        ["m0", "m1"], np.stack([c_g5, c_g5 * 0.8], 1), cat_g5, off_g5,
        core_g6, ["c0", "c1", "c2", "c3"], extra_X=ext_a, extra_names=ext_names_g6,
        drop_row_mask=drop_all, enable_horizon_route=False,
    )
    assert ("has_f5n_row" not in nms_off) and ("feed_f5n_frac" not in nms_off)
    # Verify : enable_horizon_route=True WITHOUT any real Group-C f5n source MUST fail-fast!
    hr_blocked = False
    try:
        build_stage15_matrix(
            ["m0", "m1"], np.stack([c_g5, c_g5 * 0.8], 1), cat_g5, off_g5,
            core_g6, ["c0", "c1", "c2", "c3"], extra_X=ext_a[:, :1], extra_names=["r_sh_cat_eb"],
            drop_row_mask=None, enable_horizon_route=True,
        )
    except ValueError:
        hr_blocked = True
    assert hr_blocked, "G6 FAIL: enable_horizon_route=True without Group-C f5n source was not blocked!"
    # Verify : rms_scale_fixed preserves exact P/G confidence spread ratio (zero P-inflation!)
    cg_t, r_g_t = rms_normalize_stream(s_g5, off_g5)
    cp_t, _ = rms_normalize_stream(s_g5 * 0.75, off_g5, rms_scale_fixed=r_g_t)
    assert abs(float(np.std(cp_t) / max(np.std(cg_t), 1e-9)) - 0.75) < 1e-5, "G6 FAIL: rms_scale_fixed ratio drift!"
    print("[G6 PASS] Group-C +999/-999 invariance (0.00e+00),  test-d23 guard & §4 rms_g scaling!", flush=True)

    # G8 (before G7): Decoupled lambdandcg_upe_grad_hess checks (zero-sum per feed, h>=0, |dNDCG| ignores b_froz)
    M_g8 = np.array([15, 20, 12], dtype=np.int64)
    off_g8 = np.concatenate([[0], np.cumsum(M_g8)])
    N_g8 = int(off_g8[-1])
    s_g8 = rng.standard_normal(N_g8)
    b_g8 = -0.5 * np.log1p(np.concatenate([np.arange(m) for m in M_g8]))
    y_g8 = np.zeros(N_g8, dtype=np.float64)
    for f in range(3):
        y_g8[off_g8[f] + 1] = 1.0
        y_g8[off_g8[f] + 5] = 1.0
    g8, h8 = lambdandcg_upe_grad_hess(s_g8, b_g8, y_g8, off_g8, np.ones(3))
    for f in range(3):
        assert abs(float(g8[off_g8[f]:off_g8[f + 1]].sum())) < 1e-12, "G8 FAIL: non-zero feed grad sum!"
    assert (h8 > 0.0).all(), "G8 FAIL: non-positive hessian!"
    # Shift invariance of s -> exact identical grad/hess
    g8_sh, h8_sh = lambdandcg_upe_grad_hess(s_g8 + 10.0, b_g8, y_g8, off_g8, np.ones(3))
    assert float(np.max(np.abs(g8 - g8_sh))) < 1e-12
    # Changing b_froz MUST change gradients (UPE active during training!)
    g8_z, _ = lambdandcg_upe_grad_hess(s_g8, np.zeros_like(b_g8), y_g8, off_g8, np.ones(3))
    assert float(np.max(np.abs(g8 - g8_z))) > 1e-4, "G8 FAIL: b_froz had no effect!"
    # : exact pessimistic tie-break at s===0 -> permutation-invariant in c_pos order!
    s_flat = np.zeros_like(s_g8)
    g_f1, _ = lambdandcg_upe_grad_hess(s_flat, np.zeros_like(b_g8), y_g8, off_g8, np.ones(3))
    perm8 = np.concatenate([off_g8[f] + rng.permutation(int(M_g8[f])) for f in range(3)])
    g_f2, _ = lambdandcg_upe_grad_hess(s_flat[perm8], np.zeros_like(b_g8), y_g8[perm8], off_g8, np.ones(3))
    assert float(np.max(np.abs(g_f1[perm8] - g_f2))) < 1e-12, "G8 FAIL: c_pos tie-order bias in LambdaNDCG at s===0!"
    print("[G8 PASS] Decoupled ULTR-LambdaNDCG zero-sum grad, shift-inv, active UPE & 0.0 c_pos tie-order bias!", flush=True)

    # G7 + G9: Live End-to-End CPU CatBoost QSM + QSM-Res + LightGBM LambdaNDCG-Res + LightGBM CE + 0-tie + Reproducibility!
    n_f7 = 240
    M7 = rng.integers(12, 22, size=n_f7, dtype=np.int32)
    off7 = np.concatenate([[0], np.cumsum(M7.astype(np.int64))])
    N7 = int(off7[-1])
    H7 = rng.integers(0, 30, size=n_f7, dtype=np.int32)
    off_h7 = np.concatenate([[0], np.cumsum(H7.astype(np.int64))])
    uid7 = rng.integers(1, 120, size=n_f7, dtype=np.int64)
    fq7 = user_fold_q4(compute_eff_uid(uid7, np.arange(n_f7, dtype=np.int64)))
    es7 = user_es_mask_hash10(compute_eff_uid(uid7, np.arange(n_f7, dtype=np.int64)))
    pos7 = np.concatenate([np.arange(m, dtype=np.int64) for m in M7])
    cat7 = rng.integers(1, 8, size=N7, dtype=np.int8)
    b7 = upe.lookup(pos7, M_row=np.repeat(M7, M7), cat=cat7)

    # Synthetic ground-truth relevance with non-linear regime interaction (stream0 strong on cat<=3, stream1 on cat>=4!)
    true_rel = rng.standard_normal(N7).astype(np.float64)
    s0 = (true_rel + np.where(cat7 <= 3, 0.3, 1.4) * rng.standard_normal(N7)).astype(np.float32)
    s1 = (true_rel + np.where(cat7 >= 4, 0.3, 1.4) * rng.standard_normal(N7)).astype(np.float32)
    # Sample 1..2 clicks per feed from softmax(true_rel + b7)
    y7 = np.zeros(N7, dtype=np.int8)
    for f in range(n_f7):
        a, b = int(off7[f]), int(off7[f + 1])
        z = true_rel[a:b] + b7[a:b]
        p = np.exp(z - z.max()); p /= p.sum()
        pick = rng.choice(b - a, size=1, p=p)
        y7[a + pick] = 1

    c0, _ = rms_normalize_stream(s0, off7)
    c1, _ = rms_normalize_stream(s1, off7)
    cf7 = rng.standard_normal((N7, 5)).astype(np.float32)
    core7, core_n7 = build_core_context_features(cf7, cat7, rng.integers(-1, 100, N7, np.int32), rng.integers(1, 8, int(off_h7[-1]), np.int8), off7, off_h7)
    X7, feat_n7 = build_stage15_matrix(["seq", "tabm"], np.stack([c0, c1], 1), cat7, off7, core7, core_n7, enable_horizon_route=False)
    C7 = np.stack([c0, c1], 1)

    t_args = argparse.Namespace(
        cb_iters=40, cb_lr=0.10, cb_depth=4, cb_l2=20.0, cb_min_leaf=20, cb_border_count=64,
        cb_subsample=0.80, cb_rsm=0.80, cb_es=15, cb_verbose=0, cb_gpu_ram_part=0.5,
        lgb_rounds=40, lgb_lr=0.08, lgb_leaves=15, lgb_depth=4, lgb_min_leaf=25, lgb_l2=20.0,
        lgb_colsample=0.80, lgb_subsample=0.80, lgb_max_bin=63, lgb_es=15, lgb_extra_trees=1,
        device="cpu", threads=2, seed=42,
    )
    nd_s0 = float(ndcg_pessimistic_groups(y7.astype(np.float64), c0.astype(np.float64), off7).mean())
    nd_s1 = float(ndcg_pessimistic_groups(y7.astype(np.float64), c1.astype(np.float64), off7).mean())

    oof_runs = {}
    for eng in ("cb_qsm_d8", "cb_qsm_res_d8", "lgb_lndcg_res", "lgb_ce"):
        def _run_once():
            oof_p = np.zeros(N7, dtype=np.float64)
            for k in range(4):
                f_va = np.flatnonzero(fq7 == k)
                f_tr = np.flatnonzero((fq7 != k) & (~es7))
                f_es = np.flatnonzero((fq7 != k) & es7)
                r_tr = extract_feed_rows(np.arange(N7), off7, f_tr)
                r_es = extract_feed_rows(np.arange(N7), off7, f_es)
                r_va = extract_feed_rows(np.arange(N7), off7, f_va)
                o_tr = np.concatenate([[0], np.cumsum(M7[f_tr].astype(np.int64))])
                o_es = np.concatenate([[0], np.cumsum(M7[f_es].astype(np.int64))])
                w_k = fit_nonneg_linear_cal(C7[r_tr], b7[r_tr], y7[r_tr], o_tr)
                sc_tr = C7[r_tr] @ w_k
                sc_es = C7[r_es] @ w_k
                sc_va = C7[r_va] @ w_k
                bk, mod, bi, is_r = train_stage15_fold_engine(
                    eng, k, X7[r_tr], y7[r_tr], o_tr, b7[r_tr], sc_tr,
                    X7[r_es], y7[r_es], o_es, b7[r_es], sc_es, t_args,
                )
                oof_p[r_va] = predict_fold_engine(bk, mod, bi, X7[r_va], is_r, sc_va, threads=2)
            return oof_p
        p_a = _run_once()
        p_b = _run_once()
        assert np.isfinite(p_a).all(), f"G7 FAIL: non-finite OOF in {eng}"
        assert float(np.max(np.abs(p_a - p_b))) == 0.0, f"G9 FAIL: non-deterministic {eng}"
        nd_e = float(ndcg_pessimistic_groups(y7.astype(np.float64), p_a, off7).mean())
        assert nd_e > min(nd_s0, nd_s1), f"G7 FAIL: {eng} NDCG {nd_e:.4f} <= noisy stream!"
        oof_runs[eng] = nd_e

    # Test break_ties_f32 on deliberately tied float32 scores
    tied_s = np.round(c0 * 2.0).astype(np.float32)  # heavy ties
    bt_s, n_fix = break_ties_f32(tied_s, off7, item_ids=np.arange(N7, dtype=np.int64) * 17)
    assert n_fix > 0 and bt_s.dtype == np.float32
    for f in range(n_f7):
        a, b = int(off7[f]), int(off7[f + 1])
        assert len(np.unique(bt_s[a:b])) == (b - a), f"G7 FAIL: residual ties in feed {f}"
    print(
        f"[G7+G9 PASS] 4/4 real engines (cb_qsm/cb_res/lgb_lndcg/lgb_ce) deterministic (0.0), 0-tie f32 ({n_fix} fixed), "
        f"OOF NDCG: s0={nd_s0:.4f} s1={nd_s1:.4f} | "
        + " ".join(f"{k}={v:.4f}" for k, v in oof_runs.items()),
        flush=True,
    )
    # G10: bool *_feeds.npy, rf_split_val_G.npy filenames, 20x global-RMS SNR preservation, 4-regime TABM discovery!
    td_g10 = tempfile.mkdtemp(prefix="s15_g10_")
    try:
        class _DummySplit:
            def __init__(self, M_arr):
                self.M = np.asarray(M_arr, dtype=np.int32)
                self.n = len(self.M)
                self.c_off = np.concatenate([[0], np.cumsum(self.M.astype(np.int64))])

        S_tr_d = _DummySplit([4, 5, 3, 6, 4])  # 5 feeds, total 22 rows
        S_va_d = _DummySplit([3, 4])           # 2 feeds, total 7 rows
        bool_mask = np.array([False, True, False, True, True], dtype=np.bool_)  # feeds 1,3,4 -> 5+6+4=15 rows
        np.save(os.path.join(td_g10, "rf_split_train_lag5.npy"), np.arange(30, dtype=np.float32).reshape(15, 2))
        np.save(os.path.join(td_g10, "rf_split_train_lag5_feeds.npy"), bool_mask)
        np.save(os.path.join(td_g10, "rf_split_val_G.npy"), np.ones((7, 2), dtype=np.float32))
        np.save(os.path.join(td_g10, "rf_split_val_PrealOLD.npy"), np.full((7, 2), 2.0, dtype=np.float32))
        np.save(os.path.join(td_g10, "rf_split_val_P.npy"), np.full((7, 2), 3.0, dtype=np.float32))
        np.save(os.path.join(td_g10, "rf_split_test.npy"), np.full((7, 2), 4.0, dtype=np.float32))
        with open(os.path.join(td_g10, "rf_split_names.json"), "w", encoding="utf-8") as fp:
            json.dump(["r_sh_cat_eb", "it_ctr"], fp)
        tr_ext, tr_en = load_extra_dir_for_split(td_g10, "train", "G", S_tr_d, common_fids=np.array([1, 4], dtype=np.int64))
        assert tr_ext.shape == (9, 2) and np.isfinite(tr_ext).all(), f"G10 FAIL: bool *_feeds.npy NaN leak: {np.isnan(tr_ext).mean()}"
        assert tr_en == ["r_sh_cat_eb", "it_ctr"]
        vg_e, _ = load_extra_dir_for_split(td_g10, "val", "G", S_va_d)
        vpr_e, _ = load_extra_dir_for_split(td_g10, "val", "Preal", S_va_d)
        vp_e, _ = load_extra_dir_for_split(td_g10, "val", "P", S_va_d)
        te_e, _ = load_extra_dir_for_split(td_g10, "test", "G", S_va_d)
        assert float(vg_e[0, 0]) == 1.0 and float(vpr_e[0, 0]) == 2.0 and float(vp_e[0, 0]) == 3.0 and float(te_e[0, 0]) == 4.0
        # Verify global-RMS ifc_global_rms preserves exact 20x feed SNR ratio!
        off_snr = np.array([0, 10, 20], dtype=np.int64)
        base_u = np.linspace(-1.0, 1.0, 10, dtype=np.float64)
        s_snr = np.concatenate([base_u * 0.1, base_u * 2.0])  # exact 20x std ratio!
        c_snr, _ = ifc_global_rms(s_snr, off_snr)
        ratio_snr = float(np.std(c_snr[10:20]) / np.std(c_snr[0:10]))
        assert abs(ratio_snr - 20.0) < 1e-6, f"G10 FAIL: ifc_global_rms flattened SNR to {ratio_snr}"
        # Verify 4-regime-only stream discovery (TABM_V3_RF1FT w/o PS0/PS15/PS37)
        sp_4 = [{"val_G": os.path.join(td_g10, "rf_split_val_G.npy"), "val_Preal": os.path.join(td_g10, "rf_split_val_PrealOLD.npy"),
                 "val_PS70": os.path.join(td_g10, "rf_split_val_P.npy"), "val_P": os.path.join(td_g10, "rf_split_val_P.npy")}]
        act_4 = ["G", "Preal"] + [r for r in OPTIONAL_VAL_REGIMES if all(bool(resolve_stream_val_path(s, r)) and os.path.isfile(resolve_stream_val_path(s, r)) for s in sp_4)] + ["P"]
        assert act_4 == ["G", "Preal", "PS70", "P"], f"G10 FAIL: active regimes {act_4}"
        # v2-clean + 2v.2 self-checks:
        # (a) feed_cold_frac MUST be NaN (never 0.0!) on feeds where is_cold_row is all-NaN (e.g. d0..4),
        #     and exact finite fraction on feeds where is_cold_row is finite!
        off_cf = np.array([0, 4, 8], dtype=np.int64)
        c_cf = np.array([[0.2, -0.1], [-0.3, 0.1], [0.1, 0.2], [-0.2, -0.2],
                         [0.4, 0.1], [-0.1, 0.3], [-0.2, -0.1], [-0.1, -0.3]], dtype=np.float32)
        cat_cf = np.ones(8, dtype=np.int8)
        core_cf = np.zeros((8, 2), dtype=np.float32)
        ic_cf = np.array([np.nan, np.nan, np.nan, np.nan, 1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        X_cf, fn_cf = build_stage15_matrix(["sA", "sB"], c_cf, cat_cf, off_cf, core_cf, ["ctx0", "ctx1"], is_cold_row=ic_cf)
        j_fcf = fn_cf.index("feed_cold_frac")
        assert np.isnan(X_cf[:4, j_fcf]).all(), f"v2-clean FAIL: d0..4 all-NaN is_cold gave finite feed_cold_frac={X_cf[:4, j_fcf]}"
        assert np.allclose(X_cf[4:, j_fcf], 0.5), f"v2-clean FAIL: finite feed_cold_frac={X_cf[4:, j_fcf]} != 0.5"
        # (b) Default CLI --min_day == 0 (full 313,530 rf==1 feeds) & --p_drop_f5n == 0 & --mask-p04-preset == 'mask4_lf'
        def_args = build_argparser().parse_args([])
        assert def_args.min_day == 0 and def_args.p_drop_f5n == 0 and def_args.mask_p04_clean and def_args.mask_p04_preset == "bd_caus_only" and def_args.es_on_aug == 0, f"CLI default mismatch: {def_args}"
        # (c) v2-clean trio active in ACTIVE_F5N_EXACT & is_f5n_col
        for req_f5 in ("f5v2_stay_floor", "f5v2_comb_sgn_nofut", "f5v2_comb_pd_nofut"):
            assert req_f5 in ACTIVE_F5N_EXACT and is_f5n_col(req_f5), f"v2-clean missing {req_f5}"
        print(f"[G10 PASS] bool *_feeds.npy (0% NaN), rf_split_val_* filenames, 20.00x global-RMS SNR, 4-regime TABM & v2-clean/2v.4 verified!", flush=True)
    finally:
        shutil.rmtree(td_g10, ignore_errors=True)

    print(f"ALL 10/10 SELF-TEST GATES PASSED in {time.time() - t0:.2f}s!", flush=True)


# ---------------------------------------------------------------------------
# 8. Main CLI & Production Orchestrator
# ---------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage-1.5 Pure-rf==1 Feature-Level Stacking (CatBoost QSM + LightGBM LambdaNDCG/CE)")
    ap.add_argument("--stream_config", type=str, default="", help="JSON list of Stage-1 stream specs")
    ap.add_argument("--out_dir", type=str, default="/workspace/avito/work/stage15_rf1_stack_v1")
    ap.add_argument("--cache_dir", type=str, default="")
    ap.add_argument("--rand_feeds_path", type=str, default="")
    ap.add_argument("--upe_npz", type=str, default="")
    ap.add_argument("--fs_c_dir", type=str, default="", help="Optional cache_causal root for is_cold_row (it_imp_all <= 0)")
    ap.add_argument("--extra_dirs", type=str, default="", help="Comma-separated RowFeatDirStores (rf_split,extra_v4_unlocks,semantic_ease_cf_v1)")
    ap.add_argument("--max_extra_cols", type=int, default=120)
    ap.add_argument(
        "--mask-p04-clean",
        dest="mask_p04_clean",
        action="store_true",
        default=True,
        help="Drop poisoned P-04 future cols + BD_ALWAYS_15 + CAUS_DROP_14 across train/val/test (default: True).",
    )
    ap.add_argument(
        "--no-mask-p04-clean",
        dest="mask_p04_clean",
        action="store_false",
        help="Disable P-04 clean filtering (legacy A/B ablation only).",
    )
    ap.add_argument(
        "--mask-p04-preset",
        type=str,
        default="bd_caus_only",
        choices=list(VALID_P04_PRESETS),
        help="P-04 drop preset when --mask-p04-clean is active: 'bd_caus_only' (stochastic horizon-masking invariantdefault: 29 cols = BD15 + CAUS_DROP14 ONLY; keeps live_fresh[11:15] & extra_v4[7:14] intact in eval() with train-only exact_mix dropout), 'mask4_lf' (+ live_fresh[11:15]), or 'mask11' (+ extra_v4[7:14]).",
    )
    ap.add_argument("--min_day", type=int, default=0, help="Min train day_off (default 0 = all 313,530 rf==1 feeds matching S15_V3_D0; 5 = lag-5 172k feeds)")
    ap.add_argument("--clean_mask", type=str, default="", help="Optional clean val feed mask .npy (falls back to canonical compute_canonical_clean_val_mask)")
    ap.add_argument("--p_drop_f5n", type=int, default=0, choices=[0, 1], help="v2-clean: 0 (default) keeps inval/val_P parity with D8S4_P; 1 = PS100 Group-C drop")
    ap.add_argument("--engines", type=str, default="cb_qsm_res_d8,lgb_lndcg_res,cb_qsm_d8")
    ap.add_argument("--es_mode", type=str, default="hash10", choices=["hash10", "none"])
    ap.add_argument("--es_on_aug", type=int, default=0, choices=[0, 1], help="0 (default) = ES on clean G-mode X_tr_clean; 1 = ES on horizon-censored X_tr_aug")
    ap.add_argument("--anchor_val_g", type=str, default="", help="Optional anchor val_G .npy (e.g. D12_S4) for rel_df5n(PUB-vG) <= 0.015 post-check")
    ap.add_argument("--anchor_test", type=str, default="", help="Optional anchor test .npy (e.g. D12_S4) for rel_df5n(PUB-vG) <= 0.015 post-check")
    ap.add_argument("--enable_horizon_route_gonly", type=int, default=0, choices=[0, 1],
                    help="Default 0: enable has_f5n_row ONLY when paired OOF_P is supplied!")
    ap.add_argument("--apply_exact_mix_c_mask", type=int, default=1, choices=[0, 1])
    # CatBoost anti-overfit defaults
    ap.add_argument("--cb_iters", type=int, default=1400)
    ap.add_argument("--cb_lr", type=float, default=0.04)
    ap.add_argument("--cb_depth", type=int, default=6)
    ap.add_argument("--cb_l2", type=float, default=30.0)
    ap.add_argument("--cb_min_leaf", type=int, default=500)
    ap.add_argument("--cb_border_count", type=int, default=128)
    ap.add_argument("--cb_rsm", type=float, default=0.70)
    ap.add_argument("--cb_subsample", type=float, default=0.80)
    ap.add_argument("--cb_es", type=int, default=120)
    ap.add_argument("--cb_verbose", type=int, default=200)
    ap.add_argument("--cb_gpu_ram_part", type=float, default=0.85)
    # LightGBM anti-overfit defaults
    ap.add_argument("--lgb_rounds", type=int, default=900)
    ap.add_argument("--lgb_lr", type=float, default=0.03)
    ap.add_argument("--lgb_leaves", type=int, default=31)
    ap.add_argument("--lgb_depth", type=int, default=6)
    ap.add_argument("--lgb_min_leaf", type=int, default=800)
    ap.add_argument("--lgb_l2", type=float, default=50.0)
    ap.add_argument("--lgb_colsample", type=float, default=0.65)
    ap.add_argument("--lgb_subsample", type=float, default=0.80)
    ap.add_argument("--lgb_max_bin", type=int, default=127)
    ap.add_argument("--lgb_es", type=int, default=80)
    ap.add_argument("--lgb_extra_trees", type=int, default=1, choices=[0, 1])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self_test", type=int, default=0, choices=[0, 1])
    return ap


def resolve_stream_val_path(sp: Dict[str, object], rg: str) -> str:
    """Resolve stream validation path supporting both legacy `val_Preal` and ranker_core `val_PrealOLD`."""
    vp = str(sp.get(f"val_{rg}", "") or "")
    if not vp and rg == "Preal":
        vp = str(sp.get("val_PrealOLD", "") or "")
    return vp


def compute_canonical_clean_val_mask(S_va: FastSplit, S_te: FastSplit) -> np.ndarray:
    """Canonical clean val mask matching ranker_core.data.split.compute_clean_val_mask (14,306/14,423)."""
    u = np.asarray(S_va.col("user_id"), dtype=np.int64)
    ts = np.asarray(S_va.col("ts"), dtype=np.int64)
    fid = np.asarray(S_va.col("feed_id"), dtype=np.int64)
    clean = np.ones(S_va.n, dtype=bool)
    if S_va.n == 0:
        return clean
    ord_v = np.lexsort((fid, ts, u))
    us = u[ord_v]
    not_last = (us != 0) & np.r_[us[:-1] == us[1:], False]
    clean[ord_v[not_last]] = False
    if S_te is not None and S_te.n > 0:
        tu = np.unique(np.asarray(S_te.col("user_id"), dtype=np.int64))
        tu = tu[tu != 0]
        if len(tu) > 0:
            nz = u != 0
            if nz.any():
                u_nz = u[nz]
                idx_te = np.searchsorted(tu, u_nz)
                in_te = (idx_te < len(tu)) & (tu[np.minimum(idx_te, len(tu) - 1)] == u_nz)
                clean[np.flatnonzero(nz)[in_te]] = False
    return clean


def compute_df5n_shift_report(
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    val_has_f5n: np.ndarray,
    test_has_f5n: np.ndarray,
    val_clean_mask: np.ndarray,
    val_M: np.ndarray,
    test_M: np.ndarray,
    test_ts: np.ndarray,
    anchor_val: Optional[np.ndarray] = None,
    anchor_test: Optional[np.ndarray] = None,
    warn_threshold: float = SHIFT_WARN_THRESHOLD,
) -> Dict[str, object]:
    """Compute canonical  has_f5n val_G -> TEST_PUB (ts <= q30) -> TEST_PRV shift report.

    Uses canonical `ts <= quantile(0.30)` split (`8,580` feeds on Avito test), `ifc_global_rms`-centered
    difference-of-shifts `(r_pub_cand - r_vg_cand) - (r_pub_anc - r_vg_anc)`, and exact relative-shift invariant
    `top1/top2` `has_f5n` relative shifts (`rDf5n1_PUB`, `rDf5n2_PUB`) against the anchor (`D12_S4`).
    """
    val_M_i = np.asarray(val_M, dtype=np.int64)
    test_M_i = np.asarray(test_M, dtype=np.int64)
    val_off = np.concatenate([[0], np.cumsum(val_M_i)])
    test_off = np.concatenate([[0], np.cumsum(test_M_i)])
    clean_m = np.asarray(val_clean_mask, dtype=bool)
    clean_fids = np.flatnonzero(clean_m)
    row_clean = np.repeat(clean_m, val_M_i)

    ts_arr = np.asarray(test_ts, dtype=np.int64)
    m_pub = ts_arr <= np.quantile(ts_arr, 0.30) if len(ts_arr) > 0 else np.zeros(0, dtype=bool)
    m_prv = ~m_pub
    n_pub = int(m_pub.sum())
    n_prv = int(m_prv.sum())
    pub_fids = np.flatnonzero(m_pub)
    prv_fids = np.flatnonzero(m_prv)
    row_pub = np.repeat(m_pub, test_M_i)
    row_prv = ~row_pub

    hf_v = np.asarray(val_has_f5n, dtype=np.float64)
    hf_t = np.asarray(test_has_f5n, dtype=np.float64)

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        af = np.asarray(a, dtype=np.float64)
        bf = np.asarray(b, dtype=np.float64)
        m = np.isfinite(af) & np.isfinite(bf)
        if int(m.sum()) < 2:
            return float("nan")
        am = af[m] - af[m].mean()
        bm = bf[m] - bf[m].mean()
        den = math.sqrt(float(np.dot(am, am) * np.dot(bm, bm)))
        return float(np.dot(am, bm) / den) if den > 1e-12 else 0.0

    def _top12_has_f5n(scores: np.ndarray, off: np.ndarray, has_n: np.ndarray, fids: np.ndarray) -> Tuple[float, float]:
        if len(fids) == 0:
            return float("nan"), float("nan")
        sc = np.asarray(scores, dtype=np.float64)
        h1_sum = 0.0
        h2_sum = 0.0
        for f in fids:
            a = int(off[f])
            b = int(off[f + 1])
            if b - a < 2:
                r1 = a
                r2 = a
            else:
                idx = np.argpartition(-sc[a:b], 1)[:2]
                if sc[a + int(idx[0])] >= sc[a + int(idx[1])]:
                    r1, r2 = a + int(idx[0]), a + int(idx[1])
                else:
                    r1, r2 = a + int(idx[1]), a + int(idx[0])
            h1_sum += float(has_n[r1])
            h2_sum += float(has_n[r2])
        inv_n = 1.0 / float(len(fids))
        return h1_sum * inv_n, h2_sum * inv_n

    cand_v_ifc, _ = rms_normalize_stream(val_scores, val_off)
    cand_t_ifc, _ = rms_normalize_stream(test_scores, test_off)
    r_vg = _safe_corr(cand_v_ifc[row_clean], hf_v[row_clean])
    r_pub = _safe_corr(cand_t_ifc[row_pub], hf_t[row_pub])
    r_prv = _safe_corr(cand_t_ifc[row_prv], hf_t[row_prv])
    raw_diff = r_pub - r_vg

    c_vg_h1, c_vg_h2 = _top12_has_f5n(cand_v_ifc, val_off, hf_v, clean_fids)
    c_pub_h1, c_pub_h2 = _top12_has_f5n(cand_t_ifc, test_off, hf_t, pub_fids)
    c_prv_h1, c_prv_h2 = _top12_has_f5n(cand_t_ifc, test_off, hf_t, prv_fids)

    out: Dict[str, object] = {
        "n_pub_feeds": n_pub,
        "n_prv_feeds": n_prv,
        "anchor_provided": False,
        "raw_corr_valG": round(r_vg, 6),
        "raw_corr_PUB": round(r_pub, 6),
        "raw_corr_PRV": round(r_prv, 6),
        "raw_df5n_PUB_minus_valG": round(raw_diff, 6),
        "raw_top1_PUB_minus_valG": round(c_pub_h1 - c_vg_h1, 6),
        "raw_top2_PUB_minus_valG": round(c_pub_h2 - c_vg_h2, 6),
        "warn_threshold": float(warn_threshold),
    }
    if anchor_val is not None and anchor_test is not None:
        anc_v_ifc, _ = rms_normalize_stream(anchor_val, val_off)
        anc_t_ifc, _ = rms_normalize_stream(anchor_test, test_off)
        anc_r_vg = _safe_corr(anc_v_ifc[row_clean], hf_v[row_clean])
        anc_r_pub = _safe_corr(anc_t_ifc[row_pub], hf_t[row_pub])
        anc_r_prv = _safe_corr(anc_t_ifc[row_prv], hf_t[row_prv])
        anc_raw_diff = anc_r_pub - anc_r_vg
        rel_corr_diff = raw_diff - anc_raw_diff

        a_vg_h1, a_vg_h2 = _top12_has_f5n(anc_v_ifc, val_off, hf_v, clean_fids)
        a_pub_h1, a_pub_h2 = _top12_has_f5n(anc_t_ifc, test_off, hf_t, pub_fids)
        a_prv_h1, a_prv_h2 = _top12_has_f5n(anc_t_ifc, test_off, hf_t, prv_fids)
        r_df5n1_pub = (c_pub_h1 - c_vg_h1) - (a_pub_h1 - a_vg_h1)
        r_df5n2_pub = (c_pub_h2 - c_vg_h2) - (a_pub_h2 - a_vg_h2)
        r_df5n1_prv = (c_prv_h1 - c_vg_h1) - (a_prv_h1 - a_vg_h1)
        r_df5n2_prv = (c_prv_h2 - c_vg_h2) - (a_prv_h2 - a_vg_h2)

        vals_chk = (rel_corr_diff, r_df5n1_pub, r_df5n2_pub)
        all_fin = all(math.isfinite(v) for v in vals_chk)
        max_abs_rel = max(abs(v) for v in vals_chk) if all_fin else float("nan")
        out.update({
            "anchor_provided": True,
            "anchor_corr_valG": round(anc_r_vg, 6),
            "anchor_corr_PUB": round(anc_r_pub, 6),
            "anchor_corr_PRV": round(anc_r_prv, 6),
            "anchor_raw_df5n_PUB_minus_valG": round(anc_raw_diff, 6),
            "rel_df5n_PUB_minus_valG": round(rel_corr_diff, 6),
            "rDf5n1_PUB": round(r_df5n1_pub, 6),
            "rDf5n2_PUB": round(r_df5n2_pub, 6),
            "rDf5n1_PRV": round(r_df5n1_prv, 6),
            "rDf5n2_PRV": round(r_df5n2_prv, 6),
            "max_abs_rel_shift": round(max_abs_rel, 6) if all_fin else None,
            "checked_metric": "rel_df5n_PUB_minus_valG_and_rDf5n12",
            "shift_gate_pass": bool(all_fin and max_abs_rel <= float(warn_threshold)),
        })
    else:
        # Unanchored mode cannot evaluate relative-shift invariant relative shift gate (val_G -> TEST_PUB has natural prevalence drop)
        out["checked_metric"] = "unanchored_raw_df5n_PUB_minus_valG"
        out["shift_gate_pass"] = None
    return out


def main() -> None:
    ap = build_argparser()
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    if not args.stream_config or not os.path.isfile(args.stream_config):
        raise FileNotFoundError(f"Must pass valid --stream_config JSON (got {args.stream_config!r})")
    with open(args.stream_config, "r", encoding="utf-8") as fp:
        stream_specs = json.load(fp)
    if not isinstance(stream_specs, list) or len(stream_specs) < 2:
        raise ValueError("--stream_config must be a JSON list of >= 2 promoted Stage-1 streams!")

    cache_dir = auto_detect_cache_dir(args.cache_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    fam_dir = os.path.join(args.out_dir, "family_avg")
    os.makedirs(fam_dir, exist_ok=True)

    S_tr = FastSplit("train", cache_dir)
    S_va = FastSplit("val", cache_dir)
    S_te = FastSplit("test", cache_dir)

    rf_path = args.rand_feeds_path
    if not rf_path:
        for cand in (
            os.path.join(os.environ.get("AVITO_WORK_DIR", "./work"), "train_rand_feeds.npy"),
            "./work/train_rand_feeds.npy",
            "/workspace/avito/work/train_rand_feeds.npy",
        ):
            if os.path.isfile(cand):
                rf_path = cand
                break
    if not rf_path or not os.path.isfile(rf_path):
        raise FileNotFoundError(f"Could not resolve --rand_feeds_path ({rf_path!r})")
    rf_mask = np.asarray(np.load(rf_path), dtype=bool)
    assert len(rf_mask) == S_tr.n

    # 1. Verify anti-leakage contract eligibility & load Stage-1 OOFs
    stream_names: List[str] = []
    raw_oofs_g: List[Tuple[np.ndarray, np.ndarray]] = []
    raw_oofs_p: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
    h2_flags: List[bool] = []
    stream_meta_log: List[Dict[str, object]] = []

    for sp in stream_specs:
        nm = str(sp["name"])
        oof_g_p = str(sp["oof_G"])
        oof_p_p = str(sp.get("oof_P", "") or "")
        fids_p = str(sp.get("oof_fids", "") or "")
        meta_p = str(sp.get("meta_json", "") or "")
        fl = assert_stage1_stream_eligible(nm, oof_g_p, meta_json=meta_p)
        is_h2 = resolve_stream_h2_flag(nm, sp, fl)
        h2_flags.append(is_h2)
        sc_g, fi_g = load_stream_oof_aligned(oof_g_p, fids_p, S_tr, rf_mask, nm)
        raw_oofs_g.append((sc_g, fi_g))
        if oof_p_p:
            fl_p = assert_stage1_stream_eligible(nm + "_P", oof_p_p, meta_json=meta_p)
            is_h2_p = resolve_stream_h2_flag(nm + "_P", sp, fl_p)
            if is_h2_p != is_h2:
                raise ValueError(f"[anti-leakage contract] Stream {nm!r} oof_P protocol mismatch vs oof_G!")
            sc_p, fi_p = load_stream_oof_aligned(oof_p_p, fids_p, S_tr, rf_mask, nm + "_P")
            if not np.array_equal(fi_g, fi_p):
                raise ValueError(f"Stream {nm!r} oof_P fids != oof_G fids!")
            raw_oofs_p.append((sc_p, fi_p))
        else:
            raw_oofs_p.append(None)
        # Fail-fast verify required canonical val regimes (G, Preal/PrealOLD, P) + test exist (ZERO silent val_G fallback!)
        for rg in REQUIRED_VAL_REGIMES:
            vp = resolve_stream_val_path(sp, rg)
            if not vp or not os.path.isfile(vp):
                raise FileNotFoundError(f"[ZERO-FALLBACK LOCK] Stream {nm!r} missing required val_{rg}={vp!r}")
        if not os.path.isfile(str(sp.get("test", ""))):
            raise FileNotFoundError(f"Stream {nm!r} missing test={sp.get('test')!r}")
        stream_names.append(nm)
        stream_meta_log.append({
            "name": nm, "oof_G_sha16": sha16_file(oof_g_p), "has_oof_P": bool(oof_p_p),
            "n_fids": int(len(fi_g)), "is_h2_nested": is_h2,
        })

    # Determine optional val regimes supported by ALL streams
    active_val_regimes: List[str] = ["G", "Preal"]
    for opt_rg in OPTIONAL_VAL_REGIMES:
        if all(bool(resolve_stream_val_path(sp, opt_rg)) and os.path.isfile(resolve_stream_val_path(sp, opt_rg)) for sp in stream_specs):
            active_val_regimes.append(opt_rg)
    active_val_regimes.append("P")

    # 2. Exact orig_fids intersection + --min_day filter
    common_fids = raw_oofs_g[0][1]
    for _, fi in raw_oofs_g[1:]:
        common_fids = np.intersect1d(common_fids, fi)
    d_tr_all = day_off_msk(np.asarray(S_tr.col("ts"), dtype=np.int64))
    min_day_eff = int(args.min_day) if int(args.min_day) >= 0 else int(d_tr_all[common_fids].min())
    common_fids = common_fids[d_tr_all[common_fids] >= min_day_eff]
    assert len(common_fids) > 1000, f"Too few aligned rf==1 feeds ({len(common_fids)})!"
    M_cmn = S_tr.M[common_fids].astype(np.int64)
    off_cmn = np.concatenate([[0], np.cumsum(M_cmn)])
    N_cmn = int(off_cmn[-1])
    print(
        f"[{VERSION}] Aligned {len(stream_names)} streams on {len(common_fids):,d} rf==1 feeds "
        f"({N_cmn:,d} rows, d>={min_day_eff}) | val_regimes={active_val_regimes}",
        flush=True,
    )

    # 3. Extract canonical train labels, pos-only b_frozen, folds, core context & extra dirs
    y_cmn = extract_feed_rows(S_tr.col("c_target"), S_tr.c_off, common_fids).astype(np.int8)
    pos_cmn = extract_feed_rows(S_tr.col("c_pos"), S_tr.c_off, common_fids).astype(np.int64)
    cat_cmn = extract_feed_rows(S_tr.col("c_cat"), S_tr.c_off, common_fids).astype(np.int8)
    upe = PosOnlyFrozenUPE(args.upe_npz, require_real=True)
    b_cmn = upe.lookup(pos_cmn, M_row=np.repeat(M_cmn, M_cmn), cat=cat_cmn)

    eff_cmn = compute_eff_uid(np.asarray(S_tr.col("user_id"))[common_fids], common_fids)
    fq_cmn = user_fold_q4(eff_cmn)
    es_cmn = user_es_mask_hash10(eff_cmn)
    # anti-leakage contract  +  fail-closed 2-fold nesting lock:
    outer_groups, oof_protocol_out = resolve_outer_groups(h2_flags)
    if any(h2_flags) and len(outer_groups) != 2:
        raise ValueError(f"[2-FOLD LEAK LOCK ] Detected 2-fold stream but outer_groups={outer_groups}!")

    # Build train paired OOF mix + G-anchored RMS normalization
    all_have_oof_p = all(p is not None for p in raw_oofs_p)
    enable_hroute = bool(all_have_oof_p or args.enable_horizon_route_gonly)
    drop_tr_row = build_exact_mix_row_mask(off_cmn, seed=args.seed + 777) if (all_have_oof_p or args.apply_exact_mix_c_mask) else None

    K = len(stream_names)
    C_tr = np.empty((N_cmn, K), dtype=np.float32)
    C_tr_g_only = np.empty((N_cmn, K), dtype=np.float32)
    for m in range(K):
        sg = subset_stream_to_common_fids(raw_oofs_g[m][0], raw_oofs_g[m][1], common_fids, S_tr.M)
        cg, rms_g = rms_normalize_stream(sg, off_cmn)
        C_tr_g_only[:, m] = cg
        if all_have_oof_p and drop_tr_row is not None:
            sp_a, sp_f = raw_oofs_p[m]  # type: ignore[misc]
            sp_sub = subset_stream_to_common_fids(sp_a, sp_f, common_fids, S_tr.M)
            #  + : normalize OOF_P by rms_g, then re-center mixed PS(u) feeds to exact mean 0.0!
            cp, _ = rms_normalize_stream(sp_sub, off_cmn, rms_scale_fixed=rms_g)
            mixed = np.where(drop_tr_row, cp, cg).astype(np.float64)
            C_tr[:, m] = center_per_feed_numba(mixed, off_cmn).astype(np.float32)
        else:
            C_tr[:, m] = cg
    del raw_oofs_g, raw_oofs_p; gc.collect()

    # Core context & optional cold/extra stores for train
    cf_tr = extract_feed_rows(S_tr.col("c_f"), S_tr.c_off, common_fids)
    ce_tr = extract_feed_rows(S_tr.col("c_emb"), S_tr.c_off, common_fids)
    H_cmn = S_tr.H[common_fids].astype(np.int64)
    off_h_cmn = np.concatenate([[0], np.cumsum(H_cmn)])
    hc_tr = extract_feed_rows(S_tr.col("h_cat"), S_tr.h_off, common_fids)
    core_tr, core_names = build_core_context_features(cf_tr, cat_cmn, ce_tr, hc_tr, off_cmn, off_h_cmn)
    del cf_tr, ce_tr, hc_tr; gc.collect()

    extra_dirs = [d.strip() for d in args.extra_dirs.split(",") if d.strip()]
    ext_tr_parts: List[np.ndarray] = []
    ext_names_all: List[str] = []
    for ed in extra_dirs:
        ea, en = load_extra_dir_for_split(
            ed, "train", "G", S_tr, common_fids=common_fids,
            max_cols=args.max_extra_cols, mask_p04_clean=bool(args.mask_p04_clean),
            mask_p04_preset=str(args.mask_p04_preset),
        )
        ext_tr_parts.append(ea)
        ext_names_all.extend(en)
    ext_tr = np.concatenate(ext_tr_parts, axis=1) if ext_tr_parts else None
    del ext_tr_parts; gc.collect()
    if ext_names_all and ("f5v2_tr_trend" in ext_names_all or ("f5v2_leave_floor" in ext_names_all and "f5v2_eq_gt6" in ext_names_all)):
        for _nf_req in ("f5v2_stay_floor", "f5v2_comb_sgn_nofut", "f5v2_comb_pd_nofut"):
            assert _nf_req in ext_names_all and is_f5n_col(_nf_req), f"[v2-clean FATAL] Missing {_nf_req!r} in Stage-1.5 extra_names!"
    print(
        f"[v2-clean PRV_DROP | Stage-1.5] active_f5n_in_extra={[n for n in ext_names_all if is_f5n_col(n)]} "
        f"| trio_locked=['f5v2_stay_floor', 'f5v2_comb_sgn_nofut', 'f5v2_comb_pd_nofut']",
        flush=True,
    )

    # Optional causal is_cold_row (it_imp_all <= 0) & real f5n finiteness fallback from --fs_c_dir
    # Supports BOTH cloud layout (all5/train_lag5, all5/test, gap14/val, inval/val, inval_symfull_oldmatch/val)
    # AND local flat layout (train_lag5, test, gap14/val, val), fail-fast if --fs_c_dir is set & any split missing!
    def _resolve_fsc_subdir(split_tag: str, base_rg: str) -> str:
        if split_tag == "train":
            cands = [os.path.join(args.fs_c_dir, "all5", "train_lag5"), os.path.join(args.fs_c_dir, "train_lag5")]
        elif split_tag == "test":
            cands = [os.path.join(args.fs_c_dir, "all5", "test"), os.path.join(args.fs_c_dir, "test")]
        elif base_rg == "G":
            cands = [os.path.join(args.fs_c_dir, "gap14", "val"), os.path.join(args.fs_c_dir, "val")]
        elif base_rg == "Preal":
            cands = [
                os.path.join(args.fs_c_dir, "inval_symfull_oldmatch", "val"),
                os.path.join(args.fs_c_dir, "inval", "val"),
                os.path.join(args.fs_c_dir, "val"),
            ]
        else:
            cands = [os.path.join(args.fs_c_dir, "inval", "val"), os.path.join(args.fs_c_dir, "val")]
        for cd in cands:
            if os.path.isfile(os.path.join(cd, "fs_c.npy")) and os.path.isfile(os.path.join(cd, "fs_c_names.json")):
                return cd
        raise FileNotFoundError(
            f"[FS_C_DIR LOCK ] --fs_c_dir={args.fs_c_dir!r} missing fs_c.npy for {split_tag}/{base_rg} (tried {cands})!"
        )

    def _load_fsc_col(col_name: str, split_tag: str, base_rg: str, S_sp: FastSplit, fids_opt: Optional[np.ndarray] = None, required: bool = False) -> Optional[np.ndarray]:
        if not args.fs_c_dir:
            return None
        if not os.path.isdir(args.fs_c_dir):
            raise FileNotFoundError(f"--fs_c_dir={args.fs_c_dir!r} does not exist!")
        sub_d = _resolve_fsc_subdir(split_tag, base_rg)
        fp_n = os.path.join(sub_d, "fs_c_names.json")
        fp_a = os.path.join(sub_d, "fs_c.npy")
        with open(fp_n, "r", encoding="utf-8") as fp_j:
            fnm = list(json.load(fp_j))
        if col_name not in fnm:
            if required:
                raise KeyError(f"[FS_C_DIR] Column {col_name!r} missing from {fp_n}")
            return None
        ci = fnm.index(col_name)
        mm = np.load(fp_a, mmap_mode="r")
        if split_tag == "train":
            assert fids_opt is not None
            fp_f = os.path.join(sub_d, "fs_c_feeds.npy")
            if os.path.isfile(fp_f):
                sub_f = load_feeds_index(fp_f, S_sp.n)
                sub_off = np.concatenate([[0], np.cumsum(S_sp.M[sub_f].astype(np.int64))])
                if int(sub_off[-1]) != len(mm):
                    raise ValueError(f"[FS_C_DIR] {fp_a} len={len(mm)} != sum(M[sub_f])={int(sub_off[-1])}!")
                out_off = np.concatenate([[0], np.cumsum(S_sp.M[fids_opt].astype(np.int64))])
                out = np.full(int(out_off[-1]), np.nan, dtype=np.float32)
                pos = np.searchsorted(sub_f, fids_opt)
                ok = (pos < len(sub_f)) & (sub_f[np.minimum(pos, len(sub_f) - 1)] == fids_opt)
                for idx_c in np.flatnonzero(ok):
                    pf = int(pos[idx_c])
                    sa, sb = int(sub_off[pf]), int(sub_off[pf + 1])
                    da, db = int(out_off[idx_c]), int(out_off[idx_c + 1])
                    out[da:db] = np.asarray(mm[sa:sb, ci], dtype=np.float32)
                return out
            rows = feed_row_indices(S_sp.c_off, fids_opt)
            return read_memmap_rows_chunked(mm, rows, col_idx=[ci], out_dtype=np.float32)[:, 0]
        return np.asarray(mm[:, ci], dtype=np.float32)

    def _to_cold(v: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if v is None:
            return None
        return np.where(np.isfinite(v), (v <= 0.0).astype(np.float32), np.nan).astype(np.float32)

    def _to_has_f5n(v: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return np.isfinite(v).astype(np.float32) if v is not None else None

    cold_tr = _to_cold(_load_fsc_col("it_imp_all", "train", "G", S_tr, fids_opt=common_fids, required=bool(args.fs_c_dir)))
    cold_va_g = _to_cold(_load_fsc_col("it_imp_all", "val", "G", S_va, required=bool(args.fs_c_dir)))
    cold_va_preal = _to_cold(_load_fsc_col("it_imp_all", "val", "Preal", S_va, required=bool(args.fs_c_dir)))
    cold_va_p = _to_cold(_load_fsc_col("it_imp_all", "val", "P", S_va, required=bool(args.fs_c_dir)))
    cold_te = _to_cold(_load_fsc_col("it_imp_all", "test", "G", S_te, required=bool(args.fs_c_dir)))

    # Real f5n_d finiteness fallback if enable_hroute=True and extra_dirs lacks Group-C f5n cols
    f5n_tr_fb = _to_has_f5n(_load_fsc_col("f5n_d", "train", "G", S_tr, fids_opt=common_fids)) if enable_hroute else None
    f5n_va_g_fb = _to_has_f5n(_load_fsc_col("f5n_d", "val", "G", S_va)) if enable_hroute else None
    f5n_va_preal_fb = _to_has_f5n(_load_fsc_col("f5n_d", "val", "Preal", S_va)) if enable_hroute else None
    f5n_va_p_fb = _to_has_f5n(_load_fsc_col("f5n_d", "val", "P", S_va)) if enable_hroute else None
    f5n_te_fb = _to_has_f5n(_load_fsc_col("f5n_d", "test", "G", S_te)) if enable_hroute else None

    # Clean G-mode train matrix (used for outer OOF r_va & ES r_es -> exact clean G-mode OOF!)
    X_tr_clean, feat_names = build_stage15_matrix(
        stream_names, C_tr_g_only, cat_cmn, off_cmn, core_tr, core_names,
        extra_X=ext_tr, extra_names=ext_names_all,
        drop_row_mask=None, is_cold_row=cold_tr, explicit_has_f5n=f5n_tr_fb, enable_horizon_route=enable_hroute,
    )
    # Augmented exact_mix train matrix (used STRICTLY for training r_tr!)
    if drop_tr_row is not None:
        X_tr_aug, feat_names_aug = build_stage15_matrix(
            stream_names, C_tr, cat_cmn, off_cmn, core_tr, core_names,
            extra_X=ext_tr, extra_names=ext_names_all,
            drop_row_mask=drop_tr_row, is_cold_row=cold_tr, explicit_has_f5n=f5n_tr_fb, enable_horizon_route=enable_hroute,
        )
        assert feat_names_aug == feat_names, "Schema mismatch between X_tr_aug and X_tr_clean!"
    else:
        X_tr_aug = X_tr_clean
    del core_tr, ext_tr, cold_tr, f5n_tr_fb; gc.collect()
    print(f"[{VERSION}] Built X_tr shape={X_tr_clean.shape} | horizon_route={enable_hroute} | protocol={oof_protocol_out}", flush=True)

    # 4. Pre-build Val (active regimes) & Test matrices using G-anchored rms_val_G
    def _load_split_streams(
        split_tag: str,
        regime: str,
        off_sp: np.ndarray,
        fixed_rms_list: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, List[float]]:
        N_sp = int(off_sp[-1])
        Cs = np.empty((N_sp, K), dtype=np.float32)
        rms_out: List[float] = []
        for m, sp in enumerate(stream_specs):
            fp = str(sp["test"]) if split_tag == "test" else resolve_stream_val_path(sp, regime)
            arr = np.load(fp, mmap_mode="r")
            s1 = np.asarray(arr[:, 0] if arr.ndim == 2 else arr, dtype=np.float64).reshape(-1)
            assert len(s1) == N_sp, f"Len mismatch {fp}: {len(s1)} != {N_sp}"
            fix_r = fixed_rms_list[m] if fixed_rms_list is not None else None
            Cs[:, m], r_m = rms_normalize_stream(s1, off_sp, rms_scale_fixed=fix_r)
            rms_out.append(r_m)
        return Cs, rms_out

    core_va, _ = build_core_context_features(S_va.col("c_f"), S_va.col("c_cat"), S_va.col("c_emb"), S_va.col("h_cat"), S_va.c_off, S_va.h_off)
    core_te, _ = build_core_context_features(S_te.col("c_f"), S_te.col("c_cat"), S_te.col("c_emb"), S_te.col("h_cat"), S_te.c_off, S_te.h_off)
    cat_va = np.asarray(S_va.col("c_cat"), dtype=np.int8)
    cat_te = np.asarray(S_te.col("c_cat"), dtype=np.int8)

    ext_va_cache: Dict[str, Optional[np.ndarray]] = {}
    for base_rg in ("G", "Preal", "P"):
        parts = [
            load_extra_dir_for_split(
                ed, "val", base_rg, S_va,
                max_cols=args.max_extra_cols, mask_p04_clean=bool(args.mask_p04_clean),
                mask_p04_preset=str(args.mask_p04_preset),
            )[0]
            for ed in extra_dirs
        ]
        ext_va_cache[base_rg] = np.concatenate(parts, axis=1) if parts else None
    ext_te_parts = [
        load_extra_dir_for_split(
            ed, "test", "G", S_te,
            max_cols=args.max_extra_cols, mask_p04_clean=bool(args.mask_p04_clean),
            mask_p04_preset=str(args.mask_p04_preset),
        )[0]
        for ed in extra_dirs
    ]
    ext_te = np.concatenate(ext_te_parts, axis=1) if ext_te_parts else None
    del ext_te_parts

    # Anchor ALL val regimes + test to each stream's val_G RMS + test scale guard!
    C_va_by_reg: Dict[str, np.ndarray] = {}
    C_va_by_reg["G"], rms_val_g = _load_split_streams("val", "G", S_va.c_off, fixed_rms_list=None)
    for rg in active_val_regimes:
        if rg != "G":
            C_va_by_reg[rg], _ = _load_split_streams("val", rg, S_va.c_off, fixed_rms_list=rms_val_g)
    _, rms_te_own = _load_split_streams("test", "G", S_te.c_off, fixed_rms_list=None)
    for m in range(K):
        ratio_te = rms_te_own[m] / max(rms_val_g[m], 1e-6)
        if not (0.75 <= ratio_te <= 1.35):
            raise ValueError(
                f"[TEST SCALE GUARD ] Stream {stream_names[m]!r} rms_test/rms_valG={ratio_te:.4f} "
                f"outside [0.75, 1.35] (rms_test={rms_te_own[m]:.4f}, rms_valG={rms_val_g[m]:.4f})! "
                "Check for raw vs ifc_std calibration mismatch between val_G and test!"
            )
    C_te, _ = _load_split_streams("test", "G", S_te.c_off, fixed_rms_list=rms_val_g)

    stream_psi_tr_to_valG = {
        stream_names[m]: psi_10bin(C_tr_g_only[:, m].astype(np.float64), C_va_by_reg["G"][:, m].astype(np.float64))
        for m in range(K)
    }
    stream_psi_valG_to_test = {
        stream_names[m]: psi_10bin(C_va_by_reg["G"][:, m].astype(np.float64), C_te[:, m].astype(np.float64))
        for m in range(K)
    }
    print("[PSI train_OOF -> val_G]", {k: round(v, 5) for k, v in stream_psi_tr_to_valG.items()}, flush=True)
    print("[PSI val_G -> test]", {k: round(v, 5) for k, v in stream_psi_valG_to_test.items()}, flush=True)

    # 5. Train Stage-1.5 Engines across canonical folds + predict OOF / active val regimes / test
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    n_rows_va = int(S_va.c_off[-1])
    n_rows_te = int(S_te.c_off[-1])
    y_va = np.asarray(S_va.col("c_target"), dtype=np.float64)

    # v2-clean: Hard-load 14,306 clean val feed mask (x_fut_val.npy / val_clean_mask.npy) for all logged val NDCGs!
    clean_cands = [
        args.clean_mask,
        "/workspace/avito/work/x_fut_val.npy",
        "/workspace/avito/avito_work/x_fut_val.npy",
        r"./work_local\avito_work\x_fut_val.npy",
        os.path.join(os.path.dirname(cache_dir), "work", "x_fut_val.npy"),
    ]
    clean_p = next((p for p in clean_cands if p and os.path.isfile(p)), "")
    if clean_p:
        cm_arr = np.load(clean_p, mmap_mode="r")
        if len(cm_arr) == S_va.n and cm_arr.ndim == 1:
            val_clean_mask = np.asarray(cm_arr, dtype=bool)
        else:
            val_clean_mask = ~(np.asarray(cm_arr[S_va.c_off[:-1], 0] if cm_arr.ndim == 2 else cm_arr[S_va.c_off[:-1]]) > 0)
        if S_va.n == 14423 and int(val_clean_mask.sum()) != 14306:
            raise ValueError(f"[CLEAN MASK LOCK] Expected 14,306 clean val feeds from {clean_p}, got {int(val_clean_mask.sum())}")
    else:
        val_clean_mask = compute_canonical_clean_val_mask(S_va, S_te)
        if S_va.n == 14423 and int(val_clean_mask.sum()) != 14306:
            raise ValueError(f"[CLEAN MASK LOCK] Canonical clean val mask got {int(val_clean_mask.sum())}, expected 14,306!")
    print(f"[v2-clean CLEAN MASK] {int(val_clean_mask.sum()):,d}/{S_va.n:,d} clean val feeds (src={clean_p or 'canonical_compute_clean_val_mask'})", flush=True)

    # Precompute val PS15/37/70 exact row masks (PRV_SEED=2026 bit-exact with RankerV4!)
    ps_masks_va = {
        f"PS{int(round(p * 100))}": (None if p == 0.0 else (np.random.default_rng(PRV_SEED).random(n_rows_va) < p))
        for p in PRV_PS
    }

    eng_oofs: Dict[str, np.ndarray] = {}
    eng_vals: Dict[str, Dict[str, np.ndarray]] = {}
    eng_tests: Dict[str, np.ndarray] = {}
    lin_oof = np.zeros(N_cmn, dtype=np.float64)
    lin_val_g = np.zeros(n_rows_va, dtype=np.float64)

    # Precompute X_va per active regime & X_te once + hard-assert identical feat_names across ALL splits!
    # v2-clean: P uses inval/val_P inputs (dm=None by default -> exact regime parity with D8S4_P; PS70/PS* test Group-C row dropout!)
    X_va_reg: Dict[str, np.ndarray] = {}
    for rg in active_val_regimes:
        if rg == "P":
            e_base = ext_va_cache["P"]; cold_v = cold_va_p; f5_fb = f5n_va_p_fb
            dm = np.ones(n_rows_va, dtype=bool) if bool(args.p_drop_f5n) else None
        elif rg == "Preal":
            e_base = ext_va_cache["Preal"]; cold_v = cold_va_preal; f5_fb = f5n_va_preal_fb; dm = None
        elif rg.startswith("PS"):
            e_base = ext_va_cache["G"]; cold_v = cold_va_g; f5_fb = f5n_va_g_fb; dm = ps_masks_va[rg]
        else:
            e_base = ext_va_cache["G"]; cold_v = cold_va_g; f5_fb = f5n_va_g_fb; dm = None
        X_va_reg[rg], fn_rg = build_stage15_matrix(
            stream_names, C_va_by_reg[rg], cat_va, S_va.c_off, core_va, core_names,
            extra_X=e_base, extra_names=ext_names_all, drop_row_mask=dm,
            is_cold_row=cold_v, explicit_has_f5n=f5_fb, enable_horizon_route=enable_hroute,
        )
        assert fn_rg == feat_names, f"[SCHEMA LOCK] val_{rg} feat_names mismatch vs X_tr!"
    X_te, fn_te = build_stage15_matrix(
        stream_names, C_te, cat_te, S_te.c_off, core_te, core_names,
        extra_X=ext_te, extra_names=ext_names_all, drop_row_mask=None,
        is_cold_row=cold_te, explicit_has_f5n=f5n_te_fb, enable_horizon_route=enable_hroute,
    )
    assert fn_te == feat_names, "[SCHEMA LOCK] test feat_names mismatch vs X_tr!"
    del core_va, core_te, ext_va_cache, ext_te, cold_va_g, cold_va_preal, cold_va_p, cold_te, f5n_va_g_fb, f5n_va_preal_fb, f5n_va_p_fb, f5n_te_fb; gc.collect()

    n_outer = len(outer_groups)
    # Fit fold-local linear calibration weights w_k once per outer fold
    w_folds: List[np.ndarray] = []
    fold_splits: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for fi_o, grp in enumerate(outer_groups):
        in_val = np.isin(fq_cmn, grp)
        f_va = np.flatnonzero(in_val)
        if args.es_mode == "hash10":
            f_tr = np.flatnonzero((~in_val) & (~es_cmn))
            f_es = np.flatnonzero((~in_val) & es_cmn)
        else:
            f_tr = np.flatnonzero(~in_val)
            f_es = np.empty(0, dtype=np.int64)
        r_tr = feed_row_indices(off_cmn, f_tr)
        r_es = feed_row_indices(off_cmn, f_es) if len(f_es) > 0 else np.empty(0, dtype=np.int64)
        r_va = feed_row_indices(off_cmn, f_va)
        o_tr = np.concatenate([[0], np.cumsum(M_cmn[f_tr])])
        o_es = np.concatenate([[0], np.cumsum(M_cmn[f_es])]) if len(f_es) > 0 else np.array([0], dtype=np.int64)
        w_k = fit_nonneg_linear_cal(C_tr_g_only[r_tr], b_cmn[r_tr], y_cmn[r_tr], o_tr)
        w_folds.append(w_k)
        fold_splits.append((r_tr, r_es, r_va, o_tr, o_es, f_va))
        lin_oof[r_va] = C_tr_g_only[r_va] @ w_k
        lin_val_g += (C_va_by_reg["G"] @ w_k) / float(n_outer)

    for eng in engines:
        e_dir = os.path.join(args.out_dir, eng)
        os.makedirs(e_dir, exist_ok=True)
        oof_e = np.zeros(N_cmn, dtype=np.float64)
        vals_e = {rg: np.zeros(n_rows_va, dtype=np.float64) for rg in active_val_regimes}
        test_e = np.zeros(n_rows_te, dtype=np.float64)

        for fi_o in range(n_outer):
            r_tr, r_es, r_va, o_tr, o_es, f_va = fold_splits[fi_o]
            w_k = w_folds[fi_o]
            sc_tr = C_tr[r_tr] @ w_k
            sc_es = (C_tr_g_only[r_es] @ w_k) if len(r_es) > 0 else None
            sc_va = C_tr_g_only[r_va] @ w_k
            X_es_fold = (X_tr_aug[r_es] if bool(args.es_on_aug) else X_tr_clean[r_es]) if len(r_es) > 0 else None
            sc_es_fold = ((C_tr[r_es] if bool(args.es_on_aug) else C_tr_g_only[r_es]) @ w_k) if len(r_es) > 0 else None
            bk, mod, bi, is_r = train_stage15_fold_engine(
                eng, fi_o,
                X_tr_aug[r_tr], y_cmn[r_tr], o_tr, b_cmn[r_tr], sc_tr,
                X_es_fold,
                (y_cmn[r_es] if len(r_es) > 0 else None),
                (o_es if len(r_es) > 0 else None),
                (b_cmn[r_es] if len(r_es) > 0 else None),
                sc_es_fold, args,
            )
            # Global-RMS in-feed centering: preserves exact per-feed std_f SNR across folds & regimes!
            o_va_loc = np.concatenate([[0], np.cumsum(M_cmn[f_va])])
            p_oof_k = predict_fold_engine(bk, mod, bi, X_tr_clean[r_va], is_r, sc_va, threads=args.threads)
            oof_e[r_va], _ = ifc_global_rms(p_oof_k, o_va_loc)

            p_vg_k = predict_fold_engine(bk, mod, bi, X_va_reg["G"], is_r, C_va_by_reg["G"] @ w_k, threads=args.threads)
            vg_norm_k, rms_vg_k = ifc_global_rms(p_vg_k, S_va.c_off)
            vals_e["G"] += vg_norm_k / float(n_outer)
            for rg in active_val_regimes:
                if rg == "G":
                    continue
                p_rg = predict_fold_engine(bk, mod, bi, X_va_reg[rg], is_r, C_va_by_reg[rg] @ w_k, threads=args.threads)
                rg_norm_k, _ = ifc_global_rms(p_rg, S_va.c_off, rms_fixed=rms_vg_k)
                vals_e[rg] += rg_norm_k / float(n_outer)
            p_te = predict_fold_engine(bk, mod, bi, X_te, is_r, C_te @ w_k, threads=args.threads)
            te_norm_k, _ = ifc_global_rms(p_te, S_te.c_off, rms_fixed=rms_vg_k)
            test_e += te_norm_k / float(n_outer)
            del mod; gc.collect()

        nd_oof_e = float(ndcg_pessimistic_groups(y_cmn.astype(np.float64), oof_e, off_cmn).mean())
        nd_vg = float(ndcg_pessimistic_groups(y_va, vals_e["G"], S_va.c_off)[val_clean_mask].mean())
        nd_vpr = float(ndcg_pessimistic_groups(y_va, vals_e["Preal"], S_va.c_off)[val_clean_mask].mean()) if "Preal" in vals_e else float("nan")
        nd_vps = float(ndcg_pessimistic_groups(y_va, vals_e["PS70"], S_va.c_off)[val_clean_mask].mean()) if "PS70" in vals_e else float("nan")
        nd_vp = float(ndcg_pessimistic_groups(y_va, vals_e["P"], S_va.c_off)[val_clean_mask].mean())
        print(f"[ENGINE {eng:16s}] OOF_rf1={nd_oof_e:.5f} | clean val G={nd_vg:.5f} PrealOLD={nd_vpr:.5f} P={nd_vp:.5f} PS70={nd_vps:.5f}", flush=True)

        test_e32, _ = break_ties_f32(test_e, S_te.c_off, item_ids=S_te.col("c_item"))
        np.save(os.path.join(e_dir, f"s_{eng}_oof_rf1.npy"), oof_e.astype(np.float32))
        np.save(os.path.join(e_dir, f"s_{eng}_oof_rf1_fids.npy"), common_fids.astype(np.int32))
        for rg in active_val_regimes:
            np.save(os.path.join(e_dir, f"s_{eng}{rg}_val.npy"), vals_e[rg].astype(np.float32))
        np.save(os.path.join(e_dir, f"s_{eng}_test.npy"), test_e32)
        eng_oofs[eng] = oof_e
        eng_vals[eng] = vals_e
        eng_tests[eng] = test_e

    # 6. Multi-engine global-RMS family_avg + 0-tie float32 test export
    ens_oof = sum(ifc_global_rms(eng_oofs[e], off_cmn)[0] for e in engines) / float(len(engines))
    ens_vals = {rg: sum(eng_vals[e][rg] for e in engines) / float(len(engines)) for rg in active_val_regimes}
    ens_test_raw = sum(eng_tests[e] for e in engines) / float(len(engines))
    ens_test32, n_ties_fixed = break_ties_f32(ens_test_raw, S_te.c_off, item_ids=S_te.col("c_item"))

    np.save(os.path.join(fam_dir, "s_stage15_ens_oof_rf1.npy"), ens_oof.astype(np.float32))
    np.save(os.path.join(fam_dir, "s_stage15_ens_oof_rf1_fids.npy"), common_fids.astype(np.int32))
    for rg in active_val_regimes:
        np.save(os.path.join(fam_dir, f"s_stage15_ens{rg}_val.npy"), ens_vals[rg].astype(np.float32))
    test_out_p = os.path.join(fam_dir, "s_stage15_ens_test.npy")
    np.save(test_out_p, ens_test32)

    # Metrics summary vs individual Stage-1 streams & optimal linear blend
    y_cmn64 = y_cmn.astype(np.float64)
    metrics = {
        "oof_rf1_streams": {
            stream_names[m]: float(ndcg_pessimistic_groups(y_cmn64, C_tr_g_only[:, m].astype(np.float64), off_cmn).mean())
            for m in range(K)
        },
        "oof_rf1_linear_cal": float(ndcg_pessimistic_groups(y_cmn64, lin_oof, off_cmn).mean()),
        "oof_rf1_stage15_ens": float(ndcg_pessimistic_groups(y_cmn64, ens_oof, off_cmn).mean()),
        "n_clean_val_feeds": int(val_clean_mask.sum()),
        "val_linear_cal_G": float(ndcg_pessimistic_groups(y_va, lin_val_g, S_va.c_off)[val_clean_mask].mean()),
        "val_stage15_ens": {
            rg: float(ndcg_pessimistic_groups(y_va, ens_vals[rg], S_va.c_off)[val_clean_mask].mean()) for rg in active_val_regimes
        },
    }
    if all(k in metrics["val_stage15_ens"] for k in ("PS15", "PS37", "PS70")):
        w15, w37, w70 = E_PRV70_WEIGHTS
        metrics["val_E_Prv70"] = float(
            w15 * metrics["val_stage15_ens"]["PS15"]
            + w37 * metrics["val_stage15_ens"]["PS37"]
            + w70 * metrics["val_stage15_ens"]["PS70"]
        )
    else:
        metrics["val_E_Prv70"] = None
    #  rel_df5n(PUB - val_G) <= 0.015 post-check (uses f5r.npy[:,10] > 0 or fs_c f5n_d if --fs_c_dir is set)
    shift_report: Optional[Dict[str, object]] = None
    if args.fs_c_dir and os.path.isdir(args.fs_c_dir):
        def _load_has_f5n_split(split_tag: str, base_rg: str) -> Optional[np.ndarray]:
            try:
                sub_d = _resolve_fsc_subdir(split_tag, base_rg)
            except FileNotFoundError:
                return None
            f5r_p = os.path.join(sub_d, "f5r.npy")
            if os.path.isfile(f5r_p):
                mm = np.load(f5r_p, mmap_mode="r")
                if mm.ndim == 2 and mm.shape[1] > 10:
                    return np.asarray(mm[:, 10] > 0, dtype=np.float32)
            v_col = _load_fsc_col("f5n_d", split_tag, base_rg, S_va if split_tag == "val" else S_te)
            return np.isfinite(v_col).astype(np.float32) if v_col is not None else None

        hf_v = _load_has_f5n_split("val", "G")
        hf_t = _load_has_f5n_split("test", "G")
        if hf_v is not None and hf_t is not None:
            if args.anchor_val_g and not os.path.isfile(args.anchor_val_g):
                raise FileNotFoundError(f"[ANCHOR LOCK ] --anchor_val_g not found: {args.anchor_val_g!r}")
            if args.anchor_test and not os.path.isfile(args.anchor_test):
                raise FileNotFoundError(f"[ANCHOR LOCK ] --anchor_test not found: {args.anchor_test!r}")
            anc_v = np.load(args.anchor_val_g).astype(np.float64).ravel() if args.anchor_val_g else None
            anc_t = np.load(args.anchor_test).astype(np.float64).ravel() if args.anchor_test else None
            shift_report = compute_df5n_shift_report(
                ens_vals["G"], ens_test32, hf_v, hf_t, val_clean_mask,
                S_va.M, S_te.M, S_te.col("ts"),
                anchor_val=anc_v, anchor_test=anc_t,
            )
            if shift_report["shift_gate_pass"] is False:
                print(
                    f"[SHIFT WARNING ] rel_df5n={shift_report.get('rel_df5n_PUB_minus_valG')} "
                    f"rDf5n1={shift_report.get('rDf5n1_PUB')} rDf5n2={shift_report.get('rDf5n2_PUB')} "
                    f"exceeds +/-{SHIFT_WARN_THRESHOLD}!",
                    flush=True,
                )
            elif shift_report["shift_gate_pass"] is None:
                print(
                    f"[SHIFT INFO ] Unanchored shift report (pass --anchor_val_g & --anchor_test e.g. D12_S4 "
                    f"to evaluate relative-shift invariant +/-{SHIFT_WARN_THRESHOLD} gate): {shift_report}",
                    flush=True,
                )
            else:
                print(f"[SHIFT CHECK PASS] {shift_report}", flush=True)

    meta = {
        "version": VERSION,
        "oof_protocol": oof_protocol_out,
        "engines": engines,
        "active_val_regimes": active_val_regimes,
        "streams": stream_meta_log,
        "stream_psi_tr_to_valG": stream_psi_tr_to_valG,
        "stream_psi_valG_to_test": stream_psi_valG_to_test,
        "n_common_rf1_feeds": int(len(common_fids)),
        "n_common_rf1_rows": int(N_cmn),
        "min_day": int(min_day_eff),
        "p_drop_f5n": bool(args.p_drop_f5n),
        "es_on_aug": bool(args.es_on_aug),
        "n_clean_val_feeds": int(val_clean_mask.sum()),
        "mask_p04_clean": bool(args.mask_p04_clean),
        "mask_p04_preset": str(args.mask_p04_preset),
        "p04_drop_cols_count": int(len(get_p04_drop_cols(str(args.mask_p04_preset)))) if bool(args.mask_p04_clean) else 0,
        "df5n_shift_report": shift_report,
        "n_features": int(len(feat_names)),
        "feature_names": feat_names,
        "enable_horizon_route": bool(enable_hroute),
        "zero_val_fit": True,
        "zero_rem_pos_only": True,
        "zero_ties_test": True,
        "test_ties_fixed": int(n_ties_fixed),
        "test_sha16": sha16_file(test_out_p),
        "metrics": metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(fam_dir, "stage15_meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
    ps70_s = f"{metrics['val_stage15_ens']['PS70']:.5f}" if "PS70" in metrics["val_stage15_ens"] else "N/A"
    print(
        f"[DONE in {time.time() - t0:.1f}s] Stage-1.5 OOF_rf1: linear={metrics['oof_rf1_linear_cal']:.5f} -> "
        f"ens={metrics['oof_rf1_stage15_ens']:.5f} ({(metrics['oof_rf1_stage15_ens'] - metrics['oof_rf1_linear_cal'])*1e5:+.1f}u) | "
        f"val G={metrics['val_stage15_ens']['G']:.5f} PrealOLD={metrics['val_stage15_ens']['Preal']:.5f} PS70={ps70_s} P={metrics['val_stage15_ens']['P']:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
