"""Pre-training feature diagnostics: click-sign flips, own-user leakage, PSI, and logit residual screen."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.metrics import psi_ks_1d


def _as_2d_features(vals: np.ndarray, n_feats: int, label: str) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim == 1:
        if n_feats != 1:
            raise ValueError(f"{label} is 1D but feat_names has length {n_feats}")
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] != n_feats:
        raise ValueError(f"{label} shape {arr.shape} does not match n_feats={n_feats}")
    return arr


def _feed_indices(c_off: np.ndarray, n_rows: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    off = np.asarray(c_off, dtype=np.int64)
    if off.ndim != 1 or len(off) < 1 or int(off[0]) != 0 or int(off[-1]) != n_rows:
        raise ValueError(f"Invalid c_off endpoints for n_rows={n_rows}: shape={off.shape}")
    m = np.diff(off)
    f_of_row = np.repeat(np.arange(len(m), dtype=np.int64), m)
    return off, m, f_of_row


def _within_feed_click_contrast_stats(
    vals: np.ndarray,
    y: np.ndarray,
    c_off: np.ndarray,
    feed_mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute per-feature within-feed standardized click contrast mean, SE, z-score, and nonzero frac."""
    n_rows, n_feats = vals.shape
    off, m, f_of_row = _feed_indices(c_off, n_rows)
    n_feeds = len(m)
    yf = np.asarray(y, dtype=np.float64)

    if feed_mask is None:
        sel = np.ones(n_feeds, dtype=bool)
    else:
        sel = np.asarray(feed_mask, dtype=bool)
        if sel.shape != (n_feeds,):
            raise ValueError(f"feed_mask shape {sel.shape} != ({n_feeds},)")

    pos_per_feed = np.bincount(f_of_row, weights=yf, minlength=n_feeds)
    active_feeds = sel & (m >= 2) & (pos_per_feed > 0) & (pos_per_feed < m)
    sel_rows = sel[f_of_row] if n_rows > 0 else np.empty(0, dtype=bool)

    mean_d = np.zeros(n_feats, dtype=np.float64)
    se_d = np.full(n_feats, np.nan, dtype=np.float64)
    z_stat = np.zeros(n_feats, dtype=np.float64)
    nonzero_frac = np.zeros(n_feats, dtype=np.float64)
    n_active_col = np.zeros(n_feats, dtype=np.int64)

    active_ids = np.flatnonzero(active_feeds)
    for j in range(n_feats):
        col = vals[:, j]
        if sel_rows.any():
            sub = col[sel_rows]
            nonzero_frac[j] = float(np.mean(np.isfinite(sub) & (np.abs(sub) > 1e-12)))

        diffs: List[float] = []
        for f_id in active_ids:
            a, b = int(off[f_id]), int(off[f_id + 1])
            x_f = col[a:b]
            y_f = yf[a:b]
            fin = np.isfinite(x_f)
            if not fin.any():
                continue
            mu = float(x_f[fin].mean())
            x_clean = np.where(fin, x_f, mu)
            sd = float(x_clean.std())
            if sd <= 1e-12:
                continue
            z_f = (x_clean - mu) / sd
            pos_m = y_f > 0.5
            neg_m = ~pos_m
            if pos_m.any() and neg_m.any():
                diffs.append(float(z_f[pos_m].mean() - z_f[neg_m].mean()))

        n_act = len(diffs)
        n_active_col[j] = n_act
        if n_act >= 2:
            arr = np.asarray(diffs, dtype=np.float64)
            md = float(arr.mean())
            sd_d = float(arr.std(ddof=1) / math.sqrt(n_act))
            mean_d[j] = md
            se_d[j] = sd_d
            if sd_d > 1e-12:
                z_stat[j] = md / sd_d
            elif md != 0.0:
                z_stat[j] = math.copysign(1e6, md)
        elif n_act == 1:
            mean_d[j] = diffs[0]

    return {
        "mean_gap": mean_d,
        "se_gap": se_d,
        "z": z_stat,
        "nonzero_frac": nonzero_frac,
        "n_active": n_active_col,
    }


def audit_click_sign(
    feat_names: Sequence[str],
    train_vals: np.ndarray,
    train_y: np.ndarray,
    train_c_off: np.ndarray,
    train_rf: np.ndarray,
    val_vals_by_regime: Mapping[str, np.ndarray],
    val_y: np.ndarray,
    val_c_off: np.ndarray,
    clean_mask: Optional[np.ndarray] = None,
    z_thresh: float = 2.5,
    min_nonzero: float = 1e-4,
) -> Dict[str, Any]:
    """Audit train (``rf==1``) vs val-regime click-sign flips and dead-on-train features.

    Catches:
      - Sign flips across exposure regimes (e.g., old ``symcand`` ordered-feed bias flip).
      - Features dead on train ``rf==1`` but alive on val regimes (e.g., ``tm_vt_*``).
    """
    names = [str(n) for n in feat_names]
    n_feats = len(names)
    tr_arr = _as_2d_features(train_vals, n_feats, "train_vals")
    tr_rf = np.asarray(train_rf, dtype=bool)
    tr_stats = _within_feed_click_contrast_stats(tr_arr, train_y, train_c_off, feed_mask=tr_rf)

    val_stats_map: Dict[str, Dict[str, np.ndarray]] = {}
    for reg, v_vals in val_vals_by_regime.items():
        v_arr = _as_2d_features(v_vals, n_feats, f"val_vals[{reg}]")
        val_stats_map[str(reg)] = _within_feed_click_contrast_stats(
            v_arr, val_y, val_c_off, feed_mask=clean_mask
        )

    sign_flips: List[Dict[str, Any]] = []
    dead_on_train: List[Dict[str, Any]] = []
    per_feature: Dict[str, Dict[str, Any]] = {}

    alive_thresh = max(10.0 * float(min_nonzero), 1e-2)
    for j, name in enumerate(names):
        z_tr = float(tr_stats["z"][j])
        nz_tr = float(tr_stats["nonzero_frac"][j])
        gap_tr = float(tr_stats["mean_gap"][j])
        reg_entry: Dict[str, Dict[str, float]] = {}

        for reg, vst in val_stats_map.items():
            z_v = float(vst["z"][j])
            nz_v = float(vst["nonzero_frac"][j])
            gap_v = float(vst["mean_gap"][j])
            reg_entry[reg] = {
                "z": z_v,
                "mean_gap": gap_v,
                "nonzero_frac": nz_v,
                "n_active": float(vst["n_active"][j]),
            }

            if abs(z_tr) >= z_thresh and abs(z_v) >= z_thresh and (z_tr * z_v < 0.0):
                sign_flips.append(
                    {
                        "feature": name,
                        "regime": reg,
                        "train_rf1_z": z_tr,
                        "val_z": z_v,
                        "train_rf1_gap": gap_tr,
                        "val_gap": gap_v,
                    }
                )

            if nz_tr < min_nonzero and (nz_v >= alive_thresh or abs(z_v) >= z_thresh):
                dead_on_train.append(
                    {
                        "feature": name,
                        "regime": reg,
                        "train_rf1_nonzero": nz_tr,
                        "val_nonzero": nz_v,
                        "val_z": z_v,
                    }
                )

        per_feature[name] = {
            "train_rf1_z": z_tr,
            "train_rf1_gap": gap_tr,
            "train_rf1_nonzero": nz_tr,
            "val_regimes": reg_entry,
        }

    return {
        "passed": (len(sign_flips) == 0) and (len(dead_on_train) == 0),
        "sign_flips": sign_flips,
        "dead_on_train": dead_on_train,
        "per_feature": per_feature,
    }


def _has_later_feed_mask(user_ids: np.ndarray) -> np.ndarray:
    """Return bool mask [F]: True iff feed ``i`` has a non-zero user_id appearing at some ``j > i``."""
    u = np.asarray(user_ids, dtype=np.int64)
    n_feeds = len(u)
    has_later = np.zeros(n_feeds, dtype=bool)
    last_seen: Dict[int, int] = {}
    for i in range(n_feeds - 1, -1, -1):
        uid = int(u[i])
        if uid == 0:
            continue
        if uid in last_seen:
            has_later[i] = True
        else:
            last_seen[uid] = i
    return has_later


def audit_own_user_leakage(
    feat_names: Sequence[str],
    train_vals: np.ndarray,
    train_y: np.ndarray,
    train_c_off: np.ndarray,
    train_user_id: np.ndarray,
    val_vals: np.ndarray,
    val_y: np.ndarray,
    val_c_off: np.ndarray,
    val_user_id: np.ndarray,
    gap_ratio_thresh: float = 2.0,
    min_gap: float = 0.05,
) -> Dict[str, Any]:
    """Detect own-user future leakage (e.g., RankerV4 ``hxf*``) via later-feed click-gap inflation.

    Compares clicked-vs-unclicked standardized gaps on train feeds whose user HAS
    a strictly later feed vs train feeds whose user has NO later feed and val feeds.
    """
    del val_user_id  # Accepted for symmetric API; val feeds serve as future-free reference.
    names = [str(n) for n in feat_names]
    n_feats = len(names)
    tr_arr = _as_2d_features(train_vals, n_feats, "train_vals")
    va_arr = _as_2d_features(val_vals, n_feats, "val_vals")

    has_later = _has_later_feed_mask(train_user_id)
    no_later = ~has_later

    st_later = _within_feed_click_contrast_stats(tr_arr, train_y, train_c_off, feed_mask=has_later)
    st_nolater = _within_feed_click_contrast_stats(tr_arr, train_y, train_c_off, feed_mask=no_later)
    st_val = _within_feed_click_contrast_stats(va_arr, val_y, val_c_off, feed_mask=None)

    flagged: List[Dict[str, Any]] = []
    per_feature: Dict[str, Dict[str, float]] = {}

    for j, name in enumerate(names):
        g_later = float(st_later["mean_gap"][j])
        g_nolater = float(st_nolater["mean_gap"][j])
        g_val = float(st_val["mean_gap"][j])
        z_later = float(st_later["z"][j])

        abs_later = abs(g_later)
        abs_nolater = abs(g_nolater)
        abs_val = abs(g_val)

        ratio_nolater = abs_later / max(abs_nolater, 1e-3)
        ratio_val = abs_later / max(abs_val, 1e-3)

        is_leaky = (
            abs_later >= float(min_gap)
            and abs(z_later) >= 2.0
            and (
                (abs_later > abs_nolater and ratio_nolater >= float(gap_ratio_thresh))
                or (abs_later > abs_val and ratio_val >= float(gap_ratio_thresh))
            )
        )
        entry = {
            "gap_has_later": g_later,
            "z_has_later": z_later,
            "gap_no_later": g_nolater,
            "gap_val": g_val,
            "ratio_vs_no_later": ratio_nolater,
            "ratio_vs_val": ratio_val,
        }
        per_feature[name] = entry
        if is_leaky:
            flagged.append({"feature": name, **entry})

    return {
        "passed": len(flagged) == 0,
        "n_train_has_later": int(has_later.sum()),
        "n_train_no_later": int(no_later.sum()),
        "flagged": flagged,
        "per_feature": per_feature,
    }


def audit_distribution_and_psi(
    feat_names: Sequence[str],
    train_rf1_vals: np.ndarray,
    val_g_vals: np.ndarray,
    test_pub_vals: Optional[np.ndarray] = None,
    test_prv_vals: Optional[np.ndarray] = None,
    psi_thresh: float = 0.25,
) -> Dict[str, Any]:
    """Audit NaN/Inf shares, zero-variance columns, and PSI/KS distribution shifts."""
    names = [str(n) for n in feat_names]
    n_feats = len(names)
    tr = _as_2d_features(train_rf1_vals, n_feats, "train_rf1_vals")
    vg = _as_2d_features(val_g_vals, n_feats, "val_g_vals")
    tpub = _as_2d_features(test_pub_vals, n_feats, "test_pub_vals") if test_pub_vals is not None else None
    tprv = _as_2d_features(test_prv_vals, n_feats, "test_prv_vals") if test_prv_vals is not None else None

    inf_features: List[str] = []
    zero_var_features: List[str] = []
    high_psi_features: List[Dict[str, Any]] = []
    per_feature: Dict[str, Dict[str, Any]] = {}

    def _col_health(col: np.ndarray) -> Dict[str, float]:
        if col.size == 0:
            return {"nan_frac": 0.0, "inf_frac": 0.0, "std": 0.0}
        nan_f = float(np.isnan(col).mean())
        inf_f = float(np.isinf(col).mean())
        fin = col[np.isfinite(col)]
        sd = float(fin.std()) if fin.size > 0 else 0.0
        return {"nan_frac": nan_f, "inf_frac": inf_f, "std": sd}

    for j, name in enumerate(names):
        h_tr = _col_health(tr[:, j])
        h_vg = _col_health(vg[:, j])
        if h_tr["inf_frac"] > 0.0 or h_vg["inf_frac"] > 0.0:
            inf_features.append(name)
        if h_tr["std"] <= 1e-12:
            zero_var_features.append(name)

        shifts: Dict[str, Dict[str, float]] = {}
        pairs: List[Tuple[str, np.ndarray, np.ndarray]] = [("train_rf1->val_G", tr[:, j], vg[:, j])]
        if tpub is not None:
            pairs.append(("val_G->test_pub", vg[:, j], tpub[:, j]))
        if tprv is not None:
            pairs.append(("val_G->test_prv", vg[:, j], tprv[:, j]))
            pairs.append(("train_rf1->test_prv", tr[:, j], tprv[:, j]))

        for pair_name, ref_col, cand_col in pairs:
            st = psi_ks_1d(ref_col, cand_col)
            shifts[pair_name] = st
            if math.isfinite(st["psi"]) and st["psi"] > float(psi_thresh):
                high_psi_features.append(
                    {
                        "feature": name,
                        "pair": pair_name,
                        "psi": st["psi"],
                        "ks": st["ks"],
                    }
                )

        per_feature[name] = {
            "train_rf1": h_tr,
            "val_G": h_vg,
            "shifts": shifts,
        }

    return {
        "passed": (len(inf_features) == 0) and (len(high_psi_features) == 0),
        "inf_features": inf_features,
        "zero_var_features": zero_var_features,
        "high_psi_features": high_psi_features,
        "per_feature": per_feature,
    }


def _standardize_within_feed(vec: np.ndarray, c_off: np.ndarray) -> np.ndarray:
    x = np.asarray(vec, dtype=np.float64)
    out = np.zeros_like(x, dtype=np.float64)
    n_feeds = len(c_off) - 1
    for i in range(n_feeds):
        a, b = int(c_off[i]), int(c_off[i + 1])
        seg = x[a:b]
        fin = np.isfinite(seg)
        if not fin.any():
            continue
        mu = float(seg[fin].mean())
        clean = np.where(fin, seg, mu)
        sd = float(clean.std())
        if sd > 1e-12:
            out[a:b] = (clean - mu) / sd
    return out


def screen_conditional_logit_residual(
    base_scores: np.ndarray,
    feat_vec: np.ndarray,
    y: np.ndarray,
    c_off: np.ndarray,
    mask: Optional[np.ndarray] = None,
    n_perm: int = 100,
    seed: int = 0,
) -> Dict[str, Any]:
    """Fast in-feed conditional logit residual test with feed-clustered sandwich SE & permutation p-value.

    Fits baseline calibration ``eta_0 = beta * base_z`` per feed, then evaluates the
    residual effect ``gamma`` of adding ``gamma * feat_z`` using exact feed-clustered
    Rao/Huber-White sandwich SE and a within-feed permutation null.
    """
    base_arr = np.asarray(base_scores, dtype=np.float64).ravel()
    feat_arr = np.asarray(feat_vec, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    n_rows = len(yf)
    if base_arr.shape != (n_rows,) or feat_arr.shape != (n_rows,):
        raise ValueError(
            f"Shape mismatch: base={base_arr.shape}, feat={feat_arr.shape}, y={yf.shape}"
        )

    off, m, f_of_row = _feed_indices(c_off, n_rows)
    n_feeds = len(m)
    if mask is not None:
        sel = np.asarray(mask, dtype=bool)
        if sel.shape != (n_feeds,):
            raise ValueError(f"mask shape {sel.shape} != ({n_feeds},)")
    else:
        sel = np.ones(n_feeds, dtype=bool)

    pos_per_feed = np.bincount(f_of_row, weights=yf, minlength=n_feeds)
    active = sel & (m >= 2) & (pos_per_feed > 0) & (pos_per_feed < m)
    active_ids = np.flatnonzero(active)
    if active_ids.size == 0:
        return {
            "n_feeds": 0,
            "beta_base": 0.0,
            "gamma_hat": 0.0,
            "se_sandwich": float("nan"),
            "z_sandwich": 0.0,
            "z_rao": 0.0,
            "perm_p_value": 1.0,
            "n_perm": int(n_perm),
        }

    # Build compact slices of active feeds for fast vectorized Newton & permutation loops.
    base_z_all = _standardize_within_feed(base_arr, off)
    feat_z_all = _standardize_within_feed(feat_arr, off)

    row_sel = active[f_of_row]
    bz = base_z_all[row_sel]
    fz = feat_z_all[row_sel]
    ys = yf[row_sel]
    ms = m[active_ids]
    ks = pos_per_feed[active_ids].astype(np.float64)
    n_act = len(active_ids)

    starts = np.empty(n_act, dtype=np.int64)
    starts[0] = 0
    if n_act > 1:
        np.cumsum(ms[:-1], out=starts[1:])
    f_idx_sub = np.repeat(np.arange(n_act, dtype=np.int64), ms)

    def _softmax_sub(eta: np.ndarray) -> np.ndarray:
        mx = np.maximum.reduceat(eta, starts)
        ex = np.exp(eta - np.repeat(mx, ms))
        denom = np.add.reduceat(ex, starts)
        return ex / np.repeat(denom, ms)

    # Fit 1D baseline slope beta via Newton-Raphson.
    beta = 1.0
    for _ in range(10):
        p = _softmax_sub(beta * bz)
        e_b = np.add.reduceat(p * bz, starts)
        e_b2 = np.add.reduceat(p * bz * bz, starts)
        var_b = np.maximum(e_b2 - e_b * e_b, 0.0)
        grad = float(np.sum((ys - np.repeat(ks, ms) * p) * bz))
        hess = float(np.sum(ks * var_b))
        if hess <= 1e-12:
            break
        step = max(-2.0, min(2.0, grad / hess))
        beta += step
        if abs(step) < 1e-6:
            break

    # Evaluate residual scores & Fisher info at gamma = 0 (and one-step / Newton MLE for gamma).
    p0 = _softmax_sub(beta * bz)
    resid = ys - np.repeat(ks, ms) * p0
    u_feed = np.add.reduceat(resid * fz, starts)

    e_f = np.add.reduceat(p0 * fz, starts)
    e_f2 = np.add.reduceat(p0 * fz * fz, starts)
    var_f = np.maximum(e_f2 - e_f * e_f, 0.0)
    i_feed = ks * var_f

    total_u = float(u_feed.sum())
    total_i = float(i_feed.sum())
    meat = float(np.sum(u_feed * u_feed))

    if total_i <= 1e-12 or meat <= 1e-18:
        gamma_hat = 0.0
        se_sw = float("nan")
        z_sw = 0.0
        z_rao = 0.0
    else:
        gamma_hat = total_u / total_i
        se_sw = math.sqrt(meat) / total_i
        z_sw = gamma_hat / se_sw if se_sw > 1e-12 else 0.0
        z_rao = total_u / math.sqrt(meat)

    # Within-feed permutation null on Rao score statistic (keeping p0, ys fixed).
    perm_p = 1.0
    if n_perm > 0 and meat > 1e-18:
        rng = np.random.default_rng(seed)
        obs_abs_u = abs(total_u)
        exceed = 0
        # Pre-extract per-feed slice offsets for fast permutation.
        ends = starts + ms
        for _ in range(int(n_perm)):
            # Vectorized within-feed permutation via random keys sorted within feed.
            keys = rng.random(len(fz))
            order = np.lexsort((keys, f_idx_sub))
            fz_perm = fz[order]
            u_p = float(np.sum(resid * fz_perm))
            if abs(u_p) >= obs_abs_u - 1e-12:
                exceed += 1
        perm_p = float(exceed + 1) / float(int(n_perm) + 1)

    return {
        "n_feeds": int(n_act),
        "beta_base": float(beta),
        "gamma_hat": float(gamma_hat),
        "se_sandwich": float(se_sw),
        "z_sandwich": float(z_sw),
        "z_rao": float(z_rao),
        "perm_p_value": float(perm_p),
        "n_perm": int(n_perm),
    }


__all__ = [
    "audit_click_sign",
    "audit_own_user_leakage",
    "audit_distribution_and_psi",
    "screen_conditional_logit_residual",
]
