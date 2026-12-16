"""Deterministic SplitMix64 tie-breaking, verified Parquet export, and gated submission shipping.

All Parquet I/O uses pure ``pyarrow`` + ``numpy`` (zero polars/pandas dependency) and
enforces:
  - Exact Arrow schema: ``feed_id: int32, item_id: int32, score: float32``.
  - Exact 1:1 ``(feed_id, item_id)`` bijection and row order matching ``sample_submission.parquet``.
  - Strictly finite values, zero nulls, and strictly ``0`` within-feed ties.
  - Mandatory ``SignedPromotionGate`` + ``PSI(val_G -> test) <= max_psi`` checks before
    shipping (raising ``GateBlockedError`` unless an explicit ``override_reason`` is logged).
"""

from __future__ import annotations

import datetime as _dt
import os
from pathlib import Path
import time
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..core.config import GateConfig
from ..core.metrics import FeedMetricContext, psi_ks_1d
from ..core.provenance import atomic_write_json, sha256_file
from ..core.types import ContractViolationError, GateBlockedError
from .signed_gate import SignedPromotionGate, audit_member_swaps


def _splitmix64_u64(x: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 mixer over ``uint64`` arrays."""
    with np.errstate(over="ignore"):
        z = (np.asarray(x, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
        z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
        z = (z ^ (z >> np.uint64(31))).astype(np.uint64)
    return z


def _count_within_feed_ties(scores: np.ndarray, c_off: np.ndarray) -> int:
    """Count total excess duplicate values across all contiguous feeds."""
    s = np.asarray(scores)
    n_feeds = len(c_off) - 1
    ties = 0
    for f in range(n_feeds):
        a, b = int(c_off[f]), int(c_off[f + 1])
        m = b - a
        if m <= 1:
            continue
        seg = np.sort(s[a:b])
        ties += int(np.sum(seg[1:] == seg[:-1]))
    return ties


def _count_ties_by_feed_ids(scores: np.ndarray, feed_ids: np.ndarray) -> int:
    """Count within-feed ties for arbitrary (possibly non-contiguous) ``feed_ids``."""
    s = np.asarray(scores)
    f = np.asarray(feed_ids, dtype=np.int64)
    if s.size <= 1:
        return 0
    order = np.lexsort((s, f))
    fs = f[order]
    ss = s[order]
    return int(np.sum((fs[1:] == fs[:-1]) & (ss[1:] == ss[:-1])))


def break_ties_splitmix64_f32(
    scores_f32: np.ndarray,
    c_off: np.ndarray,
    item_ids: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Deterministically break within-feed float32 ties using SplitMix64 + ULP ``nextafter``.

    Strict ordering of non-tied float32 scores is preserved 100%; tied entries within
    a feed are ordered deterministically by ``splitmix64(feed_idx, item_id)`` and nudged
    downward by minimal float32 ULPs via ``np.nextafter(..., -inf)``.

    Hard-asserts strictly ``0`` within-feed ties and finite float32 values before returning.

    Returns:
        ``(tie_broken_scores_f32, n_fixed_feeds)``
    """
    off = np.asarray(c_off, dtype=np.int64)
    if off.ndim != 1 or len(off) < 1 or int(off[0]) != 0:
        raise ValueError(f"Invalid c_off: shape={off.shape}")
    n_rows = int(off[-1])
    n_feeds = len(off) - 1

    f32 = np.asarray(scores_f32, dtype=np.float32).ravel().copy()
    iids = np.asarray(item_ids, dtype=np.int64).ravel()
    if f32.size != n_rows or iids.size != n_rows:
        raise ValueError(
            f"Length mismatch: scores={f32.size}, item_ids={iids.size}, c_off[-1]={n_rows}"
        )
    if n_rows > 0 and not np.isfinite(f32).all():
        raise ValueError("scores_f32 contains non-finite (NaN/Inf) values")

    if n_feeds == 0 or n_rows == 0:
        return f32, 0

    m = np.diff(off).astype(np.int64)
    feed_of_row = np.repeat(np.arange(n_feeds, dtype=np.uint64), m)
    with np.errstate(over="ignore"):
        seed_key = _splitmix64_u64(feed_of_row) ^ iids.view(np.uint64)
        tie_hash = _splitmix64_u64(seed_key)

    neg_inf_f32 = np.float32(-np.inf)
    n_fixed_feeds = 0

    for f in range(n_feeds):
        a, b = int(off[f]), int(off[f + 1])
        if b - a <= 1:
            continue
        seg = f32[a:b]
        s_sorted = np.sort(seg)
        if not np.any(s_sorted[1:] == s_sorted[:-1]):
            continue

        n_fixed_feeds += 1
        # Descending primary key: score_f32; deterministic secondary key: descending tie_hash.
        # Use uint64 bit-flip (~h) for ascending lexsort secondary key so higher hash ranks first.
        h_seg = tie_hash[a:b]
        order = np.lexsort((np.bitwise_not(h_seg), -seg))
        v = seg[order].copy()
        for i in range(1, len(v)):
            if v[i] >= v[i - 1]:
                v[i] = np.nextafter(v[i - 1], neg_inf_f32)
        out_seg = np.empty_like(v)
        out_seg[order] = v
        f32[a:b] = out_seg

    rem_ties = _count_within_feed_ties(f32, off)
    if rem_ties != 0:
        raise ContractViolationError(
            f"FATAL: {rem_ties} within-feed ties remain after break_ties_splitmix64_f32!"
        )
    if not np.isfinite(f32).all():
        raise ContractViolationError(
            "FATAL: non-finite values produced during break_ties_splitmix64_f32!"
        )
    return f32, n_fixed_feeds


def export_verified_parquet(
    scores_f32: np.ndarray,
    sample_sub_path: Union[str, Path],
    feed_ids: np.ndarray,
    item_ids: np.ndarray,
    M: np.ndarray,
    c_off: np.ndarray,
    out_path: Union[str, Path],
) -> Dict[str, Any]:
    """Export float32 scores to Parquet enforcing exact schema, bijection, order, and 0 ties.

    Args:
        scores_f32: 1D finite float32 score array of length ``c_off[-1]``.
        sample_sub_path: Path to official ``sample_submission.parquet``.
        feed_ids: Either per-feed ``feed_id`` array (len ``len(M)``) or per-row ``feed_id``
            array (len ``c_off[-1]``).
        item_ids: Per-row ``item_id`` array (len ``c_off[-1]``).
        M: Per-feed candidate counts matching ``np.diff(c_off)``.
        c_off: Contiguous int64 feed boundary offsets of length ``len(M) + 1``.
        out_path: Destination ``.parquet`` file path (written atomically).

    Returns:
        Verification summary dictionary.
    """
    sample_p = Path(sample_sub_path)
    if not sample_p.is_file():
        raise FileNotFoundError(f"sample_submission.parquet not found: {sample_p}")

    off = np.asarray(c_off, dtype=np.int64)
    m_arr = np.asarray(M, dtype=np.int64)
    if len(off) != len(m_arr) + 1 or int(off[0]) != 0 or not np.array_equal(np.diff(off), m_arr):
        raise ContractViolationError("M does not match np.diff(c_off)")
    n_rows = int(off[-1])
    n_feeds = len(m_arr)

    sc = np.asarray(scores_f32, dtype=np.float32).ravel()
    if sc.size != n_rows:
        raise ContractViolationError(f"scores_f32 length {sc.size} != c_off[-1] ({n_rows})")
    if n_rows > 0 and not np.isfinite(sc).all():
        raise ContractViolationError("scores_f32 contains NaN/Inf values")

    ties_in = _count_within_feed_ties(sc, off)
    if ties_in != 0:
        raise ContractViolationError(
            f"Refusing to export Parquet with {ties_in} within-feed ties; "
            "run break_ties_splitmix64_f32 first."
        )

    fids_raw = np.asarray(feed_ids, dtype=np.int64).ravel()
    if fids_raw.size == n_feeds:
        tfid = np.repeat(fids_raw, m_arr)
    elif fids_raw.size == n_rows:
        tfid = fids_raw
    else:
        raise ContractViolationError(
            f"feed_ids length {fids_raw.size} matches neither n_feeds={n_feeds} nor n_rows={n_rows}"
        )

    tiid = np.asarray(item_ids, dtype=np.int64).ravel()
    if tiid.size != n_rows:
        raise ContractViolationError(f"item_ids length {tiid.size} != n_rows={n_rows}")

    sample_tbl = pq.read_table(sample_p, columns=["feed_id", "item_id"])
    n_sample = sample_tbl.num_rows
    if n_sample != n_rows:
        raise ContractViolationError(
            f"Row count mismatch vs sample_submission.parquet: test={n_rows:,} vs sample={n_sample:,}"
        )

    sfid = sample_tbl["feed_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    siid = sample_tbl["item_id"].to_numpy(zero_copy_only=False).astype(np.int64)

    if np.array_equal(sfid, tfid) and np.array_equal(siid, tiid):
        aligned = sc.astype(np.float32, copy=True)
        reordered = False
    else:
        ord_t = np.lexsort((tiid, tfid))
        ord_s = np.lexsort((siid, sfid))
        if not (
            np.array_equal(tfid[ord_t], sfid[ord_s])
            and np.array_equal(tiid[ord_t], siid[ord_s])
        ):
            raise ContractViolationError(
                "FATAL: (feed_id, item_id) bijection mismatch vs sample_submission.parquet!"
            )
        # Ensure (feed_id, item_id) pairs are strictly unique (true 1:1 bijection).
        if n_rows > 1:
            dup_s = np.any(
                (sfid[ord_s][1:] == sfid[ord_s][:-1])
                & (siid[ord_s][1:] == siid[ord_s][:-1])
            )
            if dup_s:
                raise ContractViolationError(
                    "FATAL: Duplicate (feed_id, item_id) keys detected in sample_submission!"
                )
        aligned = np.empty(n_rows, dtype=np.float32)
        aligned[ord_s] = sc[ord_t]
        reordered = True

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp.parquet"

    out_tbl = pa.table(
        {
            "feed_id": pa.array(sfid.astype(np.int32), type=pa.int32()),
            "item_id": pa.array(siid.astype(np.int32), type=pa.int32()),
            "score": pa.array(aligned.astype(np.float32), type=pa.float32()),
        }
    )
    try:
        pq.write_table(out_tbl, tmp)
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise

    # Read-back verification to guarantee on-disk integrity.
    chk = verify_shipped_parquet(dst, sample_p)
    chk["reordered"] = bool(reordered)
    chk["n_feeds"] = int(n_feeds)
    return chk


def verify_shipped_parquet(
    pq_path: Union[str, Path],
    sample_sub_path: Union[str, Path],
    incumbent_pq_path: Optional[Union[str, Path]] = None,
    min_corr: float = 0.99,
) -> Dict[str, Any]:
    """Verify a shipped Parquet file against ``sample_submission.parquet`` and optional incumbent.

    Checks:
      1. Exact schema ``feed_id: int32, item_id: int32, score: float32``.
      2. Exact row count and 1:1 row-order ``(feed_id, item_id)`` match vs ``sample_sub_path``.
      3. Zero nulls, strictly finite float32 scores, and strictly ``0`` within-feed ties.
      4. If ``incumbent_pq_path`` is supplied: computes global & per-feed Pearson correlation
         and top-1 agreement, raising ``ContractViolationError`` if correlation ``< min_corr``.
    """
    p = Path(pq_path)
    sp = Path(sample_sub_path)
    if not p.is_file():
        raise FileNotFoundError(f"Shipped parquet not found: {p}")
    if not sp.is_file():
        raise FileNotFoundError(f"sample_submission.parquet not found: {sp}")

    tbl = pq.read_table(p)
    expected_names = ["feed_id", "item_id", "score"]
    if tbl.schema.names != expected_names:
        raise ContractViolationError(
            f"Parquet columns {tbl.schema.names} != expected {expected_names}"
        )
    if tbl.schema.field("feed_id").type != pa.int32():
        raise ContractViolationError(
            f"feed_id dtype {tbl.schema.field('feed_id').type} != int32"
        )
    if tbl.schema.field("item_id").type != pa.int32():
        raise ContractViolationError(
            f"item_id dtype {tbl.schema.field('item_id').type} != int32"
        )
    if tbl.schema.field("score").type != pa.float32():
        raise ContractViolationError(
            f"score dtype {tbl.schema.field('score').type} != float32"
        )

    for col in expected_names:
        if tbl[col].null_count != 0:
            raise ContractViolationError(
                f"Parquet column {col!r} has {tbl[col].null_count} null values"
            )

    sample_tbl = pq.read_table(sp, columns=["feed_id", "item_id"])
    if tbl.num_rows != sample_tbl.num_rows:
        raise ContractViolationError(
            f"Row count mismatch: shipped={tbl.num_rows:,} vs sample={sample_tbl.num_rows:,}"
        )

    fid = tbl["feed_id"].to_numpy(zero_copy_only=False)
    iid = tbl["item_id"].to_numpy(zero_copy_only=False)
    sc = tbl["score"].to_numpy(zero_copy_only=False)
    sfid = sample_tbl["feed_id"].to_numpy(zero_copy_only=False).astype(np.int32)
    siid = sample_tbl["item_id"].to_numpy(zero_copy_only=False).astype(np.int32)

    if not (np.array_equal(fid, sfid) and np.array_equal(iid, siid)):
        raise ContractViolationError(
            "Shipped parquet (feed_id, item_id) row order does not match sample_submission.parquet"
        )

    if sc.size > 0 and not np.isfinite(sc).all():
        raise ContractViolationError("Shipped parquet contains non-finite scores")

    ties = _count_ties_by_feed_ids(sc, fid)
    if ties != 0:
        raise ContractViolationError(
            f"Shipped parquet has {ties} within-feed score ties (must be 0)"
        )

    full_sha = sha256_file(p)
    result: Dict[str, Any] = {
        "out_path": p.resolve().as_posix(),
        "rows": int(tbl.num_rows),
        "schema": {
            "feed_id": str(tbl.schema.field("feed_id").type),
            "item_id": str(tbl.schema.field("item_id").type),
            "score": str(tbl.schema.field("score").type),
        },
        "ties": int(ties),
        "finite": True,
        "sha256": full_sha,
        "sha16": full_sha[:16],
        "score_min": float(sc.min()) if sc.size > 0 else float("nan"),
        "score_max": float(sc.max()) if sc.size > 0 else float("nan"),
        "score_mean": float(sc.mean()) if sc.size > 0 else float("nan"),
        "score_std": float(sc.std()) if sc.size > 0 else float("nan"),
        "incumbent_check": None,
    }

    if incumbent_pq_path is not None:
        inc_p = Path(incumbent_pq_path)
        if not inc_p.is_file():
            raise FileNotFoundError(f"Incumbent parquet not found: {inc_p}")
        inc_tbl = pq.read_table(inc_p, columns=["feed_id", "item_id", "score"])
        if inc_tbl.num_rows != tbl.num_rows:
            raise ContractViolationError(
                f"Incumbent row count {inc_tbl.num_rows:,} != shipped {tbl.num_rows:,}"
            )
        inc_fid = inc_tbl["feed_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        inc_iid = inc_tbl["item_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        inc_sc = inc_tbl["score"].to_numpy(zero_copy_only=False).astype(np.float64)

        cur_fid = fid.astype(np.int64)
        cur_iid = iid.astype(np.int64)
        cur_sc = sc.astype(np.float64)

        if not (np.array_equal(inc_fid, cur_fid) and np.array_equal(inc_iid, cur_iid)):
            ord_i = np.lexsort((inc_iid, inc_fid))
            ord_c = np.lexsort((cur_iid, cur_fid))
            if not (
                np.array_equal(inc_fid[ord_i], cur_fid[ord_c])
                and np.array_equal(inc_iid[ord_i], cur_iid[ord_c])
            ):
                raise ContractViolationError(
                    "Incumbent parquet (feed_id, item_id) keys do not match shipped parquet"
                )
            aligned_inc = np.empty_like(inc_sc)
            aligned_inc[ord_c] = inc_sc[ord_i]
            inc_sc = aligned_inc

        if cur_sc.size >= 2 and cur_sc.std() > 1e-12 and inc_sc.std() > 1e-12:
            global_corr = float(np.corrcoef(cur_sc, inc_sc)[0, 1])
        else:
            global_corr = 1.0

        # Per-feed correlation & top-1 agreement (grouped by feed_id)
        ord_f = np.argsort(cur_fid, kind="mergesort")
        f_sorted = cur_fid[ord_f]
        s1_sorted = cur_sc[ord_f]
        s2_sorted = inc_sc[ord_f]
        boundaries = np.flatnonzero(np.r_[True, f_sorted[1:] != f_sorted[:-1], True])
        n_f = len(boundaries) - 1
        top1_eq = np.empty(n_f, dtype=np.float64)
        feed_corrs = np.empty(n_f, dtype=np.float64)
        for idx in range(n_f):
            a, b = int(boundaries[idx]), int(boundaries[idx + 1])
            v1 = s1_sorted[a:b]
            v2 = s2_sorted[a:b]
            top1_eq[idx] = float(np.argmax(v1) == np.argmax(v2))
            if b - a >= 2 and v1.std() > 1e-12 and v2.std() > 1e-12:
                feed_corrs[idx] = float(np.corrcoef(v1, v2)[0, 1])
            else:
                feed_corrs[idx] = 1.0

        mean_feed_corr = float(feed_corrs.mean()) if n_f > 0 else 1.0
        top1_agree = float(top1_eq.mean()) if n_f > 0 else 1.0

        inc_report = {
            "incumbent_path": inc_p.resolve().as_posix(),
            "global_corr": global_corr,
            "mean_feed_corr": mean_feed_corr,
            "top1_agree": top1_agree,
            "min_corr": float(min_corr),
            "passed": bool(mean_feed_corr >= min_corr and global_corr >= min_corr),
        }
        result["incumbent_check"] = inc_report
        if mean_feed_corr < min_corr or global_corr < min_corr:
            raise ContractViolationError(
                f"Incumbent correlation check failed: mean_feed_corr={mean_feed_corr:.5f}, "
                f"global_corr={global_corr:.5f} (both must be >= min_corr={min_corr:.5f})"
            )

    return result


class SubmissionShipper:
    """End-to-end gated submission shipper: Gate -> PSI -> TieBreak -> Parquet -> Verify -> Manifest."""

    def __init__(self, gate_config: Optional[GateConfig] = None) -> None:
        self.gate_config: GateConfig = gate_config if gate_config is not None else GateConfig()
        self.gate = SignedPromotionGate(self.gate_config)

    def ship(
        self,
        *,
        tag: str,
        val_ctx: FeedMetricContext,
        base_val_by_regime: Mapping[str, np.ndarray],
        cand_val_by_regime: Mapping[str, np.ndarray],
        test_scores: np.ndarray,
        sample_sub_path: Union[str, Path],
        test_feed_ids: np.ndarray,
        test_item_ids: np.ndarray,
        test_M: np.ndarray,
        test_c_off: np.ndarray,
        out_dir: Union[str, Path],
        incumbent_pq_path: Optional[Union[str, Path]] = None,
        min_corr: float = 0.99,
        a: float = 1.0,
        is_delta: bool = False,
        override_reason: Optional[str] = None,
        member_deltas: Optional[Mapping[str, Any]] = None,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run full gated shipping pipeline and write ``manifest_ship_<tag>.json``.

        Raises:
            GateBlockedError: If ``SignedPromotionGate``, member-swap audit, or
                ``PSI(val_G -> test) <= max_psi`` fails and no non-empty
                ``override_reason`` is supplied.
        """
        if not isinstance(tag, str) or not tag.strip() or any(ch.isspace() for ch in tag):
            raise ValueError(f"tag must be a non-empty string without whitespace, got {tag!r}")

        has_override = bool(override_reason and str(override_reason).strip())

        # 1. Signed promotion gate
        verdict = self.gate.evaluate(
            val_ctx,
            base_val_by_regime,
            cand_val_by_regime,
            is_delta=is_delta,
            a=a,
        )

        swap_audit: Optional[Dict[str, Any]] = None
        if member_deltas is not None:
            swap_audit = audit_member_swaps(
                member_deltas, max_g_drop_u=self.gate_config.max_member_g_drop_u
            )
            verdict.member_swap_audit = swap_audit

        gate_failures: list[str] = []
        if not verdict.passed:
            gate_failures.append(
                f"SignedPromotionGate={verdict.status}: " + "; ".join(verdict.reasons)
            )
        if swap_audit is not None and not swap_audit["passed"]:
            flagged_names = [f["member"] for f in swap_audit["flagged"]]
            gate_failures.append(
                f"Member swap audit flagged {flagged_names} "
                f"(max_g_drop_u={self.gate_config.max_member_g_drop_u})"
            )

        # 2. PSI(val_G -> test) stability check
        gate_reg = self.gate_config.gate_regime
        if gate_reg not in cand_val_by_regime:
            raise GateBlockedError(
                f"Cannot compute PSI({gate_reg} -> test): {gate_reg!r} missing from cand_val_by_regime"
            )
        val_g_scores = (
            np.asarray(base_val_by_regime[gate_reg], dtype=np.float64)
            + float(a) * np.asarray(cand_val_by_regime[gate_reg], dtype=np.float64)
            if is_delta
            else np.asarray(cand_val_by_regime[gate_reg], dtype=np.float64)
        )
        psi_report = psi_ks_1d(val_g_scores, test_scores)
        psi_val = float(psi_report["psi"])
        psi_passed = bool(np.isfinite(psi_val) and psi_val <= self.gate_config.max_psi)
        if not psi_passed:
            gate_failures.append(
                f"PSI({gate_reg}->test)={psi_val:.6f} > max_psi={self.gate_config.max_psi:.6f}"
            )

        if gate_failures and not has_override:
            raise GateBlockedError(
                f"Submission shipping blocked for tag={tag!r} "
                f"(pass explicit override_reason to bypass):\n  - "
                + "\n  - ".join(gate_failures)
            )

        # 3. Deterministic SplitMix64 ULP tie-breaking
        scores_tiebroken, n_fixed_feeds = break_ties_splitmix64_f32(
            test_scores, test_c_off, test_item_ids
        )

        # 4. Export verified Parquet
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        pq_out = out_root / f"{tag}.parquet"
        export_info = export_verified_parquet(
            scores_tiebroken,
            sample_sub_path,
            test_feed_ids,
            test_item_ids,
            test_M,
            test_c_off,
            pq_out,
        )

        # 5. Full verification against sample_submission & optional incumbent parquet
        verify_info = verify_shipped_parquet(
            pq_out,
            sample_sub_path,
            incumbent_pq_path=incumbent_pq_path,
            min_corr=min_corr,
        )

        # 6. Atomic manifest write
        manifest: Dict[str, Any] = {
            "tag": tag,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "parquet_path": pq_out.resolve().as_posix(),
            "parquet_sha256": verify_info["sha256"],
            "parquet_sha16": verify_info["sha16"],
            "gate_verdict": verdict.to_dict(),
            "gate_overridden": bool(gate_failures and has_override),
            "override_reason": str(override_reason).strip() if has_override else "",
            "gate_failures_overridden": gate_failures if (gate_failures and has_override) else [],
            "psi_val_g_to_test": {
                **psi_report,
                "max_psi": float(self.gate_config.max_psi),
                "passed": psi_passed,
            },
            "tie_break": {
                "method": "splitmix64_f32_ulp",
                "n_fixed_feeds": int(n_fixed_feeds),
                "remaining_ties": int(verify_info["ties"]),
            },
            "export_verification": export_info,
            "shipped_verification": verify_info,
            "extra_metadata": dict(extra_metadata) if extra_metadata is not None else {},
        }

        manifest_path = out_root / f"manifest_ship_{tag}.json"
        atomic_write_json(manifest_path, manifest)
        manifest["manifest_path"] = manifest_path.resolve().as_posix()
        return manifest


__all__ = [
    "break_ties_splitmix64_f32",
    "export_verified_parquet",
    "verify_shipped_parquet",
    "SubmissionShipper",
]
