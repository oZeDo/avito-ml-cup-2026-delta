"""Vectorized ranking metrics, calibration NLL, paired delta stats, and PSI/KS shift checks.

All NDCG definitions match the official Avito ML Cup 2026 evaluator
(``baseline/calculate_metrics.py`` and ``ops/v2_20261122/eval_flagship_4regimes.py``):
binary gains, ``1 / log2(rank + 2)`` discounts, unweighted average over feeds,
pessimistic tie-breaking by default, and ``NDCG = 1.0`` for feeds without positives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import ks_2samp

from .types import ContractViolationError

_Z95 = 1.959963984540054


def _validate_offsets(c_off: np.ndarray, n_rows: int) -> np.ndarray:
    off = np.asarray(c_off, dtype=np.int64)
    if off.ndim != 1 or len(off) < 1:
        raise ValueError(f"c_off must be 1D with length >= 1, got shape={off.shape}")
    if int(off[0]) != 0 or int(off[-1]) != n_rows:
        raise ValueError(
            f"c_off endpoints mismatch: c_off[0]={off[0]}, c_off[-1]={off[-1]}, n_rows={n_rows}"
        )
    if len(off) > 1 and np.any(off[1:] < off[:-1]):
        raise ValueError("c_off must be monotonically non-decreasing")
    return off


def _validate_binary_y(y: np.ndarray) -> np.ndarray:
    yf = np.asarray(y, dtype=np.float64)
    if yf.ndim != 1:
        raise ValueError(f"y must be 1D, got shape={yf.shape}")
    if yf.size > 0 and not np.all((yf == 0.0) | (yf == 1.0)):
        raise ValueError("y must contain only binary 0/1 values")
    return yf


def _validate_scores(scores: np.ndarray, expected_len: int) -> np.ndarray:
    sf = np.asarray(scores, dtype=np.float64)
    if sf.ndim != 1 or sf.shape[0] != expected_len:
        raise ValueError(f"scores shape {sf.shape} != expected ({expected_len},)")
    if sf.size > 0 and not np.isfinite(sf).all():
        raise ValueError("scores contains non-finite (NaN/inf) values")
    return sf


@dataclass
class FeedMetricContext:
    """Precomputed per-feed indexing for fast repeated evaluation on one split."""

    y: np.ndarray
    c_off: np.ndarray
    clean_mask: Optional[np.ndarray] = None
    M: Optional[np.ndarray] = None
    H: Optional[np.ndarray] = None
    day: Optional[np.ndarray] = None
    ts: Optional[np.ndarray] = None
    feed_of_row: np.ndarray = field(init=False, repr=False)
    rank_in_feed: np.ndarray = field(init=False, repr=False)
    pos_per_feed: np.ndarray = field(init=False, repr=False)
    max_m: int = field(init=False)
    disc: np.ndarray = field(init=False, repr=False)
    cdisc: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.y = _validate_binary_y(self.y)
        self.c_off = _validate_offsets(self.c_off, len(self.y))
        n_feeds = len(self.c_off) - 1
        derived_m = np.diff(self.c_off).astype(np.int64)
        if self.M is None:
            self.M = derived_m
        else:
            m_arr = np.asarray(self.M, dtype=np.int64)
            if m_arr.shape != (n_feeds,) or not np.array_equal(m_arr, derived_m):
                raise ValueError("M does not match np.diff(c_off)")
            self.M = m_arr

        if self.clean_mask is None:
            self.clean_mask = np.ones(n_feeds, dtype=bool)
        else:
            cm = np.asarray(self.clean_mask, dtype=bool)
            if cm.shape != (n_feeds,):
                raise ValueError(f"clean_mask shape {cm.shape} != ({n_feeds},)")
            self.clean_mask = cm

        if self.H is not None:
            h_arr = np.asarray(self.H, dtype=np.int64)
            if h_arr.shape != (n_feeds,):
                raise ValueError(f"H shape {h_arr.shape} != ({n_feeds},)")
            self.H = h_arr

        if self.ts is not None:
            ts_arr = np.asarray(self.ts, dtype=np.int64)
            if ts_arr.shape != (n_feeds,):
                raise ValueError(f"ts shape {ts_arr.shape} != ({n_feeds},)")
            self.ts = ts_arr
            if self.day is None and n_feeds > 0:
                d = (ts_arr + 3 * 3600) // 86400
                self.day = (d - d.min()).astype(np.int64)

        if self.day is not None:
            d_arr = np.asarray(self.day, dtype=np.int64)
            if d_arr.shape != (n_feeds,):
                raise ValueError(f"day shape {d_arr.shape} != ({n_feeds},)")
            self.day = d_arr

        n_rows = len(self.y)
        if n_feeds == 0:
            self.feed_of_row = np.empty(0, dtype=np.int64)
            self.rank_in_feed = np.empty(0, dtype=np.int64)
            self.pos_per_feed = np.empty(0, dtype=np.int64)
            self.max_m = 0
            self.disc = np.empty(0, dtype=np.float64)
            self.cdisc = np.zeros(1, dtype=np.float64)
            return

        self.feed_of_row = np.repeat(np.arange(n_feeds, dtype=np.int64), self.M)
        self.rank_in_feed = (
            np.arange(n_rows, dtype=np.int64) - np.repeat(self.c_off[:-1], self.M)
            if n_rows > 0
            else np.empty(0, dtype=np.int64)
        )
        self.pos_per_feed = (
            np.bincount(self.feed_of_row, weights=self.y, minlength=n_feeds).astype(np.int64)
            if n_rows > 0
            else np.zeros(n_feeds, dtype=np.int64)
        )
        self.max_m = int(self.M.max()) if n_feeds > 0 else 0
        self.disc = (
            1.0 / np.log2(np.arange(self.max_m, dtype=np.float64) + 2.0)
            if self.max_m > 0
            else np.empty(0, dtype=np.float64)
        )
        self.cdisc = np.concatenate(([0.0], np.cumsum(self.disc)))

    @property
    def n_feeds(self) -> int:
        return len(self.c_off) - 1

    @property
    def n_rows(self) -> int:
        return len(self.y)

    @property
    def n_clean(self) -> int:
        return int(self.clean_mask.sum()) if self.clean_mask is not None else self.n_feeds

    @classmethod
    def from_feed_lengths(
        cls,
        y: np.ndarray,
        M: np.ndarray,
        *,
        clean_mask: Optional[np.ndarray] = None,
        H: Optional[np.ndarray] = None,
        day: Optional[np.ndarray] = None,
        ts: Optional[np.ndarray] = None,
    ) -> "FeedMetricContext":
        m_arr = np.asarray(M, dtype=np.int64)
        c_off = np.zeros(len(m_arr) + 1, dtype=np.int64)
        np.cumsum(m_arr, out=c_off[1:])
        return cls(y=y, c_off=c_off, clean_mask=clean_mask, M=m_arr, H=H, day=day, ts=ts)


def _prepare_context(
    y: np.ndarray,
    c_off: np.ndarray,
    ctx: Optional[FeedMetricContext],
) -> FeedMetricContext:
    if ctx is not None:
        return ctx
    return FeedMetricContext(y=y, c_off=c_off)


def ndcg_per_feed(
    y: np.ndarray,
    scores: np.ndarray,
    c_off: np.ndarray,
    *,
    mode: str = "pessimistic",
    k: Optional[int] = None,
    ctx: Optional[FeedMetricContext] = None,
) -> np.ndarray:
    """Compute exact vectorized per-feed NDCG (pessimistic, optimistic, or midpoint ties).

    Feeds with zero positives receive ``NDCG = 1.0``.

    Args:
        y: 1D binary target array of length ``N``.
        scores: 1D finite float score array of length ``N``.
        c_off: 1D int64 contiguous feed boundary offsets of length ``F + 1``.
        mode: Tie-handling mode: ``"pessimistic"`` (default), ``"midpoint"``, or ``"optimistic"``.
        k: Optional top-k cutoff (e.g. ``1``, ``3``, ``10``, ``30``). ``None`` = full feed.
        ctx: Optional precomputed ``FeedMetricContext`` to avoid recomputing offsets/discounts.

    Returns:
        1D float64 array of length ``F`` with per-feed NDCG values.
    """
    if mode not in ("pessimistic", "midpoint", "optimistic"):
        raise ValueError(f"Unsupported NDCG tie mode={mode!r}; expected pessimistic/midpoint/optimistic")
    if k is not None and int(k) < 1:
        raise ValueError(f"k must be >= 1 or None, got {k!r}")

    c = _prepare_context(y, c_off, ctx)
    sf = _validate_scores(scores, c.n_rows)
    n_feeds = c.n_feeds
    if n_feeds == 0:
        return np.empty(0, dtype=np.float64)
    if c.n_rows == 0:
        return np.ones(n_feeds, dtype=np.float64)

    n_pos = c.pos_per_feed
    if k is None:
        w = c.disc[c.rank_in_feed]
        denom = c.cdisc[n_pos]
    else:
        k_int = int(k)
        w = np.where(c.rank_in_feed < k_int, c.disc[c.rank_in_feed], 0.0)
        denom = c.cdisc[np.minimum(n_pos, k_int)]
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    has_pos = n_pos > 0

    nd_pess: Optional[np.ndarray] = None
    if mode in ("pessimistic", "midpoint"):
        order_p = np.lexsort((c.y, -sf, c.feed_of_row))
        dcg_p = np.bincount(c.feed_of_row, weights=c.y[order_p] * w, minlength=n_feeds)
        nd_pess = np.where(has_pos, dcg_p / safe_denom, 1.0)
        if mode == "pessimistic":
            return nd_pess

    order_o = np.lexsort((-c.y, -sf, c.feed_of_row))
    dcg_o = np.bincount(c.feed_of_row, weights=c.y[order_o] * w, minlength=n_feeds)
    nd_opt = np.where(has_pos, dcg_o / safe_denom, 1.0)
    if mode == "optimistic":
        return nd_opt
    assert nd_pess is not None
    return 0.5 * (nd_pess + nd_opt)


def verify_ndcg_independent(
    y: np.ndarray,
    scores: np.ndarray,
    c_off: np.ndarray,
    ndcg_vec: np.ndarray,
    *,
    mode: str = "pessimistic",
    k: Optional[int] = None,
    tol: float = 1e-10,
) -> float:
    """Independently cross-check a per-feed NDCG vector via a scalar per-feed loop.

    Raises:
        ContractViolationError: If ``max(|ndcg_vec - scalar|) >= tol``.

    Returns:
        Maximum absolute elementwise discrepancy across all feeds.
    """
    if mode not in ("pessimistic", "midpoint", "optimistic"):
        raise ValueError(f"Unsupported mode={mode!r}")
    yf = _validate_binary_y(y)
    off = _validate_offsets(c_off, len(yf))
    sf = _validate_scores(scores, len(yf))
    vec = np.asarray(ndcg_vec, dtype=np.float64)
    n_feeds = len(off) - 1
    if vec.shape != (n_feeds,):
        raise ValueError(f"ndcg_vec shape {vec.shape} != ({n_feeds},)")
    if n_feeds == 0:
        return 0.0

    cutoff = int(k) if k is not None else None
    max_m = int(np.diff(off).max())
    discounts = 1.0 / np.log2(np.arange(max_m, dtype=np.float64) + 2.0) if max_m > 0 else np.empty(0)
    scalar = np.empty(n_feeds, dtype=np.float64)

    for i in range(n_feeds):
        a, b = int(off[i]), int(off[i + 1])
        m = b - a
        labels = yf[a:b]
        ideal = np.sort(labels)[::-1]
        if ideal.sum() == 0.0:
            scalar[i] = 1.0
            continue
        disc_f = discounts[:m]
        denom = float(np.dot(ideal[:cutoff], disc_f[:cutoff]))
        if denom == 0.0:
            scalar[i] = 1.0
            continue
        s_f = sf[a:b]
        if mode == "pessimistic":
            ranked = labels[np.lexsort((labels, -s_f))]
            scalar[i] = float(np.dot(ranked[:cutoff], disc_f[:cutoff])) / denom
        elif mode == "optimistic":
            ranked = labels[np.lexsort((-labels, -s_f))]
            scalar[i] = float(np.dot(ranked[:cutoff], disc_f[:cutoff])) / denom
        else:
            r_p = labels[np.lexsort((labels, -s_f))]
            r_o = labels[np.lexsort((-labels, -s_f))]
            val_p = float(np.dot(r_p[:cutoff], disc_f[:cutoff])) / denom
            val_o = float(np.dot(r_o[:cutoff], disc_f[:cutoff])) / denom
            scalar[i] = 0.5 * (val_p + val_o)

    max_diff = float(np.max(np.abs(vec - scalar)))
    if not math.isfinite(max_diff) or max_diff >= tol:
        worst = int(np.argmax(np.abs(vec - scalar)))
        raise ContractViolationError(
            f"Independent NDCG verification failed (mode={mode!r}, k={k!r}): "
            f"max_abs_diff={max_diff:.3e} >= tol={tol:.1e} at feed {worst} "
            f"(vec={vec[worst]:.12f}, scalar={scalar[worst]:.12f})"
        )
    return max_diff


def ndcg_full_and_topk(
    y: np.ndarray,
    scores: np.ndarray,
    c_off: np.ndarray,
    feed_mask: Optional[np.ndarray] = None,
    *,
    ctx: Optional[FeedMetricContext] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute pessimistic & midpoint NDCG@all plus pessimistic NDCG@{1,3,10,30} and tie count.

    Performs only two global sorts (pessimistic & optimistic) and reuses the
    pessimistic ranking across all top-k cutoffs.

    Returns:
        ``(nd_pess, nd_mid, nd1, nd3, nd10, nd30, pties)`` sliced to ``feed_mask`` if provided.
    """
    c = _prepare_context(y, c_off, ctx)
    sf = _validate_scores(scores, c.n_rows)
    n_feeds = c.n_feeds
    if feed_mask is not None:
        mask = np.asarray(feed_mask, dtype=bool)
        if mask.shape != (n_feeds,):
            raise ValueError(f"feed_mask shape {mask.shape} != ({n_feeds},)")
    else:
        mask = None

    if n_feeds == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty, empty, empty, 0
    if c.n_rows == 0:
        ones = np.ones(int(mask.sum()) if mask is not None else n_feeds, dtype=np.float64)
        return ones, ones.copy(), ones.copy(), ones.copy(), ones.copy(), ones.copy(), 0

    n_pos = c.pos_per_feed
    has_pos = n_pos > 0
    w_all = c.disc[c.rank_in_feed]
    denom_all = c.cdisc[n_pos]
    safe_all = np.where(denom_all > 0.0, denom_all, 1.0)

    order_p = np.lexsort((c.y, -sf, c.feed_of_row))
    order_o = np.lexsort((-c.y, -sf, c.feed_of_row))
    yp = c.y[order_p]
    yo = c.y[order_o]

    dcg_p = np.bincount(c.feed_of_row, weights=yp * w_all, minlength=n_feeds)
    dcg_o = np.bincount(c.feed_of_row, weights=yo * w_all, minlength=n_feeds)
    nd_pess = np.where(has_pos, dcg_p / safe_all, 1.0)
    nd_opt = np.where(has_pos, dcg_o / safe_all, 1.0)
    nd_mid = 0.5 * (nd_pess + nd_opt)

    def _topk(k_int: int) -> np.ndarray:
        wk = np.where(c.rank_in_feed < k_int, w_all, 0.0)
        dk = np.bincount(c.feed_of_row, weights=yp * wk, minlength=n_feeds)
        dn = c.cdisc[np.minimum(n_pos, k_int)]
        safe_dn = np.where(dn > 0.0, dn, 1.0)
        return np.where(has_pos, dk / safe_dn, 1.0)

    nd1 = _topk(1)
    nd3 = _topk(3)
    nd10 = _topk(10)
    nd30 = _topk(30)

    if mask is not None:
        nd_pess = nd_pess[mask]
        nd_opt_sel = nd_opt[mask]
        nd_mid = nd_mid[mask]
        nd1 = nd1[mask]
        nd3 = nd3[mask]
        nd10 = nd10[mask]
        nd30 = nd30[mask]
    else:
        nd_opt_sel = nd_opt

    pties = int(np.sum(nd_opt_sel > nd_pess + 1e-12))
    return nd_pess, nd_mid, nd1, nd3, nd10, nd30, pties


def fit_cal_nll(
    scores: np.ndarray,
    y: np.ndarray,
    c_off: np.ndarray,
    feed_mask: Optional[np.ndarray] = None,
    *,
    bounds: Tuple[float, float] = (0.05, 10.0),
    ctx: Optional[FeedMetricContext] = None,
) -> Tuple[float, float]:
    """Fit scalar inverse temperature ``invT`` minimizing feed-equal listwise softmax CE.

    Matches ``eval_flagship_4regimes.py::fit_cal_nll`` using vectorized ``reduceat``.

    Returns:
        ``(invT, cal_nll)``
    """
    c = _prepare_context(y, c_off, ctx)
    sf = _validate_scores(scores, c.n_rows)
    n_feeds = c.n_feeds
    if n_feeds == 0 or c.n_rows == 0:
        return 1.0, 0.0

    if feed_mask is not None:
        sel = np.asarray(feed_mask, dtype=bool)
        if sel.shape != (n_feeds,):
            raise ValueError(f"feed_mask shape {sel.shape} != ({n_feeds},)")
    else:
        sel = np.ones(n_feeds, dtype=bool)

    active = sel & (c.pos_per_feed > 0)
    if not active.any():
        return 1.0, 0.0

    if active.all():
        s_sub = sf
        y_sub = c.y
        sub_m = c.M
        starts = c.c_off[:-1]
        k_sub = c.pos_per_feed.astype(np.float64)
    else:
        row_mask = active[c.feed_of_row]
        s_sub = sf[row_mask]
        y_sub = c.y[row_mask]
        sub_m = c.M[active]
        starts = np.empty(len(sub_m), dtype=np.int64)
        starts[0] = 0
        if len(sub_m) > 1:
            np.cumsum(sub_m[:-1], out=starts[1:])
        k_sub = c.pos_per_feed[active].astype(np.float64)

    def _obj(inv_t: float) -> float:
        z = float(inv_t) * s_sub
        zm = np.maximum.reduceat(z, starts)
        ez = np.exp(z - np.repeat(zm, sub_m))
        lse = zm + np.log(np.add.reduceat(ez, starts))
        pos_mean = np.add.reduceat(y_sub * z, starts) / k_sub
        return float(np.mean(lse - pos_mean))

    res = minimize_scalar(_obj, bounds=bounds, method="bounded", options={"xatol": 1e-4})
    return float(res.x), float(res.fun)


def paired_delta_stats(nd_a: np.ndarray, nd_b: np.ndarray) -> Dict[str, float]:
    """Compute paired per-feed NDCG difference statistics (``a - b``) in ``1u = 1e-5`` units."""
    a = np.asarray(nd_a, dtype=np.float64)
    b = np.asarray(nd_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError(f"nd_a {a.shape} and nd_b {b.shape} must be non-empty matching 1D arrays")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("paired_delta_stats inputs must be finite")

    diff_u = (a - b) * 1e5
    n = int(diff_u.size)
    u = float(diff_u.mean())
    if n > 1:
        se = float(diff_u.std(ddof=1) / math.sqrt(n))
    else:
        se = 0.0
    if se > 0.0:
        z = float(u / se)
    elif u == 0.0:
        z = 0.0
    else:
        z = math.copysign(math.inf, u)
    return {
        "u": u,
        "se": se,
        "z": z,
        "ci95_lo": float(u - _Z95 * se),
        "ci95_hi": float(u + _Z95 * se),
        "n": float(n),
    }


def psi_ks_1d(ref: np.ndarray, cand: np.ndarray, *, n_bins: int = 10) -> Dict[str, float]:
    """Compute 1D Population Stability Index (decile-binned) and two-sample KS statistic."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    va = np.asarray(ref, dtype=np.float64).ravel()
    vb = np.asarray(cand, dtype=np.float64).ravel()
    va = va[np.isfinite(va)]
    vb = vb[np.isfinite(vb)]
    if va.size == 0 or vb.size == 0:
        return {
            "psi": float("nan"),
            "ks": float("nan"),
            "ks_pvalue": float("nan"),
            "n_ref": float(va.size),
            "n_cand": float(vb.size),
        }

    qs = np.unique(np.quantile(va, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(qs) <= 2:
        psi = 0.0
    else:
        qs[0] -= 1e-9
        qs[-1] += 1e-9
        p = np.clip(np.histogram(va, qs)[0] / float(va.size), 1e-6, 1.0)
        q = np.clip(np.histogram(vb, qs)[0] / float(vb.size), 1e-6, 1.0)
        psi = float(np.sum((p - q) * np.log(p / q)))

    ks_res = ks_2samp(va, vb)
    return {
        "psi": psi,
        "ks": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
        "n_ref": float(va.size),
        "n_cand": float(vb.size),
    }


def summarize_predictions(
    scores: np.ndarray,
    ctx: FeedMetricContext,
    *,
    regime: str = "G",
    verify: bool = False,
) -> Dict[str, Any]:
    """Compute standardized validation metrics, calibration NLL, logit tail audit, and slices."""
    sf = _validate_scores(scores, ctx.n_rows)
    if sf.size > 0:
        qs = np.quantile(sf, [0.0, 0.0001, 0.01, 0.5, 0.99, 0.9999, 1.0])
        spike_warn = bool((qs[0] < -12.0) or (qs[-1] > 12.0))
        logits_q = [float(x) for x in qs]
    else:
        spike_warn = False
        logits_q = [float("nan")] * 7

    cmask = ctx.clean_mask
    nd_p, nd_m, nd1, nd3, nd10, nd30, pties = ndcg_full_and_topk(
        ctx.y, sf, ctx.c_off, cmask, ctx=ctx
    )
    if verify:
        nd_all_vec = ndcg_per_feed(ctx.y, sf, ctx.c_off, mode="pessimistic", ctx=ctx)
        verify_ndcg_independent(ctx.y, sf, ctx.c_off, nd_all_vec, mode="pessimistic")
        ndcg_all = float(nd_all_vec.mean()) if nd_all_vec.size > 0 else float("nan")
    elif cmask is not None and not cmask.all():
        nd_all_vec = ndcg_per_feed(ctx.y, sf, ctx.c_off, mode="pessimistic", ctx=ctx)
        ndcg_all = float(nd_all_vec.mean()) if nd_all_vec.size > 0 else float("nan")
    else:
        ndcg_all = float(nd_p.mean()) if nd_p.size > 0 else float("nan")

    inv_t, cal_nll = fit_cal_nll(sf, ctx.y, ctx.c_off, cmask, ctx=ctx)

    slices: Dict[str, float] = {}
    if nd_p.size > 0:
        ms_c = ctx.M[cmask] if cmask is not None else ctx.M
        if ctx.day is not None:
            ds_c = ctx.day[cmask] if cmask is not None else ctx.day
            for sname, sm in (("d0", ds_c == 0), ("d2", ds_c >= 2)):
                if sm.any():
                    slices[sname] = float(nd_p[sm].mean())
        for sname, sm in (
            ("M<10", ms_c < 10),
            ("M10-49", (ms_c >= 10) & (ms_c < 50)),
            ("M50-149", (ms_c >= 50) & (ms_c < 150)),
            ("M150+", ms_c >= 150),
        ):
            if sm.any():
                slices[sname] = float(nd_p[sm].mean())
        if ctx.H is not None:
            hs_c = ctx.H[cmask] if cmask is not None else ctx.H
            sm_h0 = hs_c == 0
            if sm_h0.any():
                slices["H==0"] = float(nd_p[sm_h0].mean())

    return {
        "regime": str(regime),
        "n_feeds": ctx.n_feeds,
        "n_clean": ctx.n_clean,
        "n_rows": ctx.n_rows,
        "ndcg_all": ndcg_all,
        "ndcg_pess": float(nd_p.mean()) if nd_p.size > 0 else float("nan"),
        "ndcg_mid": float(nd_m.mean()) if nd_m.size > 0 else float("nan"),
        "ndcg1": float(nd1.mean()) if nd1.size > 0 else float("nan"),
        "ndcg3": float(nd3.mean()) if nd3.size > 0 else float("nan"),
        "ndcg10": float(nd10.mean()) if nd10.size > 0 else float("nan"),
        "ndcg30": float(nd30.mean()) if nd30.size > 0 else float("nan"),
        "pties": int(pties),
        "invT": float(inv_t),
        "calNLL": float(cal_nll),
        "logits_q": logits_q,
        "spike_warn": spike_warn,
        "slices": slices,
    }


__all__ = [
    "FeedMetricContext",
    "ndcg_per_feed",
    "verify_ndcg_independent",
    "ndcg_full_and_topk",
    "fit_cal_nll",
    "paired_delta_stats",
    "psi_ks_1d",
    "summarize_predictions",
]
