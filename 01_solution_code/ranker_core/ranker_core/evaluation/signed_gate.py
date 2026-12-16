"""Signed directional decomposition, tightened promotion gate, swap audit, and cross-day checks.

Implements the audited directional gate:
  - ``+a = NDCG(base + a * delta) - NDCG(base)``
  - ``-a = NDCG(base - a * delta) - NDCG(base)``
  - ``A  = (+a - -a) / 2``  (directional signal attributable to delta's sign)
  - ``S  = (+a + -a) / 2``  (sign-independent artifact; does NOT count toward promotion)

Tightened promotion rules (from ``GateConfig``):
  1. ``A >= min_A_se * SE`` (default ``2.0``) AND ``gain(-a) < 0`` in ``gate_regime`` (``G``).
  2. ``gain(+a) >= min_plus_se * SE`` (default ``1.0``) in ``gate_regime``.
  3. ``A >= 0`` AND ``gain(+a) >= 0`` in every required private-like regime
     (e.g., ``PrealOLD`` / ``PrealGAP``, ``P``).
  4. When ``require_both_days_pos=True``: BOTH ``d0`` and ``d2`` gains strictly ``> 0``
     in every checked regime!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.config import GateConfig
from ..core.metrics import FeedMetricContext, ndcg_per_feed, paired_delta_stats

_U = 1e5
_Z95 = 1.959963984540054


def _stat_from_diff_vec(diff: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Paired feed-level statistics on ``diff[mask]`` reported in ``1u = 1e-5`` units."""
    vals = np.asarray(diff[mask], dtype=np.float64)
    n = int(vals.size)
    if n == 0:
        return {
            "u": 0.0,
            "se": 0.0,
            "z": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "n": 0.0,
        }
    diff_u = vals * _U
    u = float(diff_u.mean())
    se = float(diff_u.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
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


def _resolve_day_masks(ctx: FeedMetricContext) -> Dict[str, np.ndarray]:
    """Return ``{"d0": mask_d0, "d2": mask_d2}`` restricted to clean feeds."""
    clean = (
        np.asarray(ctx.clean_mask, dtype=bool)
        if ctx.clean_mask is not None
        else np.ones(ctx.n_feeds, dtype=bool)
    )
    if ctx.day is None or ctx.n_feeds == 0:
        return {}
    day = np.asarray(ctx.day, dtype=np.int64)
    clean_days = day[clean]
    if clean_days.size == 0:
        return {}
    if int(clean_days.max()) >= 2:
        # Canonical Avito val layout: 22.09 (day=0) and 24.09 (day=2).
        d0 = clean & (day <= 1)
        d2 = clean & (day >= 2)
    elif int(clean_days.max()) == 1 and int(clean_days.min()) == 0:
        # Two consecutive days (e.g. synthetic 2-day workspace with day in {0, 1}).
        d0 = clean & (day == 0)
        d2 = clean & (day == 1)
    else:
        # Single-day validation split: d2 is explicitly empty so both-days gate catches it.
        d0 = clean.copy()
        d2 = np.zeros(ctx.n_feeds, dtype=bool)
    return {"d0": d0, "d2": d2}


def _top1_indices(scores: np.ndarray, ctx: FeedMetricContext) -> np.ndarray:
    """Return per-feed top-1 row index (deterministic tie-break by earliest row)."""
    if ctx.n_feeds == 0 or ctx.n_rows == 0:
        return np.empty(0, dtype=np.int64)
    order = np.lexsort((-scores, ctx.feed_of_row))
    return order[ctx.c_off[:-1]]


def _within_feed_permute(
    delta: np.ndarray,
    ctx: FeedMetricContext,
    rng: np.random.Generator,
) -> np.ndarray:
    """Independently permute ``delta`` entries within each feed."""
    if ctx.n_rows == 0:
        return delta.copy()
    keys = rng.random(ctx.n_rows)
    perm = np.lexsort((keys, ctx.feed_of_row))
    return delta[perm]


@dataclass
class SignedTestResult:
    """Signed directional decomposition result for a single evaluation regime."""

    regime: str
    dose: float
    n_clean: int
    plus: Dict[str, float]
    minus: Dict[str, float]
    A: Dict[str, float]
    S: Dict[str, float]
    days: Dict[str, Dict[str, Dict[str, float]]] = field(default_factory=dict)
    top1_flip_pct: float = 0.0
    null_control: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regime": self.regime,
            "dose": self.dose,
            "n_clean": self.n_clean,
            "plus": dict(self.plus),
            "minus": dict(self.minus),
            "A": dict(self.A),
            "S": dict(self.S),
            "days": {
                dname: {k: dict(v) for k, v in dparts.items()}
                for dname, dparts in self.days.items()
            },
            "top1_flip_pct": self.top1_flip_pct,
            "null_control": dict(self.null_control) if self.null_control is not None else None,
        }


@dataclass
class PromotionVerdict:
    """Structured verdict emitted by ``SignedPromotionGate``."""

    passed: bool
    status: str  # "PASS", "FAIL", or "INCOMPLETE"
    reasons: List[str]
    gate_regime: str
    private_regimes: Tuple[str, ...]
    dose: float
    results: Dict[str, SignedTestResult] = field(default_factory=dict)
    member_swap_audit: Optional[Dict[str, Any]] = None
    cross_day_check: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "status": self.status,
            "reasons": list(self.reasons),
            "gate_regime": self.gate_regime,
            "private_regimes": list(self.private_regimes),
            "dose": self.dose,
            "results": {r: res.to_dict() for r, res in self.results.items()},
            "member_swap_audit": self.member_swap_audit,
            "cross_day_check": self.cross_day_check,
        }


class SignedPromotionGate:
    """Tightened signed directional promotion gate across public-like & private-like regimes."""

    def __init__(self, cfg: Optional[GateConfig] = None) -> None:
        self.cfg: GateConfig = cfg if cfg is not None else GateConfig()

    def signed_test(
        self,
        ctx: FeedMetricContext,
        base_scores: np.ndarray,
        delta_scores: np.ndarray,
        *,
        regime: str = "G",
        a: float = 1.0,
        anon_mask: Optional[np.ndarray] = None,
        n_perm: int = 0,
        seed: int = 0,
    ) -> SignedTestResult:
        """Run exact signed decomposition ``(+a, -a, A, S)`` on one regime.

        Args:
            ctx: Precomputed ``FeedMetricContext`` for the validation split.
            base_scores: 1D baseline prediction scores of length ``ctx.n_rows``.
            delta_scores: 1D additive delta scores of length ``ctx.n_rows``.
            regime: Regime name label (e.g. ``"G"``, ``"P"``, ``"PrealOLD"``).
            a: Additive dose scalar (``base +/- a * delta``).
            anon_mask: Optional boolean feed-level (len ``n_feeds``) or row-level
                (len ``n_rows``) mask where ``delta`` is zeroed out.
            n_perm: Number of within-feed permutation null iterations (0 disables).
            seed: RNG seed for ``null_control`` permutations.
        """
        base = np.asarray(base_scores, dtype=np.float64).ravel()
        delta = np.asarray(delta_scores, dtype=np.float64).ravel().copy()
        if base.shape != (ctx.n_rows,) or delta.shape != (ctx.n_rows,):
            raise ValueError(
                f"Score length mismatch for regime {regime!r}: "
                f"base={base.shape}, delta={delta.shape}, expected=({ctx.n_rows},)"
            )
        if not (np.isfinite(base).all() and np.isfinite(delta).all()):
            raise ValueError(f"Non-finite values in base or delta for regime {regime!r}")

        if anon_mask is not None:
            am = np.asarray(anon_mask, dtype=bool)
            if am.shape == (ctx.n_feeds,):
                delta[am[ctx.feed_of_row]] = 0.0
            elif am.shape == (ctx.n_rows,):
                delta[am] = 0.0
            else:
                raise ValueError(
                    f"anon_mask shape {am.shape} matches neither n_feeds={ctx.n_feeds} "
                    f"nor n_rows={ctx.n_rows}"
                )

        clean = (
            np.asarray(ctx.clean_mask, dtype=bool)
            if ctx.clean_mask is not None
            else np.ones(ctx.n_feeds, dtype=bool)
        )
        n_clean = int(clean.sum())

        nd0 = ndcg_per_feed(ctx.y, base, ctx.c_off, mode="pessimistic", ctx=ctx)
        s_plus = base + float(a) * delta
        s_minus = base - float(a) * delta
        nd_plus = ndcg_per_feed(ctx.y, s_plus, ctx.c_off, mode="pessimistic", ctx=ctx)
        nd_minus = ndcg_per_feed(ctx.y, s_minus, ctx.c_off, mode="pessimistic", ctx=ctx)

        plus_vec = nd_plus - nd0
        minus_vec = nd_minus - nd0
        a_vec = 0.5 * (plus_vec - minus_vec)
        s_vec = 0.5 * (plus_vec + minus_vec)

        plus_stat = _stat_from_diff_vec(plus_vec, clean)
        minus_stat = _stat_from_diff_vec(minus_vec, clean)
        a_stat = _stat_from_diff_vec(a_vec, clean)
        s_stat = _stat_from_diff_vec(s_vec, clean)

        day_masks = _resolve_day_masks(ctx)
        days_out: Dict[str, Dict[str, Dict[str, float]]] = {}
        for dname, dmask in day_masks.items():
            days_out[dname] = {
                "+a": _stat_from_diff_vec(plus_vec, dmask),
                "-a": _stat_from_diff_vec(minus_vec, dmask),
                "A": _stat_from_diff_vec(a_vec, dmask),
                "S": _stat_from_diff_vec(s_vec, dmask),
            }

        if n_clean > 0:
            top0 = _top1_indices(base, ctx)
            top1 = _top1_indices(s_plus, ctx)
            top1_flip_pct = float(100.0 * np.mean(top1[clean] != top0[clean]))
        else:
            top1_flip_pct = 0.0

        null_out: Optional[Dict[str, Any]] = None
        if n_perm > 0:
            rng = np.random.default_rng(seed)
            null_u = np.empty(n_perm, dtype=np.float64)
            for p_idx in range(n_perm):
                d_perm = _within_feed_permute(delta, ctx, rng)
                nd_p = ndcg_per_feed(
                    ctx.y, base + float(a) * d_perm, ctx.c_off, mode="pessimistic", ctx=ctx
                )
                null_u[p_idx] = float(((nd_p - nd0)[clean].mean()) * _U) if n_clean > 0 else 0.0
            real_u = plus_stat["u"]
            p_val = float((1 + int(np.sum(null_u >= real_u))) / float(n_perm + 1))
            null_out = {
                "n_perm": int(n_perm),
                "seed": int(seed),
                "real_u": float(real_u),
                "null_mean_u": float(null_u.mean()),
                "null_sd_u": float(null_u.std(ddof=1)) if n_perm > 1 else 0.0,
                "q95_u": float(np.quantile(null_u, 0.95)),
                "q99_u": float(np.quantile(null_u, 0.99)),
                "p_value": p_val,
            }

        return SignedTestResult(
            regime=str(regime),
            dose=float(a),
            n_clean=n_clean,
            plus=plus_stat,
            minus=minus_stat,
            A=a_stat,
            S=s_stat,
            days=days_out,
            top1_flip_pct=top1_flip_pct,
            null_control=null_out,
        )

    def evaluate(
        self,
        ctx: FeedMetricContext,
        base_by_regime: Mapping[str, np.ndarray],
        cand_or_delta_by_regime: Mapping[str, np.ndarray],
        *,
        is_delta: bool = False,
        a: float = 1.0,
        anon_mask: Optional[np.ndarray] = None,
        n_perm: int = 0,
        seed: int = 0,
        private_regimes: Optional[Sequence[str]] = None,
    ) -> PromotionVerdict:
        """Evaluate tightened 4-rule promotion gate across all supplied regimes.

        Args:
            ctx: Validation ``FeedMetricContext``.
            base_by_regime: Mapping ``{regime: base_scores}``.
            cand_or_delta_by_regime: Mapping ``{regime: candidate_scores}`` (default)
                or ``{regime: delta_scores}`` when ``is_delta=True``.
            is_delta: If False, computes ``delta = cand - base`` per regime.
            a: Additive dose scalar (default ``1.0`` for full swap / candidate replacement).
            anon_mask: Optional anonymous feed/row mask zeroing delta.
            n_perm: Optional permutation count for within-feed null control.
            seed: RNG seed for null control.
            private_regimes: Optional override for required private-like regimes;
                defaults to ``self.cfg.private_regimes``.
        """
        gate_reg = self.cfg.gate_regime
        req_priv = tuple(
            private_regimes if private_regimes is not None else self.cfg.private_regimes
        )

        base_keys = set(base_by_regime.keys())
        cand_keys = set(cand_or_delta_by_regime.keys())
        if base_keys != cand_keys:
            raise ValueError(
                f"Regime key mismatch between base ({sorted(base_keys)}) "
                f"and candidate/delta ({sorted(cand_keys)})"
            )

        results: Dict[str, SignedTestResult] = {}
        for idx, reg in enumerate(base_by_regime.keys()):
            base_arr = np.asarray(base_by_regime[reg], dtype=np.float64).ravel()
            other_arr = np.asarray(cand_or_delta_by_regime[reg], dtype=np.float64).ravel()
            delta_arr = other_arr if is_delta else (other_arr - base_arr)
            results[reg] = self.signed_test(
                ctx,
                base_arr,
                delta_arr,
                regime=reg,
                a=a,
                anon_mask=anon_mask,
                n_perm=n_perm,
                seed=seed + idx,
            )

        reasons: List[str] = []
        incomplete = False

        if gate_reg not in results:
            incomplete = True
            reasons.append(f"Missing required gate_regime={gate_reg!r}")

        if not req_priv:
            incomplete = True
            reasons.append("No required private_regimes configured (verdict INCOMPLETE)")
        else:
            missing_priv = [r for r in req_priv if r not in results]
            if missing_priv:
                incomplete = True
                reasons.append(f"Missing required private_regimes={missing_priv}")

        checked_regimes: List[str] = []
        if gate_reg in results:
            checked_regimes.append(gate_reg)
            gres = results[gate_reg]
            # Rule 1: A >= min_A_se * SE AND gain(-a) < 0 in gate_regime
            min_a_u = self.cfg.min_A_se * gres.A["se"]
            if not (gres.A["u"] > 0.0 and gres.A["u"] >= min_a_u):
                reasons.append(
                    f"[Rule 1] {gate_reg}: A={gres.A['u']:+.2f}u (SE={gres.A['se']:.2f}u, "
                    f"z={gres.A['z']:+.2f}) < {self.cfg.min_A_se:.2f}*SE ({min_a_u:.2f}u)"
                )
            if not (gres.minus["u"] < 0.0):
                reasons.append(
                    f"[Rule 1] {gate_reg}: gain(-a)={gres.minus['u']:+.2f}u must be < 0"
                )

            # Rule 2: gain(+a) >= min_plus_se * SE in gate_regime
            min_plus_u = self.cfg.min_plus_se * gres.plus["se"]
            if not (gres.plus["u"] > 0.0 and gres.plus["u"] >= min_plus_u):
                reasons.append(
                    f"[Rule 2] {gate_reg}: gain(+a)={gres.plus['u']:+.2f}u "
                    f"(SE={gres.plus['se']:.2f}u, z={gres.plus['z']:+.2f}) "
                    f"< {self.cfg.min_plus_se:.2f}*SE ({min_plus_u:.2f}u)"
                )

        # Rule 3: A >= 0 AND gain(+a) >= 0 (and not statistically positive gain(-a)) in private regimes
        for preg in req_priv:
            if preg not in results:
                continue
            if preg not in checked_regimes:
                checked_regimes.append(preg)
            pres = results[preg]
            if pres.A["u"] < 0.0:
                reasons.append(
                    f"[Rule 3] {preg}: directional A={pres.A['u']:+.2f}u < 0"
                )
            if pres.plus["u"] < 0.0:
                reasons.append(
                    f"[Rule 3] {preg}: gain(+a)={pres.plus['u']:+.2f}u < 0"
                )
            if pres.minus["u"] > 0.0 and pres.minus["z"] >= 1.0:
                reasons.append(
                    f"[Rule 3] {preg}: statistically positive gain(-a)={pres.minus['u']:+.2f}u "
                    f"(z={pres.minus['z']:+.2f} >= 1.0 -> symmetric artifact S={pres.S['u']:+.2f}u)"
                )

        # Rule 4: require_both_days_pos -> BOTH d0 and d2 strictly > 0 in every checked regime
        if self.cfg.require_both_days_pos:
            for reg in checked_regimes:
                rres = results[reg]
                if "d0" not in rres.days or "d2" not in rres.days:
                    reasons.append(
                        f"[Rule 4] {reg}: day breakdown unavailable (requires d0 and d2)"
                    )
                    continue
                d0_stat = rres.days["d0"]["+a"]
                d2_stat = rres.days["d2"]["+a"]
                if d0_stat["n"] <= 0 or d2_stat["n"] <= 0:
                    reasons.append(
                        f"[Rule 4] {reg}: empty half-day slice "
                        f"(d0 n={int(d0_stat['n'])}, d2 n={int(d2_stat['n'])})"
                    )
                    continue
                if not (d0_stat["u"] > 0.0 and d2_stat["u"] > 0.0):
                    reasons.append(
                        f"[Rule 4] {reg}: both-days positive failed "
                        f"(d0={d0_stat['u']:+.2f}u, d2={d2_stat['u']:+.2f}u; both must be > 0)"
                    )

        if incomplete:
            status = "INCOMPLETE"
            passed = False
        elif not reasons:
            status = "PASS"
            passed = True
        else:
            status = "FAIL"
            passed = False

        return PromotionVerdict(
            passed=passed,
            status=status,
            reasons=reasons,
            gate_regime=gate_reg,
            private_regimes=req_priv,
            dose=float(a),
            results=results,
        )


def audit_member_swaps(
    member_deltas: Mapping[str, Any],
    max_g_drop_u: float = 20.0,
) -> Dict[str, Any]:
    """Audit 100% member replacement deltas and flag drops worse than ``max_g_drop_u`` on ``val_G``.

    Args:
        member_deltas: Mapping ``{member_name: delta_u_or_dict}`` where values are either
            a numeric delta in ``u`` on ``val_G`` or a mapping containing one of
            ``"val_G"``, ``"G"``, ``"g_delta_u"``, or ``"u"``.
        max_g_drop_u: Maximum permitted drop in ``u`` (positive threshold; a drop of
            ``-25.0u`` exceeds ``max_g_drop_u=20.0``).

    Returns:
        Structured audit summary with ``passed``, ``flagged``, ``members``,
        ``worst_member``, and ``worst_delta_u``.
    """
    if max_g_drop_u < 0.0:
        raise ValueError(f"max_g_drop_u must be >= 0, got {max_g_drop_u}")

    members_out: Dict[str, Dict[str, Any]] = {}
    flagged: List[Dict[str, Any]] = []
    worst_member: Optional[str] = None
    worst_delta_u: Optional[float] = None

    for name, raw in member_deltas.items():
        if isinstance(raw, Mapping):
            val = None
            for key in ("val_G", "G", "g_delta_u", "u"):
                if key in raw:
                    val = raw[key]
                    break
            if val is None:
                raise ValueError(
                    f"member_deltas[{name!r}] dict missing val_G/G/g_delta_u/u key: {sorted(raw)}"
                )
            delta_u = float(val)
        else:
            delta_u = float(raw)

        if not math.isfinite(delta_u):
            raise ValueError(f"Non-finite delta_u for member {name!r}: {delta_u}")

        is_flagged = delta_u < -float(max_g_drop_u)
        rec = {
            "member": str(name),
            "val_G_delta_u": delta_u,
            "flagged": is_flagged,
        }
        members_out[str(name)] = rec
        if is_flagged:
            flagged.append(rec)
        if worst_delta_u is None or delta_u < worst_delta_u:
            worst_delta_u = delta_u
            worst_member = str(name)

    return {
        "passed": len(flagged) == 0,
        "max_g_drop_u": float(max_g_drop_u),
        "n_members": len(members_out),
        "n_flagged": len(flagged),
        "flagged": flagged,
        "members": members_out,
        "worst_member": worst_member,
        "worst_delta_u": worst_delta_u,
    }


def _resolve_selected_scores(
    selection: Any,
    candidate_scores_dict: Mapping[str, np.ndarray],
    n_rows: int,
) -> Tuple[str, np.ndarray]:
    """Interpret the output of ``select_fn`` as ``(label, score_vector)``."""
    if isinstance(selection, str):
        if selection not in candidate_scores_dict:
            raise KeyError(
                f"select_fn returned unknown candidate key {selection!r}; "
                f"available={sorted(candidate_scores_dict)}"
            )
        return selection, np.asarray(candidate_scores_dict[selection], dtype=np.float64).ravel()

    if isinstance(selection, tuple) and len(selection) == 2:
        label, payload = selection
        if isinstance(payload, np.ndarray):
            arr = np.asarray(payload, dtype=np.float64).ravel()
            if arr.shape != (n_rows,):
                raise ValueError(f"select_fn score array shape {arr.shape} != ({n_rows},)")
            return str(label), arr
        if isinstance(payload, Mapping):
            _, arr = _resolve_selected_scores(payload, candidate_scores_dict, n_rows)
            return str(label), arr

    if isinstance(selection, Mapping):
        blended = np.zeros(n_rows, dtype=np.float64)
        for k, w in selection.items():
            if k not in candidate_scores_dict:
                raise KeyError(f"Unknown candidate key {k!r} in weight mapping from select_fn")
            blended += float(w) * np.asarray(candidate_scores_dict[k], dtype=np.float64).ravel()
        desc = ",".join(f"{k}:{float(w):.4g}" for k, w in selection.items())
        return desc, blended

    arr = np.asarray(selection, dtype=np.float64).ravel()
    if arr.shape == (n_rows,):
        return "custom_scores", arr

    raise TypeError(
        "select_fn must return a candidate key (str), a 1D score array, a weight dict, "
        f"or (label, scores_or_weights); got {type(selection).__name__}"
    )


def cross_day_selection_check(
    ctx: FeedMetricContext,
    base_scores: np.ndarray,
    candidate_scores_dict: Mapping[str, np.ndarray],
    select_fn: Callable[
        [FeedMetricContext, np.ndarray, Mapping[str, np.ndarray], np.ndarray], Any
    ],
) -> Dict[str, Any]:
    """Fit model/recipe selection strictly on ``d0`` -> eval ``d2`` and vice versa.

    Eliminates in-sample best-of-N selection bias by reporting the pooled out-of-day
    paired NDCG gain across clean feeds.

    Args:
        ctx: Validation ``FeedMetricContext`` with ``day`` populated.
        base_scores: 1D baseline scores of length ``ctx.n_rows``.
        candidate_scores_dict: Mapping ``{candidate_name: 1D scores}``.
        select_fn: Callable ``(ctx, base_scores, candidate_scores_dict, fit_feed_mask)``
            returning a chosen candidate key, weight dict, score vector, or ``(label, scores)``.

    Returns:
        Dictionary containing ``d0_fit_eval_d2``, ``d2_fit_eval_d0``, ``pooled_ood``,
        and ``both_days_pos``.
    """
    if not candidate_scores_dict:
        raise ValueError("candidate_scores_dict must be non-empty")

    base = np.asarray(base_scores, dtype=np.float64).ravel()
    if base.shape != (ctx.n_rows,):
        raise ValueError(f"base_scores shape {base.shape} != ({ctx.n_rows},)")

    day_masks = _resolve_day_masks(ctx)
    if "d0" not in day_masks or "d2" not in day_masks:
        raise ValueError("cross_day_selection_check requires ctx.day with both d0 and d2")
    mask_d0 = day_masks["d0"]
    mask_d2 = day_masks["d2"]
    if int(mask_d0.sum()) == 0 or int(mask_d2.sum()) == 0:
        raise ValueError(
            f"Both d0 (n={int(mask_d0.sum())}) and d2 (n={int(mask_d2.sum())}) "
            "must be non-empty for cross_day_selection_check"
        )

    nd_base = ndcg_per_feed(ctx.y, base, ctx.c_off, mode="pessimistic", ctx=ctx)

    # Fold A: fit strictly on d0, evaluate strictly on d2
    sel_d0 = select_fn(ctx, base, candidate_scores_dict, mask_d0.copy())
    label_d0, scores_from_d0 = _resolve_selected_scores(sel_d0, candidate_scores_dict, ctx.n_rows)
    nd_from_d0 = ndcg_per_feed(ctx.y, scores_from_d0, ctx.c_off, mode="pessimistic", ctx=ctx)
    eval_d2_stats = paired_delta_stats(nd_from_d0[mask_d2], nd_base[mask_d2])

    # Fold B: fit strictly on d2, evaluate strictly on d0
    sel_d2 = select_fn(ctx, base, candidate_scores_dict, mask_d2.copy())
    label_d2, scores_from_d2 = _resolve_selected_scores(sel_d2, candidate_scores_dict, ctx.n_rows)
    nd_from_d2 = ndcg_per_feed(ctx.y, scores_from_d2, ctx.c_off, mode="pessimistic", ctx=ctx)
    eval_d0_stats = paired_delta_stats(nd_from_d2[mask_d0], nd_base[mask_d0])

    # Pool out-of-day evaluations across both halves
    pooled_mask = mask_d0 | mask_d2
    nd_ood = np.empty_like(nd_base)
    nd_ood[mask_d2] = nd_from_d0[mask_d2]
    nd_ood[mask_d0] = nd_from_d2[mask_d0]
    pooled_stats = paired_delta_stats(nd_ood[pooled_mask], nd_base[pooled_mask])

    return {
        "d0_fit_eval_d2": {
            "selected": label_d0,
            **eval_d2_stats,
        },
        "d2_fit_eval_d0": {
            "selected": label_d2,
            **eval_d0_stats,
        },
        "pooled_ood": pooled_stats,
        "both_days_pos": bool(eval_d2_stats["u"] > 0.0 and eval_d0_stats["u"] > 0.0),
    }


__all__ = [
    "SignedTestResult",
    "PromotionVerdict",
    "SignedPromotionGate",
    "audit_member_swaps",
    "cross_day_selection_check",
]
