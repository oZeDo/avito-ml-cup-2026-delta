"""Core enums, exceptions, and contract constants for ``ranker_core``.

All feature-block dimensions, drop lists, SHA-16 fingerprints, feed counts, and
validation constants match the audited production codebase (``src/nn3_data.py``,
``runner_v2/specs.py``, ``flagship_unified_v1.py``, and
``patch_hivaze_transplants_v1.py``).
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet, Literal, Sequence, Tuple


class SplitName(str, Enum):
    """Canonical dataset split identifiers."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class RegimeName(str, Enum):
    """Canonical evaluation and feature-freshness regime identifiers."""

    L = "L"
    G = "G"
    P = "P"
    PREAL_OLD = "PrealOLD"
    PREAL_GAP = "PrealGAP"
    TEST = "test"


SplitLiteral = Literal["train", "val", "test"]
RegimeLiteral = Literal["L", "G", "P", "PrealOLD", "PrealGAP", "test"]

VALID_SPLITS: Tuple[str, ...] = tuple(s.value for s in SplitName)
VALID_REGIMES: Tuple[str, ...] = tuple(r.value for r in RegimeName)


class ContractViolationError(RuntimeError):
    """Raised when a declarative training, data, or runtime contract is violated."""


class SchemaError(ValueError):
    """Raised when a configuration or manifest fails structural schema checks."""


class LeakageDetectedError(ContractViolationError):
    """Raised when cross-fold or future-information leakage is detected."""


class GateBlockedError(RuntimeError):
    """Raised when a candidate fails a promotion or submission gate."""


# Base strictly causal feature blocks (after CAUS_DROP_DEFAULT = 117 dims).
BASE_CORE_BLOCKS: Tuple[str, ...] = ("uk_c", "oc_c", "fs_c", "tm_c")

# Exact 14 extrapolation-prone / dead-on-train / sign-flip columns dropped by default
# (matches src/nn3_data.py::CAUS_DROP).
CAUS_DROP_DEFAULT: FrozenSet[str] = frozenset(
    {
        "lab_stale_d",
        "tm_vt_n",
        "tm_vt_n1d",
        "tm_vt_n3d",
        "tm_hvt_n",
        "up_dt_any_h",
        "up_it_dt_h",
        "emb_missing",
        "u_norm",
        "fd_M",
        "u_H",
        "oc_hlen",
        "tm_c_last_h",
        "tm_h_last_h",
    }
)

# Canonical extra causal block bundles.
CAUS_206: Tuple[str, ...] = (
    "f5r",
    "f5v2",
    "symvt",
    "symcand",
    "v3kn",
    "p4live",
    "p4own",
    "p5own",
    "p6zero",
)
CAUS_236: Tuple[str, ...] = CAUS_206 + ("prehist", "seqar")
CAUS_246: Tuple[str, ...] = CAUS_236 + ("rf_split",)

# Exact column widths for extra causal blocks (on top of BASE_CORE_DIM = 117).
BLOCK_DIMS: Dict[str, int] = {
    "f5r": 22,
    "f5v2": 7,
    "symvt": 16,
    "symcand": 4,
    "v3kn": 12,
    "p4live": 6,
    "p4own": 6,
    "p5own": 8,
    "p6zero": 8,
    "seqar": 18,
    "seq_ar": 18,
    "prehist": 12,
    "rf_split": 10,
    "live_fresh": 15,
    "hybrid_i2v": 16,
    "semantic_ease": 16,
    "extra_v4": 14,
}

BASE_CORE_DIM: int = 117

# Mandatory f5v2 future-sensor trio for PRV_DROP (replaces stale "f5v2_stay" typo).
F5V2_TRIO: Tuple[str, ...] = (
    "f5v2_stay_floor",
    "f5v2_comb_sgn_nofut",
    "f5v2_comb_pd_nofut",
)

# Exact 17 columns dropped under PRV_DROP (NEVER includes stale "f5v2_stay").
PRV_DROP_COLS_DEFAULT: Tuple[str, ...] = (
    "f5n_d",
    "f5n_rel",
    "f5n_frommin",
    "f5n_slope",
    "f5n2_d",
    "f5l_d",
    "f5max_d",
    "f5min_d",
    "f4n_d",
    "f5v2_stay_floor",
    "f5v2_comb_sgn_nofut",
    "f5v2_comb_pd_nofut",
    "f5v2_leave_floor",
    "f5v2_eq_gt6",
    "f5n_dt",
    "f5_nlater",
    "f5n_up_s",
)

# Test-OOR calendar-span / horizon-dt shift masking presets (flagship_unified_v1.py).
BD_ALWAYS_10: Tuple[str, ...] = (
    "fa_total",
    "fa_48h",
    "fa_24h",
    "fa_6h",
    "f5l_dt",
    "tm_c_first_d",
    "tm_any_first_d",
    "tm_h_first_d",
    "tm_h_span_d",
    "tm_c_span_d",
)
BD_ALWAYS_12: Tuple[str, ...] = BD_ALWAYS_10 + ("f5n_dt", "f5p_dt")
BD_ALWAYS_15: Tuple[str, ...] = BD_ALWAYS_12 + ("f5n_up_s", "f5_nlater", "f5_nearlier")

# Canonical head-1MiB SHA-256[:16] fingerprints of train_lag5/symcand.npy.
SYMCAND_SHA_RF1FIX: str = "ba184296d1d36537"
SYMCAND_SHA_OLD: str = "81d9baa6bf0f5a67"

# Exact train feed counts and compact embedding table row counts.
TRAIN_FEEDS_D5S1: int = 1_853_872
TRAIN_FEEDS_FULL: int = 3_151_208
EMB_ROWS_D5S1: int = 66_475_580
EMB_ROWS_FULL: int = 81_557_944

# Parameter prefixes permitted to initialize fresh when warm-starting via --init.
ALLOWED_INIT_FRESH: FrozenSet[str] = frozenset(
    {"c_centers", "c_hw", "c_mu", "c_rbf", "c_sd", "cnum"}
)

# Valid architecture names, experiment families, and feed subsets.
VALID_ARCHS: Tuple[str, ...] = (
    "ranker_v3",
    "joint",
    "alt_v3",
    "diff",
    "slotsub",
    "uf1",
    "uf2_pf",
)
VALID_FAMILIES: Tuple[str, ...] = (
    "gen3",
    "w6_fa",
    "w7_ml",
    "w6_fv",
    "gen4_w2",
    "smoke",
)
VALID_FEED_SETS: Tuple[str, ...] = (
    "dev",
    "devs1",
    "d5",
    "d5s1",
    "rd5s1",
    "devs1r",
    "rfull",
    "rdev",
    "rdevs1",
    "full",
    "synthetic",
)


def compute_caus_dim(caus_blocks: Sequence[str]) -> int:
    """Compute exact causal input dimension for a sequence of extra causal blocks.

    Validates that every block is known in ``BLOCK_DIMS`` and that no duplicate
    (or ``seqar`` / ``seq_ar`` alias collision) is present.

    Raises:
        SchemaError: If any block name is unknown or duplicated.
    """
    blocks = tuple(caus_blocks)
    unknown = [b for b in blocks if b not in BLOCK_DIMS]
    if unknown:
        raise SchemaError(
            f"[CONTRACT] Unknown caus_blocks: {unknown} (known: {sorted(BLOCK_DIMS)})"
        )
    seen: set[str] = set()
    dups: list[str] = []
    for b in blocks:
        canon = "seqar" if b == "seq_ar" else b
        if canon in seen:
            dups.append(b)
        seen.add(canon)
    if dups:
        raise SchemaError(f"[CONTRACT] Duplicate caus_blocks: {dups} in {blocks}")
    return BASE_CORE_DIM + sum(BLOCK_DIMS[b] for b in blocks)


__all__ = [
    "SplitName",
    "RegimeName",
    "SplitLiteral",
    "RegimeLiteral",
    "VALID_SPLITS",
    "VALID_REGIMES",
    "ContractViolationError",
    "SchemaError",
    "LeakageDetectedError",
    "GateBlockedError",
    "BASE_CORE_BLOCKS",
    "CAUS_DROP_DEFAULT",
    "CAUS_206",
    "CAUS_236",
    "CAUS_246",
    "BLOCK_DIMS",
    "BASE_CORE_DIM",
    "F5V2_TRIO",
    "PRV_DROP_COLS_DEFAULT",
    "BD_ALWAYS_10",
    "BD_ALWAYS_12",
    "BD_ALWAYS_15",
    "SYMCAND_SHA_RF1FIX",
    "SYMCAND_SHA_OLD",
    "TRAIN_FEEDS_D5S1",
    "TRAIN_FEEDS_FULL",
    "EMB_ROWS_D5S1",
    "EMB_ROWS_FULL",
    "ALLOWED_INIT_FRESH",
    "VALID_ARCHS",
    "VALID_FAMILIES",
    "VALID_FEED_SETS",
    "compute_caus_dim",
]
