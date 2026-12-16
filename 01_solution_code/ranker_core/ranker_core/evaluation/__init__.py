"""Multi-regime evaluation, signed promotion gating, ensemble assembly, and verified shipping."""

from __future__ import annotations

from .ensemble import (
    DeltaTransferSpec,
    EnsembleRecipe,
    OfficialEnsembleAssembler,
    StreamSpec,
)
from .multi_regime import (
    PREAL_GAP_GAP14_BLOCKS,
    PREAL_GAP_INVAL_BLOCKS,
    PREAL_GAP_OPTIONAL_BASE_BLOCKS,
    PREAL_GAP_SYM_BLOCKS,
    MultiRegimeEvaluator,
    build_preal_gap_view,
)
from .signed_gate import (
    PromotionVerdict,
    SignedPromotionGate,
    SignedTestResult,
    audit_member_swaps,
    cross_day_selection_check,
)
from .submission import (
    SubmissionShipper,
    break_ties_splitmix64_f32,
    export_verified_parquet,
    verify_shipped_parquet,
)

__all__ = [
    # multi_regime
    "PREAL_GAP_INVAL_BLOCKS",
    "PREAL_GAP_GAP14_BLOCKS",
    "PREAL_GAP_SYM_BLOCKS",
    "PREAL_GAP_OPTIONAL_BASE_BLOCKS",
    "build_preal_gap_view",
    "MultiRegimeEvaluator",
    # signed_gate
    "SignedTestResult",
    "PromotionVerdict",
    "SignedPromotionGate",
    "audit_member_swaps",
    "cross_day_selection_check",
    # ensemble
    "StreamSpec",
    "DeltaTransferSpec",
    "EnsembleRecipe",
    "OfficialEnsembleAssembler",
    # submission
    "break_ties_splitmix64_f32",
    "export_verified_parquet",
    "verify_shipped_parquet",
    "SubmissionShipper",
]
