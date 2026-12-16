"""Pre-training invariant suite, feature leakage/sign audits, and canonical sensor sampler."""

from __future__ import annotations

from .feature_audit import (
    audit_click_sign,
    audit_distribution_and_psi,
    audit_own_user_leakage,
    screen_conditional_logit_residual,
)
from .preflight import (
    PreflightCheckResult,
    PreflightReport,
    run_preflight,
)
from .sensor_sampler import CanonicalSensorSampler

__all__ = [
    "PreflightCheckResult",
    "PreflightReport",
    "run_preflight",
    "audit_click_sign",
    "audit_own_user_leakage",
    "audit_distribution_and_psi",
    "screen_conditional_logit_residual",
    "CanonicalSensorSampler",
]
