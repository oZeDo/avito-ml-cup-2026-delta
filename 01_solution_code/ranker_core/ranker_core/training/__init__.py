"""Training losses, optimizers, runtime guards/callbacks, predictor, and trainer."""

from __future__ import annotations

from .callbacks import (
    CHECKPOINT_VERSION,
    CollapseWatchdog,
    GradientAndLogitGuard,
    SafeCheckpointer,
    Step0ContractGuard,
)
from .losses import (
    CompositeLoss,
    LossOutput,
    SmoothNDCGLoss,
    aux_pos_loss_masked,
    aux_pos_loss_x,
    bias_free_distill_loss,
    build_loss,
    ce,
    idcg_ce,
    mce,
    neg_weights,
)
from .optim import (
    LRScheduler,
    MuonWSDCompositeOptimizer,
    build_optimizer,
)
from .trainer import Predictor, Trainer

__all__ = [
    # losses
    "neg_weights",
    "idcg_ce",
    "ce",
    "mce",
    "SmoothNDCGLoss",
    "aux_pos_loss_masked",
    "aux_pos_loss_x",
    "bias_free_distill_loss",
    "LossOutput",
    "CompositeLoss",
    "build_loss",
    # optim
    "MuonWSDCompositeOptimizer",
    "build_optimizer",
    "LRScheduler",
    # callbacks
    "CHECKPOINT_VERSION",
    "Step0ContractGuard",
    "CollapseWatchdog",
    "GradientAndLogitGuard",
    "SafeCheckpointer",
    # trainer
    "Predictor",
    "Trainer",
]
