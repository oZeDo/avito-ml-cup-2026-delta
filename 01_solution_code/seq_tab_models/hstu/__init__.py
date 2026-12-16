"""Moonshot #1: End-to-End Generative Pretrained HSTU-Joint (`d=512, L=8`).

Strictly isolated inside `seq_tab_models/hstu/`. Imports `ranker_core` read-only.
"""

from __future__ import annotations

from .joint_bf16 import (
    HSTU_NEW_BLOCKS,
    HistBehRescueBridge,
    HSTUJointBackbone,
    HSTUJointBlock,
    RotaryEmbedding1D,
    apply_rope,
    build_hstu_optimizer,
    ensure_ranker_core_on_path,
    load_stage1_into_ranker,
    register_hstu_joint,
    stage1_positions,
    stage2_positions,
)

__all__ = [
    "HSTU_NEW_BLOCKS",
    "HistBehRescueBridge",
    "HSTUJointBackbone",
    "HSTUJointBlock",
    "RotaryEmbedding1D",
    "apply_rope",
    "build_hstu_optimizer",
    "ensure_ranker_core_on_path",
    "load_stage1_into_ranker",
    "register_hstu_joint",
    "stage1_positions",
    "stage2_positions",
]
