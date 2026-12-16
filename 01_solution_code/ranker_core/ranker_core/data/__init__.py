"""Data layer for ``ranker_core``: splits, causal/extra feature stores, behavioral manifolds, batching, and synthetic data."""

from .batcher import (
    BatchTransfer,
    FeedDataset,
    GpuEmbeddingTable,
    LengthBucketBatcher,
    compute_used_emb,
    make_loader,
    to_device,
)
from .beh_store import (
    HAS_NUMBA,
    BehavioralManifoldStore,
    BehTable,
    MultiBehRouter,
)
from .feature_store import (
    CausalBlockStore,
    CausalSplitView,
    ExtraFeatureStore,
    compute_or_load_stats,
    default_regime_roots,
)
from .split import (
    FOLD_HASH_SALT,
    SplitStore,
    compute_clean_val_mask,
    compute_eff_uid,
    compute_train_maxpos,
    day_off_from_ts,
    select_feeds,
    user_fold_bucket,
    user_fold_mask,
    user_fold_q4,
)
from .synthetic import (
    SYNTHETIC_BLOCK_COLUMNS,
    build_synthetic_workspace,
)

__all__ = [
    # split.py
    "FOLD_HASH_SALT",
    "SplitStore",
    "day_off_from_ts",
    "compute_clean_val_mask",
    "compute_train_maxpos",
    "compute_eff_uid",
    "user_fold_q4",
    "user_fold_bucket",
    "user_fold_mask",
    "select_feeds",
    # feature_store.py
    "default_regime_roots",
    "CausalSplitView",
    "CausalBlockStore",
    "compute_or_load_stats",
    "ExtraFeatureStore",
    # beh_store.py
    "HAS_NUMBA",
    "BehTable",
    "BehavioralManifoldStore",
    "MultiBehRouter",
    # batcher.py
    "LengthBucketBatcher",
    "compute_used_emb",
    "GpuEmbeddingTable",
    "FeedDataset",
    "make_loader",
    "to_device",
    "BatchTransfer",
    # synthetic.py
    "SYNTHETIC_BLOCK_COLUMNS",
    "build_synthetic_workspace",
]
