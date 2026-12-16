"""Structured idea prototyping, verification, and promotion protocol for ``ranker_core``.

Lifecycle:
  1. ``scaffold_idea`` -> creates ``ideas/<name>/{idea.json, plugin.py, config_delta.json, test_idea.py}``.
  2. ``verify_idea``   -> loads plugin, runs ``test_idea.py``, builds synthetic workspace +
     applies ``config_delta.json``, executes G1-G4 ``run_preflight`` invariants, optionally runs
     a fast synthetic A/B check, writes ``verification_receipt.json``, and marks status ``"verified"``.
  3. ``promote_idea``  -> enforces passing ``verification_receipt.json`` (unless ``force=True``),
     copies plugin to ``ranker_core/plugins/promoted/<name>.py`` (auto-imported by
     ``discover_idea_plugins``), updates status to ``"promoted"``, and writes ``promotion_receipt.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as _dt
import gc
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union
import unittest

import numpy as np

from ..core.config import ExperimentConfig
from ..core.provenance import atomic_write_json, sha256_file
from ..core.registry import _import_plugin_file, discover_idea_plugins
from ..core.types import GateBlockedError, SchemaError

SCAFFOLDABLE_IDEA_KINDS: Tuple[str, ...] = (
    "input_module",
    "backbone",
    "loss",
    "pos_bias",
    "feature_builder",
    "postprocessor",
)

VALID_IDEA_KINDS: Tuple[str, ...] = SCAFFOLDABLE_IDEA_KINDS + (
    "meta_ranker",
    "stage15_meta_gbdt",
)

VALID_IDEA_STATUSES: Tuple[str, ...] = (
    "draft",
    "ready_for_qa",
    "verified",
    "promoted",
    "archived",
    "failed",
)

_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,63}$")
_SKIP_DIRS = frozenset({"__pycache__", "_archive", "archive", "_template"})


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _validate_idea_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise SchemaError(
            f"Invalid idea name {name!r}; must match {_NAME_RE.pattern} "
            "(start with letter, 1-64 chars of [a-zA-Z0-9_-])"
        )
    return name


def _camel_case(name: str) -> str:
    parts = re.split(r"[_-]+", name)
    return "".join(p.capitalize() for p in parts if p) or "CustomIdea"


@dataclass
class IdeaMetadata:
    """Metadata descriptor stored in ``ideas/<name>/idea.json``."""

    name: str
    kind: str
    hypothesis: str
    author: str = "ranker_core"
    created_utc: str = field(default_factory=_utc_now)
    status: str = "draft"
    base_preset: str = "smoke_synthetic"
    target_metrics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = _validate_idea_name(self.name)
        if not isinstance(self.kind, str) or self.kind not in VALID_IDEA_KINDS:
            raise SchemaError(
                f"Invalid idea kind {self.kind!r}; expected one of {VALID_IDEA_KINDS}"
            )
        if not isinstance(self.hypothesis, str) or not self.hypothesis.strip():
            raise SchemaError("IdeaMetadata.hypothesis must be a non-empty string")
        if not isinstance(self.author, str) or not self.author.strip():
            raise SchemaError("IdeaMetadata.author must be a non-empty string")
        if not isinstance(self.created_utc, str) or not self.created_utc.strip():
            self.created_utc = _utc_now()
        if not isinstance(self.status, str) or self.status not in VALID_IDEA_STATUSES:
            raise SchemaError(
                f"Invalid idea status {self.status!r}; expected one of {VALID_IDEA_STATUSES}"
            )
        if not isinstance(self.base_preset, str) or not self.base_preset.strip():
            raise SchemaError("IdeaMetadata.base_preset must be a non-empty string")
        if not isinstance(self.target_metrics, Mapping):
            raise SchemaError(
                f"IdeaMetadata.target_metrics must be a mapping, got {type(self.target_metrics).__name__}"
            )
        self.target_metrics = dict(self.target_metrics)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "hypothesis": self.hypothesis,
            "author": self.author,
            "created_utc": self.created_utc,
            "status": self.status,
            "base_preset": self.base_preset,
            "target_metrics": dict(self.target_metrics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IdeaMetadata":
        if not isinstance(data, Mapping):
            raise SchemaError(f"IdeaMetadata expects dict, got {type(data).__name__}")
        return cls(
            name=str(data["name"]),
            kind=str(data["kind"]),
            hypothesis=str(data["hypothesis"]),
            author=str(data.get("author", "ranker_core")),
            created_utc=str(data.get("created_utc", _utc_now())),
            status=str(data.get("status", "draft")),
            base_preset=str(data.get("base_preset", "smoke_synthetic")),
            target_metrics=dict(data.get("target_metrics", {})),
        )

    def to_json(self, path: Optional[Union[str, Path]] = None) -> str:
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        if path is not None:
            atomic_write_json(path, self.to_dict())
        return text

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "IdeaMetadata":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Idea metadata file not found: {p}")
        with open(p, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return cls.from_dict(data)


def _render_plugin_template(name: str, kind: str, hypothesis: str) -> str:
    cls_name = _camel_case(name)
    safe_key = name.replace("-", "_")

    if kind == "input_module":
        return f'''"""Idea plugin: {name} (kind=input_module).

Hypothesis: {hypothesis}
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ranker_core.core.registry import INPUT_MODULES


@INPUT_MODULES.register("{safe_key}", overwrite=True)
class {cls_name}InputModule(nn.Module):
    """Zero-initialized candidate residual input module (exact step-0 parity)."""

    def __init__(self, d: int, num_dim: int = 5, **kwargs: Any) -> None:
        super().__init__()
        self.d = int(d)
        self.num_dim = int(num_dim)
        self.val_proj = nn.Linear(self.num_dim, self.d)
        self.gate_proj = nn.Linear(self.num_dim, self.d)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        batch: Mapping[str, Any],
        enc_ctx: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        f = batch["f"].float()
        if f.shape[-1] >= self.num_dim:
            f_in = f[..., : self.num_dim]
        else:
            pad = torch.zeros(*f.shape[:-1], self.num_dim - f.shape[-1], device=f.device, dtype=f.dtype)
            f_in = torch.cat([f, pad], dim=-1)
        dx = F.silu(self.gate_proj(f_in)) * self.val_proj(f_in)
        cm = batch.get("cm")
        if cm is not None:
            dx = dx * cm.unsqueeze(-1).to(dtype=dx.dtype)
        return dx.to(dtype=x.dtype), None
'''

    if kind == "backbone":
        return f'''"""Idea plugin: {name} (kind=backbone).

Hypothesis: {hypothesis}
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ranker_core.core.registry import ARCHITECTURES


@ARCHITECTURES.register("{safe_key}", overwrite=True)
class {cls_name}Backbone(nn.Module):
    """Permutation-equivariant candidate residual backbone template."""

    def __init__(self, d: int = 64, **kwargs: Any) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, enc: Any) -> Any:
        x = enc.x
        xo = x + self.proj(self.norm(x))
        if hasattr(enc, "cpad") and enc.cpad is not None:
            xo = xo.masked_fill(enc.cpad.unsqueeze(-1), 0.0)
        try:
            from ranker_core.models.backbones import BackboneOutput

            return BackboneOutput(xo=xo, xa=None, extra_losses={{}})
        except ImportError:
            return {{"xo": xo, "xa": None, "extra_losses": {{}}}}
'''

    if kind == "loss":
        return f'''"""Idea plugin: {name} (kind=loss).

Hypothesis: {hypothesis}
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ranker_core.core.registry import LOSSES


@LOSSES.register("{safe_key}", overwrite=True)
def {safe_key}_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    cm: torch.Tensor,
    **kwargs: Any,
) -> torch.Tensor:
    """FP32 masked listwise softmax cross-entropy loss template."""
    z = logits.float().masked_fill(~cm, -1e9)
    log_p = F.log_softmax(z, dim=-1)
    yf = y.float() * cm.float()
    pos_cnt = yf.sum(dim=-1).clamp_min(1.0)
    per_feed = -(log_p * yf).sum(dim=-1) / pos_cnt
    has_pos = (yf.sum(dim=-1) > 0).float()
    return (per_feed * has_pos).sum() / has_pos.sum().clamp_min(1.0)
'''

    if kind == "pos_bias":
        return f'''"""Idea plugin: {name} (kind=pos_bias).

Hypothesis: {hypothesis}
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ranker_core.core.registry import POS_BIASES


@POS_BIASES.register("{safe_key}", overwrite=True)
class {cls_name}PosBias(nn.Module):
    """Zero-initialized position bias module template."""

    def __init__(self, max_pos: int = 512, **kwargs: Any) -> None:
        super().__init__()
        self.emb = nn.Embedding(max_pos, 1)
        nn.init.zeros_(self.emb.weight)

    def forward(self, pos: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        idx = pos.long().clamp(0, self.emb.num_embeddings - 1)
        return self.emb(idx).squeeze(-1)

    def reg_loss(self) -> torch.Tensor:
        return self.emb.weight.new_zeros(())
'''

    if kind == "feature_builder":
        return f'''"""Idea plugin: {name} (kind=feature_builder).

Hypothesis: {hypothesis}
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ranker_core.core.registry import FEATURE_BUILDERS


@FEATURE_BUILDERS.register("{safe_key}", overwrite=True)
def build_{safe_key}_features(split: Any, **kwargs: Any) -> Dict[str, np.ndarray]:
    """Template feature builder returning row-aligned float32 features."""
    n_rows = int(split.c_off[-1])
    return {{
        "values": np.zeros((n_rows, 1), dtype=np.float32),
        "names": np.asarray(["{safe_key}_f0"]),
    }}
'''

    # postprocessor
    return f'''"""Idea plugin: {name} (kind=postprocessor).

Hypothesis: {hypothesis}
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ranker_core.core.registry import POSTPROCESSORS


@POSTPROCESSORS.register("{safe_key}", overwrite=True)
def apply_{safe_key}_postprocessor(
    scores: np.ndarray,
    c_off: np.ndarray,
    **kwargs: Any,
) -> np.ndarray:
    """Identity-safe in-feed postprocessor template."""
    return np.asarray(scores, dtype=np.float64).copy()
'''


def _render_config_delta(name: str, kind: str) -> Dict[str, Any]:
    safe_key = name.replace("-", "_")
    if kind == "input_module":
        return {"model": {"extra_input_modules": [safe_key]}}
    if kind == "loss":
        return {"loss": {"primary": safe_key}}
    if kind == "pos_bias":
        return {"pos_bias": {"kind": safe_key}}
    return {}


def _render_test_template(name: str, kind: str) -> str:
    safe_key = name.replace("-", "_")
    reg_map = {
        "input_module": "INPUT_MODULES",
        "backbone": "ARCHITECTURES",
        "loss": "LOSSES",
        "pos_bias": "POS_BIASES",
        "feature_builder": "FEATURE_BUILDERS",
        "postprocessor": "POSTPROCESSORS",
    }
    reg_name = reg_map[kind]
    return f'''"""Unit & preflight invariant tests for idea ``{name}``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import torch

_IDEA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _IDEA_DIR.parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ranker_core.core.config import ExperimentConfig
from ranker_core.core.registry import {reg_name}


def _load_plugin():
    plugin_path = _IDEA_DIR / "plugin.py"
    spec = importlib.util.spec_from_file_location("idea_plugin_{safe_key}", str(plugin_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestIdea_{safe_key}(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plugin = _load_plugin()

    def test_registered(self) -> None:
        self.assertIn("{safe_key}", {reg_name})

    def test_preflight_invariants_when_available(self) -> None:
        try:
            from ranker_core.guards.preflight import run_preflight
        except ImportError:
            self.skipTest("ranker_core.guards.preflight not available yet")
        cfg = ExperimentConfig(
            tag="test_{safe_key}",
            data={{"feed_set": "synthetic", "feeds_all": False, "workers": 0}},
            model={{"family": "smoke", "d": 32, "heads": 4, "cand_layers": 1, "grad_ckpt": False}},
            train={{"device": "cpu", "stop_step": 2}},
        )
        report = run_preflight(cfg, run_model_invariants=False, check_hardware=False)
        self.assertTrue(report.passed, msg=str(report))


if __name__ == "__main__":
    unittest.main()
'''


def scaffold_idea(
    ideas_root: Union[str, Path],
    name: str,
    kind: str,
    hypothesis: str,
    base_preset: str = "smoke_synthetic",
    *,
    author: str = "ranker_core",
    target_metrics: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Create a complete idea folder with metadata, plugin, config delta, and test suite.

    Creates ``<ideas_root>/<name>/`` containing:
      - ``idea.json``
      - ``plugin.py``
      - ``config_delta.json``
      - ``test_idea.py``

    Returns:
        Path to the newly created idea directory.
    """
    _validate_idea_name(name)
    if kind not in SCAFFOLDABLE_IDEA_KINDS:
        raise SchemaError(
            f"Unsupported scaffold kind {kind!r}; expected one of {SCAFFOLDABLE_IDEA_KINDS}"
        )
    meta = IdeaMetadata(
        name=name,
        kind=kind,
        hypothesis=hypothesis,
        author=author,
        status="draft",
        base_preset=base_preset,
        target_metrics=dict(target_metrics) if target_metrics is not None else {},
    )

    root = Path(ideas_root)
    idea_dir = root / name
    if idea_dir.exists():
        raise FileExistsError(f"Idea directory already exists: {idea_dir}")

    idea_dir.mkdir(parents=True, exist_ok=False)
    meta.to_json(idea_dir / "idea.json")
    (idea_dir / "plugin.py").write_text(
        _render_plugin_template(name, kind, hypothesis),
        encoding="utf-8",
        newline="\n",
    )
    atomic_write_json(idea_dir / "config_delta.json", _render_config_delta(name, kind))
    (idea_dir / "test_idea.py").write_text(
        _render_test_template(name, kind),
        encoding="utf-8",
        newline="\n",
    )
    return idea_dir


def list_ideas(ideas_root: Union[str, Path]) -> List[IdeaMetadata]:
    """List all ideas under ``ideas_root`` sorted by name."""
    root = Path(ideas_root)
    if not root.is_dir():
        return []
    out: List[IdeaMetadata] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if (
            not child.is_dir()
            or child.name in _SKIP_DIRS
            or child.name.startswith(".")
            or child.name.startswith("_")
        ):
            continue
        meta_path = child / "idea.json"
        if meta_path.is_file():
            out.append(IdeaMetadata.from_json(meta_path))
    return out


def _run_idea_unit_tests(test_path: Path) -> Dict[str, Any]:
    """Execute ``test_idea.py`` in-process via ``unittest`` and capture results."""
    mod_name = f"ranker_core_idea_test_{test_path.parent.name}_{abs(hash(str(test_path.resolve())))}"
    spec = importlib.util.spec_from_file_location(mod_name, str(test_path.resolve()))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load test module: {test_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        stream = io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)
        res = runner.run(suite)
        return {
            "passed": bool(res.wasSuccessful()),
            "tests_run": int(res.testsRun),
            "failures": len(res.failures),
            "errors": len(res.errors),
            "skipped": len(res.skipped),
            "output": stream.getvalue(),
        }
    finally:
        sys.modules.pop(mod_name, None)


def _load_base_preset_config(base_preset: str) -> ExperimentConfig:
    """Resolve ``base_preset`` from ``configs/presets/<name>.json`` or explicit file path."""
    cand_path = Path(base_preset)
    if cand_path.is_file():
        return ExperimentConfig.from_json(cand_path)

    pkg_root = Path(__file__).resolve().parents[1]
    repo_root = pkg_root.parent
    preset_file = repo_root / "configs" / "presets" / f"{base_preset}.json"
    if preset_file.is_file():
        return ExperimentConfig.from_json(preset_file)

    # Clean CPU synthetic fallback if preset JSON is not on disk.
    return ExperimentConfig(
        tag=f"preset_{base_preset}",
        data={"feed_set": "synthetic", "feeds_all": False, "max_feeds": 48, "hist_max": 32, "cells": 512, "max_b": 16, "workers": 0},
        causal={"enabled": False, "expected_caus_dim": 0},
        model={"arch": "diff", "family": "smoke", "d": 64, "heads": 4, "hist_layers": 1, "cand_layers": 2, "ta2": 32, "grad_ckpt": False},
        train={"epochs": 1.0, "stop_step": 6, "seed": 42, "eval_every": 3, "ckpt_every": 6, "resume_auto": False, "device": "cpu"},
        eval={"regimes": ("L", "G"), "cells": 512, "max_b": 16},
    )


def _apply_workspace_paths(cfg: ExperimentConfig, ws: Mapping[str, Any]) -> ExperimentConfig:
    """Point an ``ExperimentConfig`` at a freshly created synthetic workspace."""
    patch: Dict[str, Any] = {
        "paths": {
            "cache_dir": str(ws["cache_dir"]),
            "raw_dir": str(ws["raw_dir"]),
            "causal_root": str(ws.get("causal_root", ws["cache_dir"])),
            "work_dir": str(ws.get("work_dir", ws["cache_dir"])),
            "out_dir": str(ws.get("out_dir", Path(ws["cache_dir"]).parent / "runs")),
            "sample_sub_path": str(ws.get("sample_sub_path", "")),
        },
        "data": {
            "feed_set": "synthetic",
            "feeds_all": False,
            "workers": 0,
        },
        "train": {
            "device": "cpu",
            "resume_auto": False,
        },
    }
    if "regime_roots" in ws and isinstance(ws["regime_roots"], Mapping):
        patch["paths"]["regime_roots"] = {str(k): str(v) for k, v in ws["regime_roots"].items()}
    return cfg.with_overrides(patch)


def _build_synthetic_batch_and_ctx(
    cfg: ExperimentConfig,
) -> Tuple[Dict[str, Any], Any, Any, Any, Any, Any, List[Any]]:
    """Lazily build a synthetic train loader, sample batch (2+ feeds), causal store/schema, val context, and closeables."""
    from ..core.metrics import FeedMetricContext
    from ..data.batcher import (
        FeedDataset,
        GpuEmbeddingTable,
        LengthBucketBatcher,
        make_loader,
        to_device,
    )
    from ..data.feature_store import CausalBlockStore
    from ..data.split import SplitStore, compute_clean_val_mask

    tr_split = SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "train")
    va_split = SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "val")
    te_dir = Path(cfg.paths.cache_dir) / "test"
    te_split = SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "test") if te_dir.is_dir() else None

    causal_store = None
    caus_schema = None
    if cfg.causal.enabled:
        causal_store = CausalBlockStore.from_config(cfg, verify_symcand=False)
        caus_schema = causal_store.schema_dict()

    tr_fids = np.arange(tr_split.n, dtype=np.int64)
    tr_batches = LengthBucketBatcher(
        tr_split.M, tr_fids, cells=max(cfg.data.cells, 512), shuffle=False, max_b=max(cfg.data.max_b, 8)
    )
    tr_ds = FeedDataset(
        tr_split,
        causal_store=causal_store,
        regime="train",
        hist_max=cfg.data.hist_max,
        work_dir=cfg.paths.work_dir,
    )
    tr_loader = make_loader(
        tr_ds, tr_batches, seed=cfg.train.seed, workers=0, np_batch=False, pin_memory=False
    )
    tr_emb = GpuEmbeddingTable(tr_split, device="cpu")

    raw_b = next(iter(tr_loader))
    sample_batch = to_device(raw_b, tr_emb, regime="train", device="cpu")

    va_fids = np.arange(va_split.n, dtype=np.int64)
    va_batches = LengthBucketBatcher(
        va_split.M, va_fids, cells=max(cfg.eval.cells, 512), shuffle=False, max_b=max(cfg.eval.max_b, 8)
    )
    va_ds = FeedDataset(
        va_split,
        causal_store=causal_store,
        regime="G",
        hist_max=cfg.data.hist_max,
        work_dir=cfg.paths.work_dir,
    )
    va_loader = make_loader(
        va_ds, va_batches, seed=cfg.train.seed, workers=0, np_batch=False, pin_memory=False
    )
    va_emb = GpuEmbeddingTable(va_split, device="cpu")

    clean_mask = compute_clean_val_mask(va_split, te_split)
    target_col = "c_target" if va_split.has_col("c_target") else "y"
    val_ctx = FeedMetricContext(
        y=np.asarray(va_split.col(target_col), dtype=np.float64),
        c_off=np.asarray(va_split.c_off, dtype=np.int64),
        clean_mask=clean_mask,
        M=np.asarray(va_split.M, dtype=np.int64),
        H=np.asarray(va_split.H, dtype=np.int64),
        ts=np.asarray(va_split.col("ts"), dtype=np.int64),
    )
    closeables: List[Any] = [tr_ds, va_ds, tr_split, va_split]
    if te_split is not None:
        closeables.append(te_split)
    return (
        sample_batch,
        (tr_loader, tr_emb),
        (va_loader, va_emb, int(va_split.c_off[-1])),
        val_ctx,
        causal_store,
        caus_schema,
        closeables,
    )


def _run_fast_smoke_train_eval(
    cfg: ExperimentConfig,
    tr_pack: Tuple[Any, Any],
    va_pack: Tuple[Any, Any, int],
    val_ctx: Any,
    *,
    caus_schema: Optional[Any] = None,
    steps: int = 4,
) -> Dict[str, Any]:
    """Run a deterministic CPU mini-training + val NDCG check for A/B smoke comparison."""
    import torch

    from ..core.metrics import ndcg_per_feed
    from ..data.batcher import to_device
    from ..models.head import build_model
    from ..models.pos_bias import build_pos_bias
    from ..training.losses import build_loss
    from ..training.optim import build_optimizer

    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)

    model = build_model(cfg, caus_schema=caus_schema if cfg.causal.enabled else None).to("cpu")
    pos_bias = build_pos_bias(cfg.pos_bias, h_dim=cfg.model.d).to("cpu")
    criterion = build_loss(cfg.loss)
    opt = build_optimizer(model, pos_bias, cfg.optim)

    tr_loader, tr_emb = tr_pack
    va_loader, va_emb, n_val_rows = va_pack

    model.train()
    pos_bias.train()
    losses: List[float] = []
    step_i = 0
    for raw_b in tr_loader:
        if step_i >= steps:
            break
        batch = to_device(raw_b, tr_emb, regime="train", device="cpu")
        opt.zero_grad()
        out = model(batch)
        loss_res = criterion(out, batch, pos_bias=pos_bias)
        if hasattr(loss_res, "total"):
            loss = loss_res.total
        elif isinstance(loss_res, Mapping):
            loss = loss_res["loss"]
        else:
            loss = loss_res
        loss.backward()
        if cfg.optim.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(pos_bias.parameters()),
                cfg.optim.grad_clip,
            )
        opt.step()
        losses.append(float(loss.detach().cpu().item()))
        step_i += 1

    model.eval()
    preds = np.zeros(n_val_rows, dtype=np.float32)
    with torch.no_grad():
        for raw_b in va_loader:
            batch = to_device(raw_b, va_emb, regime="G", device="cpu")
            out = model(batch)
            sc = out.score.detach().cpu().numpy()
            cm = batch["cm"].detach().cpu().numpy()
            rows = batch["rows"].detach().cpu().numpy()
            if rows.ndim == cm.ndim:
                preds[rows[cm]] = sc[cm].astype(np.float32)
            else:
                preds[rows] = sc[cm].astype(np.float32)

    nd = ndcg_per_feed(val_ctx.y, preds, val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
    clean = val_ctx.clean_mask
    ndcg_clean = float(nd[clean].mean()) if clean is not None and clean.any() else float(nd.mean())
    return {
        "steps": step_i,
        "loss_start": losses[0] if losses else float("nan"),
        "loss_end": losses[-1] if losses else float("nan"),
        "losses_finite": bool(all(math.isfinite(x) for x in losses)),
        "val_ndcg_clean": ndcg_clean,
        "finite": bool(np.isfinite(preds).all()),
    }


def _hash_idea_artifacts(idea_dir: Path) -> Dict[str, str]:
    """Compute sorted ``{rel_posix: sha256}`` for verified code and config artifacts in ``idea_dir``."""
    base = idea_dir.resolve()
    hashes: Dict[str, str] = {}
    for fp in sorted(base.rglob("*"), key=lambda p: p.as_posix()):
        if not fp.is_file():
            continue
        if "__pycache__" in fp.parts:
            continue
        rel = fp.relative_to(base).as_posix()
        if fp.name in ("plugin.py", "config_delta.json") or (
            fp.suffix == ".py" and not fp.name.startswith("test_")
        ):
            hashes[rel] = sha256_file(fp)
    return hashes


def verify_idea(
    ideas_root: Union[str, Path],
    name: str,
    run_smoke_ab: bool = True,
    out_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Verify an idea via unit tests, G1-G4 preflight invariants, and optional synthetic A/B.

    Writes ``verification_receipt.json`` into ``<ideas_root>/<name>/`` and updates
    ``idea.json`` status to ``"verified"`` if all checks pass (or ``"failed"`` otherwise).
    """
    _validate_idea_name(name)
    idea_dir = Path(ideas_root) / name
    meta_path = idea_dir / "idea.json"
    plugin_path = idea_dir / "plugin.py"
    delta_path = idea_dir / "config_delta.json"
    test_path = idea_dir / "test_idea.py"

    for label, fp in (
        ("idea.json", meta_path),
        ("plugin.py", plugin_path),
        ("config_delta.json", delta_path),
        ("test_idea.py", test_path),
    ):
        if not fp.is_file():
            raise FileNotFoundError(f"Idea {name!r} missing required file {label}: {fp}")

    meta = IdeaMetadata.from_json(meta_path)
    with open(delta_path, "r", encoding="utf-8") as fp:
        config_delta = json.load(fp)
    if not isinstance(config_delta, Mapping):
        raise SchemaError(f"config_delta.json must be a JSON object, got {type(config_delta).__name__}")

    # 1. Import plugin cleanly (registers components in core registries).
    _import_plugin_file(plugin_path)
    plugin_sha = sha256_file(plugin_path)
    files_sha256 = _hash_idea_artifacts(idea_dir)

    # 2. Run idea's standalone unittest suite.
    unit_res = _run_idea_unit_tests(test_path)

    # 3. Build base + candidate configs.
    base_cfg_raw = _load_base_preset_config(meta.base_preset)
    cand_cfg_raw = base_cfg_raw.with_overrides(config_delta).with_overrides(
        {"tag": f"{base_cfg_raw.tag}__{name}"}
    )

    # 4. Lazy imports of Stage 2 runtime modules so Stage 2 compiles independently.
    from ..data.synthetic import build_synthetic_workspace
    from ..guards.preflight import run_preflight
    from ..models.head import build_model

    preflight_dict: Dict[str, Any]
    smoke_ab_dict: Optional[Dict[str, Any]] = None
    preflight_passed = False

    with tempfile.TemporaryDirectory(prefix=f"avito_verify_{name}_") as tmp_root:
        ws_dir = Path(out_dir) / f"synthetic_ws_{name}" if out_dir is not None else Path(tmp_root)
        closeables: List[Any] = []
        tr_pack = None
        va_pack = None
        sample_batch = None
        val_ctx = None
        try:
            ws_info = build_synthetic_workspace(
                ws_dir,
                n_train=48,
                n_val=24,
                n_test=24,
                seed=42,
                include_causal=bool(cand_cfg_raw.causal.enabled),
                include_beh=bool(cand_cfg_raw.beh_manifolds),
                include_extra=bool(cand_cfg_raw.extra_features),
                include_teacher=bool(cand_cfg_raw.loss.distill_w > 0.0),
            )
            base_cfg = _apply_workspace_paths(base_cfg_raw, ws_info)
            cand_cfg = _apply_workspace_paths(cand_cfg_raw, ws_info)

            (
                sample_batch,
                tr_pack,
                va_pack,
                val_ctx,
                causal_store,
                caus_schema,
                closeables,
            ) = _build_synthetic_batch_and_ctx(cand_cfg)
            from ..models.pos_bias import build_pos_bias

            cand_model = build_model(cand_cfg, caus_schema=caus_schema).to("cpu")
            cand_pb = build_pos_bias(cand_cfg.pos_bias, h_dim=cand_cfg.model.d).to("cpu")

            # Run full G1-G4 preflight invariants on candidate model + config.
            report = run_preflight(
                cand_cfg,
                model=cand_model,
                sample_batch=sample_batch,
                causal_store=causal_store,
                pos_bias=cand_pb,
                run_model_invariants=True,
                check_hardware=False,
                raise_on_fail=False,
            )
            preflight_passed = bool(report.passed)
            preflight_dict = {
                "passed": preflight_passed,
                "summary": getattr(report, "summary", ""),
                "checks": [
                    {
                        "name": getattr(c, "name", str(c)),
                        "passed": bool(getattr(c, "passed", False)),
                        "detail": str(getattr(c, "detail", "")),
                    }
                    for c in getattr(report, "checks", ())
                ],
            }

            if run_smoke_ab:
                base_ab = _run_fast_smoke_train_eval(
                    base_cfg, tr_pack, va_pack, val_ctx, caus_schema=caus_schema, steps=4
                )
                cand_ab = _run_fast_smoke_train_eval(
                    cand_cfg, tr_pack, va_pack, val_ctx, caus_schema=caus_schema, steps=4
                )
                delta_u = (cand_ab["val_ndcg_clean"] - base_ab["val_ndcg_clean"]) * 1e5
                smoke_ab_dict = {
                    "passed": bool(
                        base_ab["finite"]
                        and cand_ab["finite"]
                        and base_ab.get("losses_finite", True)
                        and cand_ab.get("losses_finite", True)
                    ),
                    "base": base_ab,
                    "candidate": cand_ab,
                    "delta_ndcg_u": float(delta_u),
                }
        finally:
            for obj in closeables:
                close_fn = getattr(obj, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            closeables.clear()
            tr_pack = None
            va_pack = None
            sample_batch = None
            val_ctx = None
            gc.collect()

    overall_passed = bool(
        unit_res["passed"]
        and preflight_passed
        and (smoke_ab_dict["passed"] if smoke_ab_dict is not None else True)
    )

    receipt: Dict[str, Any] = {
        "name": meta.name,
        "kind": meta.kind,
        "hypothesis": meta.hypothesis,
        "base_preset": meta.base_preset,
        "passed": overall_passed,
        "timestamp": _utc_now(),
        "plugin_path": plugin_path.resolve().as_posix(),
        "plugin_sha256": plugin_sha,
        "files_sha256": files_sha256,
        "config_delta": dict(config_delta),
        "config_hash_base": base_cfg_raw.config_hash(),
        "config_hash_cand": cand_cfg_raw.config_hash(),
        "unit_tests": unit_res,
        "preflight": preflight_dict,
        "smoke_ab": smoke_ab_dict,
    }

    receipt_path = idea_dir / "verification_receipt.json"
    atomic_write_json(receipt_path, receipt)
    if out_dir is not None:
        atomic_write_json(Path(out_dir) / f"{name}_verification_receipt.json", receipt)

    meta.status = "verified" if overall_passed else "failed"
    meta.to_json(meta_path)

    receipt["receipt_path"] = receipt_path.resolve().as_posix()
    receipt["status"] = meta.status
    return receipt


_PROMOTED_LOADER_SHIM = '''"""Auto-loader shim for promoted plugins discovered by ``discover_idea_plugins``."""

from __future__ import annotations

from pathlib import Path

from ranker_core.core.registry import _import_plugin_file


def register_plugin() -> None:
    promoted_dir = Path(__file__).resolve().parent
    for py_file in sorted(promoted_dir.glob("*.py"), key=lambda p: p.name):
        if py_file.name in ("__init__.py", "plugin.py") or py_file.name.startswith("_"):
            continue
        _import_plugin_file(py_file)
'''


def promote_idea(
    ideas_root: Union[str, Path],
    core_root: Union[str, Path],
    name: str,
    force: bool = False,
) -> Dict[str, Any]:
    """Promote a verified idea into ``ranker_core/plugins/promoted/<name>.py``.

    Requires a passing ``verification_receipt.json`` unless ``force=True``.
    Also installs a lightweight loader shim at ``ranker_core/plugins/promoted/plugin.py``
    so ``ranker_core.core.registry.discover_idea_plugins()`` automatically imports every
    promoted module on startup.
    """
    _validate_idea_name(name)
    idea_dir = Path(ideas_root) / name
    meta_path = idea_dir / "idea.json"
    plugin_path = idea_dir / "plugin.py"
    receipt_path = idea_dir / "verification_receipt.json"

    if not meta_path.is_file():
        raise FileNotFoundError(f"Idea metadata not found: {meta_path}")
    if not plugin_path.is_file():
        raise FileNotFoundError(f"Idea plugin not found: {plugin_path}")

    meta = IdeaMetadata.from_json(meta_path)
    verification_passed = False
    verification_sha = ""
    verified_files_sha: Dict[str, str] = {}
    if receipt_path.is_file():
        with open(receipt_path, "r", encoding="utf-8") as fp:
            rec = json.load(fp)
        verification_passed = bool(rec.get("passed", False))
        verification_sha = str(rec.get("plugin_sha256", ""))
        raw_files_sha = rec.get("files_sha256")
        if isinstance(raw_files_sha, Mapping):
            verified_files_sha = {str(k): str(v) for k, v in raw_files_sha.items()}

    current_sha = sha256_file(plugin_path)
    if not force:
        if not receipt_path.is_file() or not verification_passed:
            raise GateBlockedError(
                f"Cannot promote idea {name!r}: passing verification_receipt.json is required "
                f"(run verify_idea first or pass force=True)."
            )
        if verification_sha and verification_sha != current_sha:
            raise GateBlockedError(
                f"Cannot promote idea {name!r}: plugin.py changed after verification "
                f"(verified sha={verification_sha[:12]}, current sha={current_sha[:12]}). "
                "Re-run verify_idea or pass force=True."
            )
        if verified_files_sha:
            current_files_sha = _hash_idea_artifacts(idea_dir)
            changed: List[str] = []
            for rel, exp_sha in sorted(verified_files_sha.items()):
                cur_h = current_files_sha.get(rel)
                if cur_h is None:
                    changed.append(f"{rel} (missing)")
                elif cur_h != exp_sha:
                    changed.append(f"{rel} (modified)")
            for rel in sorted(set(current_files_sha) - set(verified_files_sha)):
                changed.append(f"{rel} (unverified new file)")
            if changed:
                raise GateBlockedError(
                    f"Cannot promote idea {name!r}: verified idea artifacts changed after "
                    f"verification ({', '.join(changed)}). Re-run verify_idea or pass force=True."
                )

    core_p = Path(core_root).resolve()
    # Support both repo root (`./01_solution_code/ranker_core`) and package root (`./01_solution_code/ranker_core/ranker_core`).
    if core_p.name != "ranker_core" and (core_p / "ranker_core").is_dir():
        pkg_root = core_p / "ranker_core"
    else:
        pkg_root = core_p

    promoted_dir = pkg_root / "plugins" / "promoted"
    promoted_dir.mkdir(parents=True, exist_ok=True)
    init_py = promoted_dir / "__init__.py"
    if not init_py.exists():
        init_py.write_text('"""Promoted idea plugins."""\n', encoding="utf-8", newline="\n")
    (promoted_dir / "plugin.py").write_text(
        _PROMOTED_LOADER_SHIM, encoding="utf-8", newline="\n"
    )

    dst_plugin = promoted_dir / f"{name}.py"
    shutil.copyfile(plugin_path, dst_plugin)
    promoted_sha = sha256_file(dst_plugin)

    # Confirm discover_idea_plugins auto-imports the promoted plugin cleanly.
    loaded_paths = discover_idea_plugins(
        ideas_root=Path(ideas_root),
        promoted_root=pkg_root / "plugins",
    )

    meta.status = "promoted"
    meta.to_json(meta_path)

    audit_receipt: Dict[str, Any] = {
        "name": meta.name,
        "kind": meta.kind,
        "status": meta.status,
        "forced": bool(force),
        "verification_passed": bool(verification_passed),
        "source_plugin": plugin_path.resolve().as_posix(),
        "promoted_path": dst_plugin.resolve().as_posix(),
        "plugin_sha256": promoted_sha,
        "discovered_plugins": loaded_paths,
        "timestamp": _utc_now(),
    }
    audit_path = idea_dir / "promotion_receipt.json"
    atomic_write_json(audit_path, audit_receipt)
    audit_receipt["audit_receipt_path"] = audit_path.resolve().as_posix()
    return audit_receipt


__all__ = [
    "VALID_IDEA_KINDS",
    "VALID_IDEA_STATUSES",
    "IdeaMetadata",
    "scaffold_idea",
    "list_ideas",
    "verify_idea",
    "promote_idea",
]
