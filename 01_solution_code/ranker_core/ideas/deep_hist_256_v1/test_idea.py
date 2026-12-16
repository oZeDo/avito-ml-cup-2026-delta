"""Unit & G4 invariant tests for ``deep_hist_256_v1`` (I-08)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import torch

_IDEA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _IDEA_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ranker_core.core.config import ExperimentConfig
from ranker_core.core.registry import INPUT_MODULES
from ranker_core.guards.preflight import _check_g4_model_invariants
from ranker_core.models.head import build_model


def _load_plugin():
    plugin_path = _IDEA_DIR / "plugin.py"
    spec = importlib.util.spec_from_file_location("idea_plugin_deep_hist_256_v1", str(plugin_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_long_hist_batch(bsz: int = 3, m_max: int = 7, h_max: int = 160, seed: int = 13):
    gen = torch.Generator().manual_seed(seed)
    cm = torch.ones((bsz, m_max), dtype=torch.bool)
    cm[0, -2:] = False
    cm[1, -1:] = False
    hm = torch.ones((bsz, h_max), dtype=torch.bool)
    if h_max >= 20:
        hm[0, -10:] = False
    et = torch.ones((bsz, h_max), dtype=torch.long)
    if h_max > 130:
        # Place deep high-intent events (et=4,6,8,9) specifically at pos >= 128!
        et[:, 128:] = torch.randint(4, 10, (bsz, h_max - 128), generator=gen, dtype=torch.long)
    return {
        "C": torch.randn((bsz, m_max, 128), generator=gen, dtype=torch.float32),
        "H": torch.randn((bsz, h_max, 128), generator=gen, dtype=torch.float32),
        "U": torch.randn((bsz, 128), generator=gen, dtype=torch.float32),
        "f": torch.rand((bsz, m_max, 5), generator=gen, dtype=torch.float32),
        "cc": torch.randint(0, 12, (bsz, m_max), generator=gen, dtype=torch.long),
        "hc": torch.randint(0, 12, (bsz, h_max), generator=gen, dtype=torch.long),
        "et": et,
        "es": torch.randint(0, 8, (bsz, h_max), generator=gen, dtype=torch.long),
        "cm": cm,
        "hm": hm,
        "c_ok": cm.clone(),
        "h_ok": hm.clone(),
        "hi": torch.randint(1, 500, (bsz, h_max), generator=gen, dtype=torch.long),
        "ci": torch.randint(1, 500, (bsz, m_max), generator=gen, dtype=torch.long),
        "y": torch.zeros((bsz, m_max), dtype=torch.float32),
        "pos": torch.arange(m_max, dtype=torch.long)[None, :].expand(bsz, m_max).clone(),
        "rf": torch.ones((bsz,), dtype=torch.bool),
        "hour": torch.full((bsz,), 12.0, dtype=torch.float32),
        "day": torch.full((bsz,), 10.0, dtype=torch.float32),
    }


class TestDeepHist256V1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plugin = _load_plugin()

    def test_registration_step0_and_tail_sensitivity(self) -> None:
        self.assertIn("deep_hist_256_v1", INPUT_MODULES)
        torch.manual_seed(5)
        cfg = ExperimentConfig(
            tag="test_dh256",
            data={"feed_set": "synthetic", "feeds_all": False, "workers": 0},
            model={
                "arch": "slotsub",
                "family": "smoke",
                "d": 32,
                "heads": 4,
                "hist_layers": 1,
                "cand_layers": 1,
                "ta2": 16,
                "grad_ckpt": False,
                "extra_input_modules": ["deep_hist_256_v1"],
            },
            train={"device": "cpu", "stop_step": 2, "fp32_head": True},
        )
        model = build_model(cfg)
        mod = model.encoder.plugin_modules["deep_hist_256_v1"]
        batch = _make_long_hist_batch(bsz=3, m_max=7, h_max=160, seed=13)

        # Exact step-0 zero parity
        model.eval()
        enc = model.encoder(batch)
        dx0, l0 = mod(enc.x, batch, enc.ctx)
        self.assertIsNone(l0)
        self.assertEqual(float(dx0.abs().max().item()), 0.0)

        # Verify tail_128 scalar channels actually capture pos >= 128 deep events!
        sc = mod._compute_scalars_fp32(enc.ctx)
        self.assertGreater(float(sc[..., 10].abs().max().item()), 0.0)  # tdeep_mx non-zero!

        # Activate weights and verify ALL G4 invariants (including H>=160 & H==0)
        with torch.no_grad():
            mod.sc_fc2.weight.normal_(0.0, 0.05)
            mod.ta_fc2.weight.normal_(0.0, 0.05)
        checks = _check_g4_model_invariants(cfg, model, batch, pos_bias=None)
        for chk in checks:
            self.assertTrue(chk.passed, msg=f"{chk.name} failed: {chk.detail}")

        # Empty history (H=0) safety
        b0 = _make_long_hist_batch(bsz=2, m_max=5, h_max=0, seed=19)
        with torch.no_grad():
            out0 = model(b0)
        self.assertTrue(torch.isfinite(out0.score).all())


if __name__ == "__main__":
    unittest.main()
