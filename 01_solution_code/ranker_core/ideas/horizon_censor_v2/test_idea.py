"""Unit & physics-invariant test suite for idea ``horizon_censor_v2`` (I-02v2)."""

from __future__ import annotations

import copy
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
from ranker_core.core.registry import INPUT_MODULES
from ranker_core.data.synthetic import SYNTHETIC_BLOCK_COLUMNS


def _load_plugin():
    plugin_path = _IDEA_DIR / "plugin.py"
    spec = importlib.util.spec_from_file_location("idea_plugin_horizon_censor_v2", str(plugin_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_causal_schema():
    cols = (
        list(SYNTHETIC_BLOCK_COLUMNS["f5r"])
        + list(SYNTHETIC_BLOCK_COLUMNS["f5v2"])
        + list(SYNTHETIC_BLOCK_COLUMNS["p4live"])
        + list(SYNTHETIC_BLOCK_COLUMNS["v3kn"])
    )
    return {"kept_col_names": cols, "caus_dim": len(cols)}


def _make_causal_batch(schema: dict, *, bsz: int = 4, m_max: int = 8, seed: int = 77):
    gen = torch.Generator().manual_seed(seed)
    c_dim = int(schema["caus_dim"])
    idx = {nm: i for i, nm in enumerate(schema["kept_col_names"])}

    ca = torch.randn((bsz, m_max, c_dim), generator=gen, dtype=torch.float32)
    cm = torch.ones((bsz, m_max), dtype=torch.bool)
    cm[0, -2:] = False
    cm[1, -1:] = False

    # Realistic f5n_dt, f5l_dt (hours) & f5_nlater (always finite, 0.0 when nofut):
    #   cand 0: dt_n = 3h,   dt_l = 3h,   nlater = 1  (Case 3 for H >= 4h)
    #   cand 1: dt_n = 10h,  dt_l = 60h,  nlater = 4  (Case 2 when H in [10, 60))
    #   cand 2: dt_n = 80h,  dt_l = 120h, nlater = 3  (Case 1 when H < 80h)
    #   cand 3: dt_n = NaN,  dt_l = NaN,  nlater = 0  (naturally nofut)
    dt_n = torch.full((bsz, m_max), float("nan"), dtype=torch.float32)
    dt_l = torch.full((bsz, m_max), float("nan"), dtype=torch.float32)
    nlater = torch.zeros((bsz, m_max), dtype=torch.float32)
    dt_n[:, 0] = 3.0
    dt_l[:, 0] = 3.0
    nlater[:, 0] = 1.0
    dt_n[:, 1] = 10.0
    dt_l[:, 1] = 60.0
    nlater[:, 1] = 4.0
    dt_n[:, 2] = 80.0
    dt_l[:, 2] = 120.0
    nlater[:, 2] = 3.0
    dt_n[:, 4:] = 20.0
    dt_l[:, 4:] = 20.0
    nlater[:, 4:] = 2.0

    ca[:, :, idx["f5n_dt"]] = dt_n
    ca[:, :, idx["f5l_dt"]] = dt_l
    ca[:, :, idx["f5_nlater"]] = nlater
    ca[:, :, idx["f5n_d"]] = torch.where(torch.isfinite(dt_n), torch.full_like(dt_n, 0.25), float("nan"))
    ca[:, :, idx["f5l_d"]] = torch.where(torch.isfinite(dt_l), torch.full_like(dt_l, -0.50), float("nan"))
    ca[:, :, idx["f5max_d"]] = torch.where(torch.isfinite(dt_l), torch.full_like(dt_l, 0.90), float("nan"))
    ca[:, :, idx["f5min_d"]] = torch.where(torch.isfinite(dt_l), torch.full_like(dt_l, -0.80), float("nan"))
    ca[:, :, idx["f5n2_d"]] = torch.where(torch.isfinite(dt_l), torch.full_like(dt_l, 0.10), float("nan"))
    ca[:, :, idx["f5v2_stay_floor"]] = torch.where(torch.isfinite(dt_n), torch.zeros_like(dt_n), float("nan"))
    ca[:, :, idx["f5v2_comb_sgn_nofut"]] = torch.where(~torch.isfinite(dt_n), torch.ones_like(dt_n), float("nan"))
    ca[:, :, idx["f5v2_comb_pd_nofut"]] = torch.where(~torch.isfinite(dt_n), torch.full_like(dt_n, 0.4), float("nan"))

    # Realistic monotonic feed-level future activity counters (6h <= 24h <= 48h <= total)
    ca[:, :, idx["fa_6h"]] = 2000.0
    ca[:, :, idx["fa_24h"]] = 5000.0
    ca[:, :, idx["fa_48h"]] = 9000.0
    ca[:, :, idx["fa_total"]] = 36000.0

    f = torch.randn((bsz, m_max, 5), generator=gen, dtype=torch.float32)
    x = torch.randn((bsz, m_max, 32), generator=gen, dtype=torch.float32)
    # Feed 0 has short H_true = 6h (late train), feeds 1..3 have long H_true = 150h
    horizon_h = torch.tensor([6.0, 150.0, 150.0, 150.0][:bsz], dtype=torch.float32)
    batch = {
        "cm": cm,
        "ca": ca,
        "f": f,
        "horizon_h": horizon_h,
        "day": torch.tensor([13, 6, 7, 8][:bsz], dtype=torch.long),
        "hour": torch.tensor([18.0, 12.0, 12.0, 12.0][:bsz], dtype=torch.float32),
    }
    return x, batch, idx


class TestIdeaHorizonCensorV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plugin = _load_plugin()
        cls.schema = _make_causal_schema()

    def test_registered(self) -> None:
        self.assertIn("horizon_censor_v2", INPUT_MODULES)
        mod = INPUT_MODULES.create("horizon_censor_v2", d=32, caus_schema=self.schema)
        self.assertIsInstance(mod, self.plugin.HorizonCensorV2InputModule)
        self.assertEqual(mod.N_FEAT, 22)

    def test_zero_init_step0_parity(self) -> None:
        mod = INPUT_MODULES.create("horizon_censor_v2", d=32, caus_schema=self.schema)
        mod.eval()
        x, batch, _ = _make_causal_batch(self.schema)
        ca_out, pre = mod.transform_causal(batch["ca"], batch)
        self.assertIs(ca_out, batch["ca"])
        dx, aux = mod(x, batch, {"pre_horizon_censor_v2": pre})
        self.assertIsNone(aux)
        self.assertEqual(dx.shape, x.shape)
        self.assertEqual(float(dx.abs().max().item()), 0.0)

    def test_exact_v2_censoring_finite_nlater_fa_cap_and_zero_future_peek(self) -> None:
        torch.manual_seed(0)
        # Force deterministic H_samp = 24.0h on all feeds to test Case 1 / 2 / 3 & fa_* capping.
        mod = INPUT_MODULES.create(
            "horizon_censor_v2",
            d=32,
            caus_schema=self.schema,
            h_min_h=24.0,
            h_short_max_h=24.0,
            h_test_max_h=24.0,
            p_short_tail=0.0,
            p_test_uniform=1.0,
            p_long_keep=0.0,
            pool_drop_short_p=0.0,
        )
        mod.train()
        _, batch, idx = _make_causal_batch(self.schema)
        ca_orig = batch["ca"].clone()
        ca_cens, pre = mod.transform_causal(batch["ca"], batch)

        # Never mutates caller tensor in-place.
        self.assertTrue(torch.equal(torch.nan_to_num(batch["ca"]), torch.nan_to_num(ca_orig)))

        # Feed 0 (H_true=6h) -> H_eff = min(6, 24) = 6h (uncensored!), Feed 1 (H_true=150h) -> H_eff = 24h (censored!).
        self.assertAlmostEqual(float(pre["H_eff"][0].item()), 6.0, places=5)
        self.assertAlmostEqual(float(pre["H_eff"][1].item()), 24.0, places=5)

        # Feed 1 (H_eff=24h):
        #   cand 0 (dt_n=3, dt_l=3, nlater=1): Case 3 -> untouched!
        self.assertAlmostEqual(float(ca_cens[1, 0, idx["f5n_d"]].item()), 0.25, places=5)
        self.assertAlmostEqual(float(ca_cens[1, 0, idx["f5l_dt"]].item()), 3.0, places=5)
        self.assertAlmostEqual(float(ca_cens[1, 0, idx["f5_nlater"]].item()), 1.0, places=5)
        #   cand 1 (dt_n=10 <= 24 < dt_l=60, nlater=4): Case 2 -> f5l_d=f5n_d, f5l_dt=f5n_dt=10 (FINITE!), f5_nlater=1.0 (FINITE!), f5n2_d=NaN!
        self.assertAlmostEqual(float(ca_cens[1, 1, idx["f5n_d"]].item()), 0.25, places=5)
        self.assertAlmostEqual(float(ca_cens[1, 1, idx["f5l_d"]].item()), 0.25, places=5)
        self.assertAlmostEqual(float(ca_cens[1, 1, idx["f5max_d"]].item()), 0.25, places=5)
        self.assertAlmostEqual(float(ca_cens[1, 1, idx["f5min_d"]].item()), 0.25, places=5)
        self.assertAlmostEqual(float(ca_cens[1, 1, idx["f5l_dt"]].item()), 10.0, places=5)
        self.assertAlmostEqual(float(ca_cens[1, 1, idx["f5_nlater"]].item()), 1.0, places=5)
        self.assertTrue(torch.isnan(ca_cens[1, 1, idx["f5n2_d"]]).item())
        #   cand 2 (dt_n=80 > 24, nlater=3): Case 1 -> 15 future cols NaN, AND f5_nlater == 0.0 (STRICTLY FINITE, ZERO NaN SIDE-CHANNEL!)
        self.assertTrue(torch.isnan(ca_cens[1, 2, idx["f5n_d"]]).item())
        self.assertTrue(torch.isnan(ca_cens[1, 2, idx["f5l_dt"]]).item())
        self.assertTrue(torch.isnan(ca_cens[1, 2, idx["f5v2_stay_floor"]]).item())
        self.assertTrue(torch.isfinite(ca_cens[1, 2, idx["f5_nlater"]]).item())
        self.assertAlmostEqual(float(ca_cens[1, 2, idx["f5_nlater"]].item()), 0.0, places=5)

        # Zero-leak nofut guard: feed 1 was synthetically censored -> nofut NaN; feed 0 was NOT -> preserved!
        self.assertTrue(torch.isnan(ca_cens[1, 3, idx["f5v2_comb_sgn_nofut"]]).item())
        self.assertAlmostEqual(float(ca_cens[0, 3, idx["f5v2_comb_sgn_nofut"]].item()), 1.0, places=5)

        # Physics-consistent fa_* capping at H_eff = 24h on feed 1 (original fa_6h=2k, 24h=5k, 48h=9k, total=36k):
        # At H_eff=24h: fa_6h=2000, fa_24h=5000, fa_48h=5000, fa_total=5000!
        self.assertAlmostEqual(float(ca_cens[1, 0, idx["fa_6h"]].item()), 2000.0, places=3)
        self.assertAlmostEqual(float(ca_cens[1, 0, idx["fa_24h"]].item()), 5000.0, places=3)
        self.assertAlmostEqual(float(ca_cens[1, 0, idx["fa_48h"]].item()), 5000.0, places=3)
        self.assertAlmostEqual(float(ca_cens[1, 0, idx["fa_total"]].item()), 5000.0, places=3)
        # Feed 0 was NOT synthetically censored -> fa_total untouched (36000)!
        self.assertAlmostEqual(float(ca_cens[0, 0, idx["fa_total"]].item()), 36000.0, places=3)

        # Zero future peek proof: perturbing dt_l=60->110 & nlater=4->50 on cand 1 (past H_eff=24h)
        # MUST produce BIT-EXACT 0.0 change in ca_cens AND forward output!
        with torch.no_grad():
            mod.gate_proj.weight.normal_(0.0, 0.2)
            mod.gate_proj.bias.normal_(0.0, 0.1)
        batch2 = copy.deepcopy(batch)
        batch2["ca"][:, 1, idx["f5l_dt"]] = 110.0
        batch2["ca"][:, 1, idx["f5_nlater"]] = 50.0
        batch2["ca"][:, 2, idx["f5n_d"]] = -0.99
        batch2["ca"][:, 2, idx["f5_nlater"]] = 99.0
        x_in = torch.randn((4, 8, 32))
        ca_c1, pre1 = mod.transform_causal(batch["ca"], batch)
        ca_c2, pre2 = mod.transform_causal(batch2["ca"], batch2)
        self.assertTrue(torch.equal(torch.nan_to_num(ca_c1[1], nan=-999.0), torch.nan_to_num(ca_c2[1], nan=-999.0)))
        dx1, _ = mod(x_in, batch, {"pre_horizon_censor_v2": pre1})
        dx2, _ = mod(x_in, batch2, {"pre_horizon_censor_v2": pre2})
        self.assertEqual(float((dx1[1] - dx2[1]).abs().max().item()), 0.0)

    def test_p_long_keep_exact_uncensored_preserves_nofut_and_fa(self) -> None:
        # With p_long_keep = 1.0, EVERY feed (even H_true = 192h!) MUST stay bit-exact uncensored!
        mod = INPUT_MODULES.create(
            "horizon_censor_v2",
            d=32,
            caus_schema=self.schema,
            p_short_tail=0.0,
            p_test_uniform=0.0,
            p_long_keep=1.0,
        )
        mod.train()
        _, batch, idx = _make_causal_batch(self.schema)
        batch["horizon_h"] = torch.full((4,), 192.0, dtype=torch.float32)
        ca_out, pre = mod.transform_causal(batch["ca"], batch)
        self.assertEqual(pre["censored_feed_frac"], 0.0)
        self.assertEqual(pre["censored_frac"], 0.0)
        self.assertTrue(torch.equal(torch.nan_to_num(ca_out, nan=-999.0), torch.nan_to_num(batch["ca"], nan=-999.0)))
        # f5v2_comb_sgn_nofut preserved on cand 3 across all feeds!
        self.assertAlmostEqual(float(ca_out[2, 3, idx["f5v2_comb_sgn_nofut"]].item()), 1.0, places=5)
        self.assertAlmostEqual(float(ca_out[2, 0, idx["fa_total"]].item()), 36000.0, places=3)

    def test_336h_train_raw_horizon_uncensored_keep_and_fa_denominator(self) -> None:
        # 1. With p_long_keep = 1.0 on 14-day train horizons (up to 336h), rows with
        #    f5n_dt=250h / f5l_dt=300h MUST stay bit-exact uncensored (no 192h clamping!),
        #    survival ratios MUST use raw 336h, and log_h/RBF MUST clamp at 192h on nofut rows.
        torch.manual_seed(3)
        mod_keep = INPUT_MODULES.create(
            "horizon_censor_v2",
            d=32,
            caus_schema=self.schema,
            p_short_tail=0.0,
            p_test_uniform=0.0,
            p_long_keep=1.0,
            max_eval_horizon_h=192.0,
        )
        with torch.no_grad():
            mod_keep.gate_proj.weight.normal_(0.0, 0.25)
            mod_keep.gate_proj.bias.normal_(0.0, 0.1)
        mod_keep.train()

        x, batch, idx = _make_causal_batch(self.schema, bsz=4, m_max=8)
        batch["horizon_h"] = torch.tensor([336.0, 300.0, 240.0, 192.0], dtype=torch.float32)
        batch["ca"][:, 0, idx["f5n_dt"]] = 250.0
        batch["ca"][:, 0, idx["f5l_dt"]] = 300.0
        batch["ca"][:, 0, idx["f5_nlater"]] = 5.0
        batch["ca"][:, :, idx["fa_48h"]] = 9000.0
        batch["ca"][:, :, idx["fa_total"]] = 55000.0

        ca_out, pre = mod_keep.transform_causal(batch["ca"], batch)
        self.assertEqual(pre["censored_frac"], 0.0)
        self.assertEqual(pre["censored_feed_frac"], 0.0)
        self.assertAlmostEqual(float(pre["H_true"][0].item()), 336.0, places=4)
        self.assertAlmostEqual(float(pre["H_eff"][0].item()), 336.0, places=4)
        self.assertTrue(torch.equal(torch.nan_to_num(ca_out, nan=-999.0), torch.nan_to_num(batch["ca"], nan=-999.0)))
        self.assertAlmostEqual(float(ca_out[0, 0, idx["f5n_dt"]].item()), 250.0, places=4)
        self.assertAlmostEqual(float(ca_out[0, 0, idx["f5l_dt"]].item()), 300.0, places=4)
        self.assertAlmostEqual(float(ca_out[0, 0, idx["f5_nlater"]].item()), 5.0, places=4)
        self.assertAlmostEqual(float(ca_out[0, 3, idx["f5v2_comb_sgn_nofut"]].item()), 1.0, places=4)
        self.assertAlmostEqual(float(ca_out[0, 0, idx["fa_total"]].item()), 55000.0, places=2)

        # Survival features use raw 336h denominator (f5l_dt=300 vs 336 differs on feed 0 cand 0),
        # while nofut row (cand 3, has_f5n=0) has bit-exact identical encoding between 336h and 192h.
        batch_dt336 = copy.deepcopy(batch)
        batch_dt336["ca"][:, 0, idx["f5l_dt"]] = 336.0
        _, pre_dt300 = mod_keep.transform_causal(batch["ca"], batch)
        _, pre_dt336 = mod_keep.transform_causal(batch_dt336["ca"], batch_dt336)
        dx_dt300, _ = mod_keep(x, batch, {"pre_horizon_censor_v2": pre_dt300})
        dx_dt336, _ = mod_keep(x, batch_dt336, {"pre_horizon_censor_v2": pre_dt336})
        self.assertGreater(float((dx_dt300[0, 0] - dx_dt336[0, 0]).abs().max().item()), 1e-4)

        batch_192 = copy.deepcopy(batch)
        batch_192["horizon_h"] = torch.full((4,), 192.0, dtype=torch.float32)
        _, pre_192 = mod_keep.transform_causal(batch_192["ca"], batch_192)
        dx_192, _ = mod_keep(x, batch_192, {"pre_horizon_censor_v2": pre_192})
        self.assertEqual(float((dx_dt300[0, 3] - dx_192[0, 3]).abs().max().item()), 0.0)

        # 2. Forced censoring to H_eff = 96h on H_true = 336h uses raw 336h in _censor_fa_columns:
        #    fa_total = 9000 + (55000 - 9000) * (96 - 48) / (336 - 48) = 16666.67 (NOT 24333.33).
        mod_cens = INPUT_MODULES.create(
            "horizon_censor_v2",
            d=32,
            caus_schema=self.schema,
            h_min_h=96.0,
            h_short_max_h=96.0,
            h_test_max_h=96.0,
            p_short_tail=0.0,
            p_test_uniform=1.0,
            p_long_keep=0.0,
            max_eval_horizon_h=192.0,
        )
        mod_cens.train()
        ca_c96, _ = mod_cens.transform_causal(batch["ca"], batch)
        expected_fa_total = 9000.0 + (55000.0 - 9000.0) * (96.0 - 48.0) / (336.0 - 48.0)
        self.assertAlmostEqual(float(ca_c96[0, 0, idx["fa_total"]].item()), expected_fa_total, places=0)
        self.assertTrue(torch.isnan(ca_c96[0, 0, idx["f5n_dt"]]).item())
        self.assertAlmostEqual(float(ca_c96[0, 0, idx["f5_nlater"]].item()), 0.0, places=5)

    def test_uncovered_all_nan_d0_4_feed_outputs_exact_zero(self) -> None:
        torch.manual_seed(5)
        mod = INPUT_MODULES.create("horizon_censor_v2", d=32, caus_schema=self.schema)
        with torch.no_grad():
            mod.gate_proj.weight.normal_(0.0, 0.3)
            mod.gate_proj.bias.normal_(0.0, 0.1)
        mod.eval()
        x, batch, _ = _make_causal_batch(self.schema, bsz=2)
        batch["ca"][0].fill_(float("nan"))
        _, pre = mod.transform_causal(batch["ca"], batch)
        dx, _ = mod(x, batch, {"pre_horizon_censor_v2": pre})
        self.assertEqual(float(dx[0].abs().max().item()), 0.0)
        self.assertGreater(float(dx[1, batch["cm"][1]].abs().max().item()), 0.0)

    def test_permutation_batch_invariance_and_deepcopy(self) -> None:
        torch.manual_seed(13)
        mod = INPUT_MODULES.create("horizon_censor_v2", d=32, caus_schema=self.schema)
        with torch.no_grad():
            mod.gate_proj.weight.normal_(0.0, 0.25)
            mod.gate_proj.bias.normal_(0.0, 0.1)
        mod.eval()

        x, batch, _ = _make_causal_batch(self.schema, bsz=3, m_max=8)
        _, pre = mod.transform_causal(batch["ca"], batch)
        dx_orig, _ = mod(x, batch, {"pre_horizon_censor_v2": pre})

        perm = torch.tensor([5, 2, 0, 7, 1, 6, 3, 4], dtype=torch.long)
        b_perm = {
            "cm": batch["cm"][:, perm],
            "ca": batch["ca"][:, perm, :],
            "f": batch["f"][:, perm, :],
            "horizon_h": batch["horizon_h"],
            "day": batch["day"],
            "hour": batch["hour"],
        }
        _, pre_p = mod.transform_causal(b_perm["ca"], b_perm)
        dx_perm, _ = mod(x[:, perm, :], b_perm, {"pre_horizon_censor_v2": pre_p})
        self.assertLess(float((dx_perm - dx_orig[:, perm, :]).abs().max().item()), 1e-6)

        singles = []
        for i in range(3):
            b_i = {k: v[i : i + 1] for k, v in batch.items()}
            _, pre_i = mod.transform_causal(b_i["ca"], b_i)
            dx_i, _ = mod(x[i : i + 1], b_i, {"pre_horizon_censor_v2": pre_i})
            singles.append(dx_i)
        self.assertLess(float((dx_orig - torch.cat(singles, dim=0)).abs().max().item()), 1e-6)

        self.assertEqual(float(dx_orig[~batch["cm"]].abs().max().item()), 0.0)

        cloned = copy.deepcopy(mod)
        dx_c, _ = cloned(x, batch, {"pre_horizon_censor_v2": pre})
        self.assertEqual(float((dx_orig - dx_c).abs().max().item()), 0.0)
        reloaded = INPUT_MODULES.create("horizon_censor_v2", d=32, caus_schema=self.schema)
        reloaded.load_state_dict(mod.state_dict(), strict=True)
        reloaded.eval()
        dx_r, _ = reloaded(x, batch, {"pre_horizon_censor_v2": pre})
        self.assertEqual(float((dx_orig - dx_r).abs().max().item()), 0.0)

    def test_gradient_flow_and_zero_pad_leak(self) -> None:
        torch.manual_seed(17)
        mod = INPUT_MODULES.create("horizon_censor_v2", d=32, caus_schema=self.schema)
        mod.train()
        x, batch, _ = _make_causal_batch(self.schema, bsz=3, m_max=8)
        batch["ca"] = batch["ca"].clone().requires_grad_(True)
        batch["f"] = batch["f"].clone().requires_grad_(True)
        ca_c, pre = mod.transform_causal(batch["ca"], batch)
        dx, _ = mod(x, batch, {"pre_horizon_censor_v2": pre})
        loss = (dx * x).sum() + (torch.nan_to_num(ca_c) * batch["cm"][..., None].float()).sum() * 0.01
        loss.backward()
        self.assertIsNotNone(mod.gate_proj.weight.grad)
        self.assertGreater(float(mod.gate_proj.weight.grad.abs().sum().item()), 0.0)
        self.assertEqual(float(batch["f"].grad[~batch["cm"]].abs().max().item()), 0.0)
        self.assertEqual(float(batch["ca"].grad[~batch["cm"]].abs().max().item()), 0.0)

    def test_end_to_end_ranker_model_and_survival_sensitivity(self) -> None:
        from ranker_core.core.types import BASE_CORE_BLOCKS, CAUS_DROP_DEFAULT
        from ranker_core.models.head import build_model

        torch.manual_seed(29)
        base_cols = [
            c
            for blk in BASE_CORE_BLOCKS
            for c in SYNTHETIC_BLOCK_COLUMNS[blk]
            if c not in CAUS_DROP_DEFAULT
        ]
        full_cols = base_cols + list(self.schema["kept_col_names"])
        full_schema = {"kept_col_names": full_cols, "caus_dim": len(full_cols)}
        c_dim = int(full_schema["caus_dim"])
        cfg = ExperimentConfig(
            tag="test_e2e_horizon_censor_v2",
            data={"feed_set": "synthetic", "feeds_all": False, "workers": 0},
            causal={
                "enabled": True,
                "blocks": ("f5r", "f5v2", "p4live", "v3kn"),
                "expected_caus_dim": c_dim,
                "prv_drop": 0.0,
                "bd_p": 0.0,
            },
            model={
                "arch": "diff",
                "family": "smoke",
                "d": 32,
                "heads": 4,
                "hist_layers": 1,
                "cand_layers": 1,
                "ta2": 0,
                "grad_ckpt": False,
                "extra_input_modules": ("horizon_censor_v2",),
                "extra_input_kwargs": {
                    "horizon_censor_v2": {
                        "h_min_h": 24.0,
                        "h_short_max_h": 24.0,
                        "h_test_max_h": 24.0,
                        "p_short_tail": 0.0,
                        "p_test_uniform": 1.0,
                        "p_long_keep": 0.0,
                        "pool_drop_short_p": 0.0,
                        "hidden": 32,
                    }
                },
            },
            train={"device": "cpu", "stop_step": 2, "fp32_head": True},
        )
        model = build_model(cfg, caus_schema=full_schema).to("cpu")
        mod = model.encoder.plugin_modules["horizon_censor_v2"]

        _, c_batch, _ = _make_causal_batch(full_schema, bsz=3, m_max=8, seed=91)
        bsz, m_max = c_batch["cm"].shape
        h_max = 6
        gen = torch.Generator().manual_seed(92)
        hm = torch.ones((bsz, h_max), dtype=torch.bool)
        hm[0, -1] = False
        full_batch = {
            **c_batch,
            "hm": hm,
            "c_ok": c_batch["cm"].clone(),
            "h_ok": hm.clone(),
            "C": torch.randn((bsz, m_max, 128), generator=gen),
            "H": torch.randn((bsz, h_max, 128), generator=gen),
            "U": torch.randn((bsz, 128), generator=gen),
            "cc": torch.randint(0, 16, (bsz, m_max), generator=gen),
            "hc": torch.randint(0, 16, (bsz, h_max), generator=gen),
            "ci": torch.randint(1, 50, (bsz, m_max), generator=gen),
            "hi": torch.randint(1, 50, (bsz, h_max), generator=gen),
            "et": torch.randint(0, 8, (bsz, h_max), generator=gen),
            "es": torch.randint(0, 5, (bsz, h_max), generator=gen),
            "rf": torch.tensor([True, False, True], dtype=torch.bool),
        }

        called = {"count": 0}
        orig_tc = mod.transform_causal

        def _spy_tc(ca_arg, b_arg):
            called["count"] += 1
            return orig_tc(ca_arg, b_arg)

        mod.transform_causal = _spy_tc  # type: ignore[assignment]
        try:
            model.train()
            out_tr = model(full_batch)
            self.assertEqual(called["count"], 1)
            self.assertEqual(out_tr.score.dtype, torch.float32)
            self.assertTrue(torch.isfinite(out_tr.score).all())
            out_tr.score.sum().backward()
            self.assertIsNotNone(mod.gate_proj.weight.grad)
            self.assertGreater(float(mod.gate_proj.weight.grad.abs().sum().item()), 0.0)

            with torch.no_grad():
                mod.gate_proj.weight.normal_(0.0, 0.3)
                mod.gate_proj.bias.normal_(0.0, 0.1)
            model.eval()
            ca_before = full_batch["ca"].clone()
            with torch.no_grad():
                b_short = {**full_batch, "horizon_h": torch.full((bsz,), 4.0)}
                b_long = {**full_batch, "horizon_h": torch.full((bsz,), 72.0)}
                s_short = model(b_short).score
                s_long = model(b_long).score
            self.assertTrue(torch.equal(torch.nan_to_num(full_batch["ca"]), torch.nan_to_num(ca_before)))
            self.assertGreater(float((s_short - s_long).abs().max().item()), 1e-4)
        finally:
            mod.transform_causal = orig_tc  # type: ignore[assignment]

    def test_preflight_invariants_when_available(self) -> None:
        from ranker_core.guards.preflight import run_preflight

        cfg = ExperimentConfig(
            tag="test_horizon_censor_v2",
            data={"feed_set": "synthetic", "feeds_all": False, "workers": 0},
            model={"family": "smoke", "d": 32, "heads": 4, "cand_layers": 1, "grad_ckpt": False},
            train={"device": "cpu", "stop_step": 2},
        )
        report = run_preflight(cfg, run_model_invariants=False, check_hardware=False)
        self.assertTrue(report.passed, msg=str(report))


if __name__ == "__main__":
    unittest.main()
