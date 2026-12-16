"""Unit & 1+1 adversarial tests for cold_item_drop_v2 (I-11v2)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import torch

from ranker_core.core.config import (
    BehManifoldConfig,
    CausalConfig,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)
from ranker_core.core.types import CAUS_236
from ranker_core.models.head import build_model
from ranker_core.models.inputs import BehavioralEncoder

_PLUG_PATH = Path(__file__).resolve().parent / "plugin.py"
_SPEC = importlib.util.spec_from_file_location("_cold_item_drop_v2_plugin", _PLUG_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
COLD_CAUS_NAN_COLS = _MOD.COLD_CAUS_NAN_COLS
COLD_CAUS_ZERO_COLS = _MOD.COLD_CAUS_ZERO_COLS
EXTRA_COLD_SPEC = _MOD.EXTRA_COLD_SPEC
ColdItemDropV2InputModule = _MOD.ColdItemDropV2InputModule


def _load_v1_module():
    v1_path = Path(__file__).resolve().parents[1] / "cold_item_drop_v1" / "plugin.py"
    spec = importlib.util.spec_from_file_location("_cold_item_drop_v1_ref", v1_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_schema():
    names = list(COLD_CAUS_NAN_COLS) + list(COLD_CAUS_ZERO_COLS) + ["f5n_d", "f5n_dt", "f5_nlater", "fa_total"]
    return {"kept_col_names": names, "caus_dim": len(names)}


def _make_beh_batch(B: int = 2, M: int = 6, H: int = 8, d_c: int = 16, d_b1: int = 16, d_b2: int = 32):
    torch.manual_seed(42)
    cm = torch.ones((B, M), dtype=torch.bool)
    cm[1, -1] = False
    hm = torch.ones((B, H), dtype=torch.bool)
    c_ok = cm.clone()
    h_ok = hm.clone()
    Cn = torch.nn.functional.normalize(torch.randn((B, M, d_c)), dim=-1) * cm[..., None].float()
    Hn = torch.nn.functional.normalize(torch.randn((B, H, d_c)), dim=-1) * hm[..., None].float()
    cc = torch.randint(1, 8, (B, M))
    hc = torch.randint(1, 8, (B, H))
    f = torch.randn((B, M, 5))
    et = torch.randint(0, 6, (B, H))
    es = torch.randint(0, 6, (B, H))
    same_ch = (cc[:, :, None] == hc[:, None, :]) & h_ok[:, None, :]
    ok_cc = cm[:, :, None] & cm[:, None, :] & (~torch.eye(M, dtype=torch.bool)[None])
    same_cc = (cc[:, :, None] == cc[:, None, :]) & ok_cc

    cb1 = torch.nn.functional.normalize(torch.randn((B, M, d_b1)), dim=-1) * cm[..., None].float()
    hb1 = torch.nn.functional.normalize(torch.randn((B, H, d_b1)), dim=-1) * hm[..., None].float()
    cb2 = torch.nn.functional.normalize(torch.randn((B, M, d_b2)), dim=-1) * cm[..., None].float()
    hb2 = torch.nn.functional.normalize(torch.randn((B, H, d_b2)), dim=-1) * hm[..., None].float()

    cb1_ok = cm.clone()
    cb1_ok[0, 0] = False  # 1 real cold item
    cb2_ok = cb1_ok.clone()
    hb1_ok = hm.clone()
    hb2_ok = hm.clone()
    deg = torch.full((B, M), 5.0) * cb1_ok.float()

    batch = {
        "cm": cm,
        "hm": hm,
        "pos": torch.arange(M, dtype=torch.long)[None, :].expand(B, M).clone(),
        "y": torch.zeros((B, M), dtype=torch.float32),
        "beh": {
            "beh1": {"cb": cb1, "hb": hb1, "cb_ok": cb1_ok, "hb_ok": hb1_ok, "c_deg": deg},
            "beh2": {"cb": cb2, "hb": hb2, "cb_ok": cb2_ok, "hb_ok": hb2_ok, "c_deg": deg},
        },
    }
    batch["y"][:, 1] = 1.0
    return batch, dict(
        Cn=Cn, Hn=Hn, c_ok=c_ok, h_ok=h_ok, cm=cm, hm=hm, cc=cc, hc=hc, f=f, et=et, es=es,
        same_ch=same_ch, same_cc=same_cc, ok_cc=ok_cc,
    )


class TestColdItemDropV2(unittest.TestCase):
    def test_v2_preserves_beh_impute_targets_while_v1_destroys_them(self) -> None:
        """1+1 Adversarial Regression Test: p_cand=1.0 vs BehavioralEncoder(beh_impute=True)."""
        v1_mod = _load_v1_module()
        batch_base, enc_kw = _make_beh_batch()
        manifolds = (
            BehManifoldConfig(name="beh1", dim=16, dir_path="x", drop_feed=0.0, drop_indep=0.0, drop_row=0.0),
            BehManifoldConfig(name="beh2", dim=32, dir_path="y", drop_feed=0.0, drop_indep=0.0, drop_row=0.0),
        )
        torch.manual_seed(7)
        beh_enc = BehavioralEncoder(d=32, manifolds=manifolds, rep_attn=0, beh_impute=True)
        # BehavioralEncoder & BehImpute expect 128-d content embeddings Cn/Hn
        batch_base, enc_kw = _make_beh_batch(d_c=128)
        beh_enc.train()

        # Baseline (no cold drop): reference imp_loss on all warm raw_beh targets
        _, _, _, ctx_base, imp_base = beh_enc(batch=batch_base, **enc_kw)
        assert imp_base is not None
        self.assertGreater(float(imp_base.item()), 1e-4)
        self.assertGreater(int(ctx_base["beh_per_manifold"][0]["cb_ok"].sum().item()), 0)

        # Adversarial control (v1 with p_cand=1.0): zeroes cb_ok BEFORE raw_beh -> destroys imp_loss!
        m_v1 = v1_mod.ColdItemDropInputModule(d=32, p_cand=1.0).train()
        b_v1 = m_v1.pre_encode(batch_base)
        assert b_v1 is not None
        _, _, _, ctx_v1, imp_v1 = beh_enc(batch=b_v1, **enc_kw)
        assert imp_v1 is not None
        self.assertEqual(float(imp_v1.item()), 0.0)
        self.assertEqual(int(ctx_v1["beh_per_manifold"][0]["cb_ok"].sum().item()), 0)

        # Clean fix (v2 with p_cand=1.0): post_beh cb_ok == 0 (all warm candidates masked cold!),
        # YET raw_beh is 100% preserved so imp_loss is BIT-EXACT identical to baseline!
        m_v2 = ColdItemDropV2InputModule(d=32, p_cand=1.0).train()
        b_v2 = m_v2.pre_encode(batch_base)
        assert b_v2 is not None
        # Verify caller batch was NOT mutated and raw cb_ok stayed intact in b_v2
        self.assertTrue(torch.equal(b_v2["beh"]["beh1"]["cb_ok"], batch_base["beh"]["beh1"]["cb_ok"]))
        _, _, _, ctx_v2, imp_v2 = beh_enc(batch=b_v2, **enc_kw)
        assert imp_v2 is not None
        self.assertEqual(int(ctx_v2["beh_per_manifold"][0]["cb_ok"].sum().item()), 0)
        self.assertEqual(int(ctx_v2["beh_per_manifold"][1]["cb_ok"].sum().item()), 0)
        self.assertLess(abs(float(imp_v2.item()) - float(imp_base.item())), 1e-6)

        # In eval() mode, even a manually injected post_drop_mask MUST be ignored by BehavioralEncoder!
        beh_enc.eval()
        _, _, _, ctx_eval, _ = beh_enc(batch=b_v2, **enc_kw)
        self.assertTrue(torch.equal(ctx_eval["beh_per_manifold"][0]["cb_ok"], batch_base["beh"]["beh1"]["cb_ok"]))

    def test_causal_and_extra_masking_and_eval_bit_exact_noop(self) -> None:
        schema = _make_schema()
        C = schema["caus_dim"]
        mod = ColdItemDropV2InputModule(d=32, caus_schema=schema, p_cand=1.0)

        B, M = 2, 5
        cm = torch.ones((B, M), dtype=torch.bool)
        cb_ok = torch.tensor([[True, False, True, True, False], [True, True, True, True, True]])
        ca = torch.full((B, M, C), 2.5, dtype=torch.float32)
        ca[1].fill_(float("nan"))  # feed 1 simulates d<5 uncovered all-NaN feed
        ca_orig = ca.clone()

        extra = {
            nm: torch.full((B, M, dim), 3.0, dtype=torch.float32)
            for nm, (dim, _, _) in EXTRA_COLD_SPEC.items()
        }
        extra["semantic_ease"] = torch.full((B, M, 8), 7.0, dtype=torch.float32)
        batch = {
            "cm": cm,
            "beh": {"beh1": {"cb": torch.ones((B, M, 8)), "cb_ok": cb_ok, "c_deg": torch.ones((B, M))}},
            "ca": ca,
            "extra_feats": extra,
        }

        # eval() returns None (100% bit-exact no-op)
        mod.eval()
        self.assertIsNone(mod.pre_encode(batch, schema))

        # train() masks only warm rows on covered feeds; preserves future cols & d<5 & semantic_ease
        mod.train()
        out = mod.pre_encode(batch, schema)
        assert out is not None
        self.assertTrue(torch.equal(ca[~torch.isnan(ca)], ca_orig[~torch.isnan(ca_orig)]))  # caller unmutated

        ca_new = out["ca"]
        for j in mod.cold_nan_idx:
            self.assertTrue(torch.isnan(ca_new[0, 0, j]))  # warm -> NaN
            self.assertEqual(float(ca_new[0, 1, j].item()), 2.5)  # already cold -> untouched
        for j in mod.cold_zero_idx:
            self.assertEqual(float(ca_new[0, 0, j].item()), 0.0)  # warm -> 0.0
            self.assertEqual(float(ca_new[0, 1, j].item()), 2.5)
        # Future f5n_* cols MUST stay untouched
        for j in range(C - 4, C):
            self.assertEqual(float(ca_new[0, 0, j].item()), 2.5)
        # Uncovered d<5 feed 1 remains all-NaN
        self.assertTrue(torch.isnan(ca_new[1]).all())

        # Extra features exact NaN vs 0.0; semantic_ease untouched
        self.assertTrue(torch.equal(out["extra_feats"]["semantic_ease"], extra["semantic_ease"]))
        self.assertTrue(torch.isnan(out["extra_feats"]["live_fresh"][0, 0, 10]))
        self.assertEqual(float(out["extra_feats"]["live_fresh"][0, 0, 5].item()), 0.0)
        self.assertEqual(float(out["extra_feats"]["live_fresh"][0, 0, 0].item()), 3.0)

    def test_negative_controls_and_full_model_smoke(self) -> None:
        for bad_p in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ColdItemDropV2InputModule(d=32, p_cand=bad_p)

        cfg = ExperimentConfig(
            tag="smoke_i11v2",
            data=DataConfig(feed_set="synthetic", feeds_all=False, workers=0),
            causal=CausalConfig(enabled=True, blocks=CAUS_236, expected_caus_dim=236),
            model=ModelConfig(
                arch="slotsub",
                family="w7_ml",
                d=32,
                heads=4,
                cand_layers=1,
                hist_layers=1,
                grad_ckpt=False,
                beh_impute=True,
                extra_input_modules=("cold_item_drop_v2",),
                extra_input_kwargs={"cold_item_drop_v2": {"p_cand": 0.15}},
            ),
            train=TrainConfig(device="cpu"),
        )
        m = build_model(cfg)
        self.assertEqual(sum(p.numel() for p in m.encoder.plugin_modules["cold_item_drop_v2"].parameters()), 0)


if __name__ == "__main__":
    unittest.main()
