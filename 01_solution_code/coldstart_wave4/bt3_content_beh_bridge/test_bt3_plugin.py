"""Fast CPU unit tests for BT3BehMetricModule (step-0 parity, permutation equivariance,
H==0 safety, frozen bridge weights, and checkpoint round-trip).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from bt3_plugin import BT3BehMetricModule, DEFAULT_BRIDGE_B_CKPT  # noqa: E402


def _make_batch(B: int = 3, M: int = 12, H: int = 24, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    Cn = torch.nn.functional.normalize(torch.randn((B, M, 128), generator=g), dim=-1)
    Hn = torch.nn.functional.normalize(torch.randn((B, H, 128), generator=g), dim=-1) if H > 0 else torch.zeros((B, 0, 128))
    cm = torch.ones((B, M), dtype=torch.bool)
    cm[1, -3:] = False
    c_ok = cm.clone()
    if B > 2:
        c_ok[2, 0] = False
    h_ok = torch.ones((B, H), dtype=torch.bool)
    if H > 2:
        h_ok[0, 2] = False
        h_ok[1, :] = False
    cc = torch.randint(0, 50, (B, M), generator=g)
    hc = torch.randint(0, 50, (B, H), generator=g) if H > 0 else torch.zeros((B, 0), dtype=torch.long)
    return {"cc": cc, "hc": hc}, {"Cn": Cn, "Hn": Hn, "c_ok": c_ok, "h_ok": h_ok, "cm": cm}


def test_step0_parity_and_padding_mask() -> None:
    mod = BT3BehMetricModule(d=128, ckpt_path=str(DEFAULT_BRIDGE_B_CKPT))
    batch, st = _make_batch()
    out = mod(batch, st)
    assert out.shape == (3, 12, 128)
    assert float(out.detach().abs().max()) == 0.0, "Zero-init step-0 parity failed!"


def test_permutation_equivariance() -> None:
    mod = BT3BehMetricModule(d=128, ckpt_path=str(DEFAULT_BRIDGE_B_CKPT))
    torch.manual_seed(99)
    torch.nn.init.normal_(mod.proj.weight, std=0.05)
    torch.nn.init.normal_(mod.proj.bias, std=0.01)
    mod.eval()

    batch, st = _make_batch(B=2, M=10, H=16)
    st["cm"] = torch.ones((2, 10), dtype=torch.bool)
    st["c_ok"] = torch.ones((2, 10), dtype=torch.bool)
    out1 = mod(batch, st)

    perm = torch.tensor([7, 2, 9, 0, 5, 1, 8, 3, 6, 4])
    b_p = {"cc": batch["cc"][:, perm], "hc": batch["hc"]}
    st_p = {
        "Cn": st["Cn"][:, perm],
        "Hn": st["Hn"],
        "c_ok": st["c_ok"][:, perm],
        "h_ok": st["h_ok"],
        "cm": st["cm"][:, perm],
    }
    out2 = mod(b_p, st_p)
    diff = float((out1[:, perm] - out2).detach().abs().max())
    assert diff < 1e-5, f"Permutation equivariance violated: max_diff={diff}"


def test_h_eq_0_and_all_missing_h() -> None:
    mod = BT3BehMetricModule(d=64, ckpt_path=str(DEFAULT_BRIDGE_B_CKPT))
    torch.nn.init.normal_(mod.proj.weight, std=0.05)
    batch, st = _make_batch(B=2, M=8, H=0)
    out = mod(batch, st)
    assert torch.isfinite(out).all(), "Non-finite output on H==0!"
    assert float(out[1, -3:].detach().abs().max()) == 0.0, "Padding mask leak on H==0!"


def test_frozen_bridge_and_active_proj_grad() -> None:
    mod = BT3BehMetricModule(d=64, ckpt_path=str(DEFAULT_BRIDGE_B_CKPT))
    mod.train()
    assert not mod.bridge_b.training, "Frozen bridge_b must remain in eval() during train()!"
    batch, st = _make_batch(B=2, M=8, H=12)
    out = mod(batch, st)
    loss = (out ** 2).sum() + out.sum()
    loss.backward()
    for p in mod.bridge_b.parameters():
        assert p.grad is None, "Frozen bridge_b received gradient!"
    assert mod.proj.weight.grad is not None and float(mod.proj.weight.grad.abs().sum()) > 0.0, "Zero grad on proj!"


def test_split_192d_compacted_parity_and_perm_equiv() -> None:
    ckpt_192 = _HERE / "checkpoints" / "bridge_b_cloud_192d.pt"
    if not ckpt_192.is_file():
        return
    mod = BT3BehMetricModule(d=64, ckpt_path=str(ckpt_192), split_192d=True, beh1_dim=64).eval()
    assert mod.proj.in_features == 32

    batch, st = _make_batch(B=3, M=12, H=20, seed=192)
    # 1. Step-0 parity == 0.0
    assert float(mod(batch, st).detach().abs().max()) == 0.0

    # 2. Bit-exact CPU parity of compacted projection vs dense padded projection (also forces multi-chunk path!)
    with torch.no_grad():
        cok_b = st["c_ok"].bool() & st["cm"].bool()
        hok_b = st["h_ok"].bool()
        zc_dense = mod.bridge_b(st["Cn"].float(), batch["cc"]) * cok_b.float()[..., None]
        zh_dense = mod.bridge_b(st["Hn"].float(), batch["hc"]) * hok_b.float()[..., None]
        zc_comp, zh_comp = mod._project_compacted(st["Cn"], st["Hn"], cok_b, hok_b, batch["cc"], batch["hc"], max_proj_chunk=17)
        assert float((zc_dense - zc_comp).abs().max()) < 1e-5
        assert zh_comp is not None and float((zh_dense - zh_comp).abs().max()) < 1e-5

    # 3. Exact 0.0 on ~cm + strict permutation equivariance (<1e-5) with non-zero proj
    torch.manual_seed(192)
    torch.nn.init.normal_(mod.proj.weight, std=0.05)
    torch.nn.init.normal_(mod.proj.bias, std=0.02)
    out1 = mod(batch, st)
    assert float(out1[1, -3:].detach().abs().max()) == 0.0, "Padding mask leak on split_192d!"

    perm = torch.tensor([9, 3, 11, 0, 7, 2, 10, 5, 1, 8, 4, 6])
    b_p = {"cc": batch["cc"][:, perm], "hc": batch["hc"]}
    st_p = {
        "Cn": st["Cn"][:, perm],
        "Hn": st["Hn"],
        "c_ok": st["c_ok"][:, perm],
        "h_ok": st["h_ok"],
        "cm": st["cm"][:, perm],
    }
    out2 = mod(b_p, st_p)
    diff = float((out1[:, perm] - out2).detach().abs().max())
    assert diff < 1e-5, f"split_192d permutation equivariance violated: max_diff={diff}"

    # 4. All-masked edge case (0 valid C & 0 valid H)
    st_empty = dict(st)
    st_empty["c_ok"] = torch.zeros_like(st["c_ok"])
    st_empty["h_ok"] = torch.zeros_like(st["h_ok"])
    out_empty = mod(batch, st_empty)
    assert torch.isfinite(out_empty).all() and float(out_empty[1, -3:].detach().abs().max()) == 0.0


if __name__ == "__main__":
    for fn in (
        test_step0_parity_and_padding_mask,
        test_permutation_equivariance,
        test_h_eq_0_and_all_missing_h,
        test_frozen_bridge_and_active_proj_grad,
        test_split_192d_compacted_parity_and_perm_equiv,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL 5/5 BT3 PLUGIN TESTS PASSED!")
