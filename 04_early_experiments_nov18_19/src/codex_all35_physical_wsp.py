"""Apply the sealed WSP5 branch edits to all 35 S5 models at fixed ensemble weights."""

import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import codex_branch_candidate as branch
from codex_branch_weight_program import BRANCHES, ScaledRanker
from codex_evaluate_frozen import zs
from codex_modern_stack_inputs import digest
from codex_v20a_horizons import source
from common import Split


REPLAY = branch.replay
OUT = REPLAY.W / "codex_all35_physical_wsp_v1"
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "server" / "codex_all35_manifest.json"
MEMBERS = json.loads(MANIFEST.read_text())["recipe"]
EXISTING = REPLAY.TAGS
EXTRA = [tag for group in itertools.zip_longest(*[[t for t in MEMBERS if t.startswith(f"s5_g{family}") 
                                                  and t not in EXISTING] for family in (2, 6, 8)])
         for tag in group if tag is not None]
WEIGHT = .30 / 35
PILOT = EXTRA[:8]
assert len(MEMBERS) == 35 and len(EXTRA) == 27 and set(EXISTING).issubset(MEMBERS)


def keys(dataset):
    return [digest(dataset.col("feed_id")), digest(dataset.col("c_item")), digest(dataset.c_off)]


def profiles():
    plan = branch.read(branch.FIT / "fit.json")
    assert tuple(branch.read(branch.FIT / "plan.json")["spec"]["branches"]) == BRANCHES
    profile = np.vstack([np.zeros(5), plan["coefficients"], plan["placebo"]])
    np.testing.assert_array_equal(profile[2], np.roll(profile[1], 1))
    return profile


def construct(tag):
    checkpoint = REPLAY.W / f"nn_{tag}_last.pt"
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ck["args"]
    log = branch.read(REPLAY.W / f"nn_{tag}_log.json")
    assert cfg == log["args"] and cfg["tag"] == tag and cfg["arch"] == "v3" and cfg["caus"] == 1
    assert ck["step"] == log["final"]["step"] and cfg["hist_max"] == 256 and cfg["ema"] > 0
    assert REPLAY.data.CAUS_EXTRA == ["f5r"] and REPLAY.data.caus_dim() == 139
    net, _ = REPLAY.construct_exact_cpu(REPLAY.capture_args(["--tag", tag]) | cfg)
    net.load_state_dict(ck["model"], strict=True)
    return net.cuda().eval(), REPLAY.sha(checkpoint)


def member_reference(tag, dataset):
    if dataset.name == "val":
        return source(tag)
    raw = np.load(REPLAY.W / f"nn_{tag}L_test.npy", mmap_mode="r")
    return np.ascontiguousarray(raw[:, 0] if raw.ndim == 2 else raw)


def score(shard, mode, *, pilot=False):
    start = perf_counter()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    members = (PILOT if pilot else EXTRA)[shard::4]
    env = "test" if mode == "test" else "val"
    dataset = Split(env)
    row_keys = keys(dataset)
    profile = profiles()
    if mode == "test":
        profile = profile[:2]
    program = REPLAY.sha(branch.FIT / "fit.json")
    print("START", shard, mode, torch.cuda.get_device_name(), members, flush=True)
    reader = REPLAY.BlindVal(env, 256, caus=1).open()
    assert reader.c["pos"] is None and reader.c["tgt"] is None
    table = REPLAY.data.Table(env)
    for tag in members:
        dest = OUT / tag
        dest.mkdir(exist_ok=True, parents=True)
        receipt = dest / f"{mode}.json"
        if receipt.exists():
            record = branch.read(receipt)
            assert record["keys"] == row_keys and record["program_sha"] == program
            assert record["delta_sha"] == digest(np.load(dest / f"{mode}.npy", mmap_mode="r"))
            print("REUSE", tag, mode, flush=True)
            continue
        net, parent = construct(tag)
        wrapped = ScaledRanker(net, profile).cuda().eval()
        pred = REPLAY.nn3_train.predict(wrapped, reader, table, cells=30000, aux=True, workers=0)
        ref = member_reference(tag, dataset)
        assert pred.shape == (len(ref), len(profile)) and np.isfinite(pred).all()
        native = np.ascontiguousarray(pred[:, 0])
        parity = REPLAY.parity(native, ref, dataset.c_off)
        ref = ref.astype("f8")
        center = zs(ref, dataset)
        corrections = np.column_stack([
            zs(ref + (pred[:, i].astype("f8") - native), dataset) - center
            for i in range(1, len(profile))
        ])
        assert np.isfinite(corrections).all() and np.any(corrections)
        np.save(dest / f"{mode}.npy", corrections)
        branch.save(receipt, dict(tag=tag, mode=mode, keys=row_keys, parent=parent, native=digest(ref),
                                  parity=parity, delta_sha=digest(corrections), program_sha=program))
        print("DONE", tag, mode, round(perf_counter() - start, 1), parity["exact"], flush=True)
        del wrapped, net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("ordinary", "test", "pilot-test"))
    parser.add_argument("shard", type=int, choices=range(4))
    args = parser.parse_args()
    pilot = args.mode == "pilot-test"
    score(args.shard, "test" if pilot else args.mode, pilot=pilot)
