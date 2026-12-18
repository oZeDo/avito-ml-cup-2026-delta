"""Run the preselected 16-of-35 WSP5 pilot at both All35 archive cutoffs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import codex_all35_physical_wsp as physical
import codex_all35_physical_wsp_eval as evaluator
import codex_branch_candidate as branch
import codex_coverage_horizons as horizon
import codex_wsp_all35_blend as blend
from codex_branch_weight_program import ScaledRanker
from codex_evaluate_frozen import zs
from codex_modern_stack_inputs import digest
from codex_quick_rank_screen import paired_delta
from codex_tie_metrics import tie_metrics
from common import Split


MODES = ("public", "private")
REPLAY = physical.REPLAY
OUT = physical.OUT


def prepare_inputs(split, mode):
    folder = horizon.shared.SENS[mode]
    receipt = horizon.shared.read(folder / "prepare.json")
    assert abs(receipt["coverage"] - horizon.shared.TARGET[mode]) < .0002
    values = np.load(folder / "stress.npy", mmap_mode="r")
    assert digest(values) == receipt["stress_sha"]
    return receipt, values


def variant_reference(tag, mode, split, receipt):
    cut, native, ref, proof = horizon.verified(tag, mode, split, receipt)
    recovered = cut if proof["native_exact"] else ref.astype("f8") + (cut.astype("f8") - native)
    return cut, recovered


def score(worker):
    start = perf_counter()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    split = Split("val")
    row_keys = physical.keys(split)
    profile = physical.profiles()
    program = REPLAY.sha(branch.FIT / "fit.json")
    reader = REPLAY.BlindVal("val", 256, caus=1).open()
    assert reader.c["pos"] is None and reader.c["tgt"] is None
    table = REPLAY.data.Table("val")
    sensor_slot = REPLAY.data.CAUS_BLOCKS.index("f5r")
    regular, keep = reader.ca[sensor_slot]
    specs = {mode: prepare_inputs(split, mode) for mode in MODES}
    assert all(digest(regular) == receipt["regular_sha"] for receipt, _ in specs.values())
    print("START", worker, torch.cuda.get_device_name(), flush=True)
    for tag in physical.PILOT[worker::2]:
        net, parent = physical.construct(tag)
        wrapped = ScaledRanker(net, profile).cuda().eval()
        dest = OUT / tag
        for mode, (receipt, values) in specs.items():
            reader.ca[sensor_slot] = values, keep
            pred = REPLAY.nn3_train.predict(wrapped, reader, table, cells=30000, aux=True, workers=0)
            raw, ref = variant_reference(tag, mode, split, receipt)
            assert pred.shape == (len(raw), 3) and np.isfinite(pred).all()
            parity = REPLAY.parity(np.ascontiguousarray(pred[:, 0]), raw, split.c_off)
            native = pred[:, 0]
            ref = ref.astype("f8")
            center = zs(ref, split)
            deltas = np.column_stack([zs(ref + (pred[:, i].astype("f8") - native), split) - center
                                      for i in (1, 2)])
            np.save(dest / f"{mode}.npy", deltas)
            branch.save(dest / f"{mode}.json", dict(
                tag=tag, mode=mode, keys=row_keys, parent=parent, parity=parity, delta_sha=digest(deltas),
                program_sha=program, reference=digest(ref), sensor_sha=receipt["stress_sha"],
            ))
            print("DONE", tag, mode, round(perf_counter() - start, 1), parity["exact"], flush=True)
        del net, wrapped


def evaluate():
    split = Split("val")
    days = (split.col("ts").astype("i8") + 10800) // 86400
    sep22 = np.datetime64("2026-09-22", "D").astype(int)
    users = split.col("user_id").astype("i8")
    users = np.where(users > 0, users, -1 - split.col("feed_id").astype("i8"))
    out = {}
    for mode in MODES:
        all35, clean = blend.archived_scores(split, mode)
        receipt, _ = prepare_inputs(split, mode)
        for tag in physical.EXISTING:
            _, recovered = variant_reference(tag, mode, split, receipt)
            prior = branch.read(branch.OUT / tag / "receipt.json")["domains"][mode]
            assert prior["native_ref"] == digest(np.asarray(recovered)), (tag, mode)
        _, corrections, exact = evaluator.family_deltas(split, mode, physical.PILOT)
        wsp5 = np.load(horizon.shared.ANCHORS[mode], mmap_mode="r") + branch.corrections(split, mode)[:, 0]
        scores = {"all35": all35, "wsp5": wsp5, "fitted": all35 + corrections[:, 0],
                  "permuted": all35 + corrections[:, 1]}
        metrics = {k: tie_metrics(split.col("c_target"), score, split.c_off).pessimistic
                   for k, score in scores.items()}
        masks = {"sep22": clean & (days == sep22), "sep24": clean & (days == sep22 + 2)}
        masks["pooled"] = masks["sep22"] | masks["sep24"]
        panels = {}
        for day, mask in masks.items():
            contrasts = (("fitted", "all35"), ("fitted", "permuted"), ("fitted", "wsp5"),
                         ("all35", "wsp5"))
            panels[day] = {
                "ndcg": {k: float(value[mask].mean()) for k, value in metrics.items()},
                **{f"{a}_minus_{b}": paired_delta((metrics[a] - metrics[b])[mask], users[mask])
                   for a, b in contrasts},
            }
            print(mode, day, {k: v["delta"] for k, v in panels[day].items() if k != "ndcg"}, flush=True)
        out[mode] = dict(panels=panels, exact=exact, coverage=receipt["coverage"],
                         stress_sha=receipt["stress_sha"])
    branch.save(OUT / "pilot_horizons.json", dict(edited=[*physical.EXISTING, *physical.PILOT], results=out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "evaluate"))
    parser.add_argument("worker", type=int, choices=(0, 1), nargs="?")
    args = parser.parse_args()
    if args.action == "score":
        score(args.worker)
    else:
        evaluate()
