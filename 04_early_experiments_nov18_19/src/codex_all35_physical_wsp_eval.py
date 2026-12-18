"""Evaluate the physical All35 edit and assemble its gated TEST artifact."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

import codex_all35_physical_wsp as physical
import codex_branch_candidate as branch
import codex_three_parquet_forensics as files
import codex_wsp_all35_blend as blend
from codex_modern_stack_inputs import digest
from codex_quick_rank_screen import paired_delta
from codex_tie_metrics import tie_metrics
from common import Split, ndcg_groups


OUT = physical.OUT
NAME = "sub_all35_wsp5_physical_20261119.parquet"


def family_deltas(dataset, mode, extra):
    columns = 1 if mode == "test" else 2
    program = physical.REPLAY.sha(branch.FIT / "fit.json")
    row_keys = physical.keys(dataset)
    delta = np.zeros((dataset.c_off[-1], columns), dtype="f8")
    for tag in physical.EXISTING:
        folder = branch.OUT / tag
        receipt = branch.read(folder / ("receipt_ordinary.json" if mode == "ordinary" else "receipt.json"))
        record = receipt["domains"][mode]
        old = np.load(folder / (mode + ".npy"), mmap_mode="r")
        assert receipt["program_sha"] == program and receipt["tag"] == tag
        assert old.shape == delta.shape and record["keys"] == row_keys and record["delta_sha"] == digest(old)
        delta += old / .075
    archive = delta.copy()
    native_exact = []
    for tag in extra:
        dest = OUT / tag
        receipt = branch.read(dest / f"{mode}.json")
        part = np.load(dest / f"{mode}.npy", mmap_mode="r")
        assert receipt["program_sha"] == program and receipt["keys"] == row_keys and receipt["tag"] == tag
        assert part.shape == delta.shape and receipt["delta_sha"] == digest(part)
        delta += part
        if receipt["parity"]["exact"]:
            native_exact.append(tag)
    return archive * physical.WEIGHT, delta * physical.WEIGHT, native_exact


def validate(phase):
    split = Split("val")
    all35, clean = blend.archived_scores(split, "ordinary")
    extra = physical.PILOT if phase == "pilot" else physical.EXTRA
    old, trial, exact = family_deltas(split, "ordinary", extra)
    native_wsp5 = files.original("v19b", split) + branch.corrections(split, "ordinary")[:, 0]
    scores = {
        "all35": all35, "wsp5": native_wsp5,
        "archive8_fitted": all35 + old[:, 0],
        "archive8_permuted": all35 + old[:, 1],
        "fitted": all35 + trial[:, 0],
        "permuted": all35 + trial[:, 1],
    }
    days = (split.col("ts").astype("i8") + 10800) // 86400
    sep22 = np.datetime64("2026-09-22", "D").astype(int)
    masks = {"sep22": clean & (days == sep22), "sep24": clean & (days == sep22 + 2)}
    masks["pooled"] = masks["sep22"] | masks["sep24"]
    assert int(masks["pooled"].sum()) == 14303
    uid = split.col("user_id").astype("i8")
    uid = np.where(uid > 0, uid, -1 - split.col("feed_id").astype("i8"))
    target = split.col("c_target")
    metrics = {k: tie_metrics(target, value, split.c_off).pessimistic for k, value in scores.items()}
    np.testing.assert_allclose(metrics["all35"][clean].mean(), .401695224472718, atol=1e-8, rtol=0)
    np.testing.assert_allclose(metrics["wsp5"][clean].mean(), .40088406727366227, atol=1e-9, rtol=0)
    comparisons = (
        ("fitted", "all35"), ("fitted", "permuted"), ("permuted", "all35"), ("fitted", "wsp5"),
        ("archive8_fitted", "all35"), ("archive8_fitted", "archive8_permuted"),
    )
    result = {}
    for day, mask in masks.items():
        part = dict(ndcg={k: float(x[mask].mean()) for k, x in metrics.items()})
        for a, b in comparisons:
            part[f"{a}_minus_{b}"] = paired_delta((metrics[a] - metrics[b])[mask], uid[mask])
        result[day] = part
    deployment_pass = phase == "full" and all(
        result[day]["fitted_minus_all35"]["delta"] > 0 for day in ("sep22", "sep24")
    )
    path = OUT / f"validation_{phase}.json"
    branch.save(path, dict(
        phase=phase, edited=[*physical.EXISTING, *extra], exact_new_replays=exact,
        weights=dict(recipe35=.3, j2abc=.3, stack2=.4, s5_member=physical.WEIGHT),
        deployment_pass=deployment_pass, results=result,
        program_sha=physical.REPLAY.sha(branch.FIT / "fit.json"),
        scope="Fixed ordinary blind VAL score intervention, followed by validation on clean randomized cohorts. "
              "Per-S5 standardized score differences are added at the native .30/35 weight. "
              "The archived eight-owner contrast is an intermediate probe, and the full 35 is primary.",
    ))
    for day, part in result.items():
        print(phase, day, {k: v["delta"] for k, v in part.items() if k != "ndcg"},
              "NDCG", part["ndcg"]["fitted"], flush=True)
    print("TEST_GATE", deployment_pass, "PATHEXACT", len(exact), len(extra), flush=True)


def build():
    receipt_path = OUT / "validation_full.json"
    assert branch.read(receipt_path)["deployment_pass"], "Full ordinary_validation must pass the two-date gate"
    dataset, sample, perm = files.setup()
    all35, _ = blend.archived_scores(dataset, "test")
    _, intervention, exact = family_deltas(dataset, "test", physical.EXTRA)
    files.NAMES.update(all35=blend.ALL35)
    published, parent = files.load_file("all35", sample, perm)
    post = files.rule(dataset)
    baseline = files.cast_post(all35, dataset, post)
    parity = files.difference(baseline, published, dataset)
    assert parity["max_abs_score_error"] < 1e-4 and parity["same_first"] >= .999 * dataset.n
    changed = files.cast_post(all35 + intervention[:, 0], dataset, post)
    assert np.isfinite(changed).all()
    table = sample.with_columns(pl.Series("score", changed[perm], dtype=pl.Float32))
    dest = OUT / NAME
    partial = dest.with_suffix(".partial.parquet")
    table.write_parquet(partial, compression="zstd")
    reread = pl.read_parquet(partial)
    assert reread.equals(table) and reread.schema == sample.schema
    assert reread.select(files.KEYS).equals(sample.select(files.KEYS))
    assert reread.null_count().row(0) == (0, 0, 0)
    partial.replace(dest)
    branch.save(OUT / "submission.json", dict(file=NAME, sha256=files.sha(dest), rows=table.height, feeds=dataset.n,
                                             parent=parent, parity=parity, exact_new_replays=exact,
                                             validation_sha256=files.sha(receipt_path)))
    print("PARQUET", dest, files.sha(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "full", "build"))
    args = parser.parse_args()
    if args.action == "build":
        build()
    else:
        validate(args.action)
