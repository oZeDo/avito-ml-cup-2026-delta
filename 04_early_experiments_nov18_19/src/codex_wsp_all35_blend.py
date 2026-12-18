"""Check one fixed WSP5/All35 blend on both official dates and archive horizons."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import polars as pl

import codex_branch_candidate as branch
import codex_coverage_horizons as horizon
import codex_three_parquet_forensics as files
from codex_quick_rank_screen import paired_delta
from codex_tie_metrics import tie_metrics
from common import Split


OUT = branch.replay.W / "codex_wsp_all35_blend_v1"
ALL35 = "sub_cx_all35r3j_stack40"
NAME = "sub_wsp5_all35_equal_20261118.parquet"
WEIGHTS = {"recipe35": .30, "j2abc": .30, "stack2": .40}


def archived_scores(split, mode):
    archive = horizon.coverage.archive
    with np.load(horizon.original_path("codex_cohort_families_v1.npz")) as bank:
        np.testing.assert_array_equal(split.c_off, bank[split.name + "_offsets"])
        np.testing.assert_array_equal(split.col("feed_id"), bank[split.name + "_feed_ids"])
        np.testing.assert_array_equal(split.col("c_item"), bank[split.name + "_item_ids"])
        matrix = bank["L" + split.name]
        clean = bank["val_clean"] if split.name == "val" else None
        if mode in ("ordinary", "test"):
            return archive.mix(matrix, archive.WEIGHTS["incumbent"]), clean
        record = horizon.shared.read(horizon.shared.SENS[mode] / "prepare.json")
        meta = json.loads(bank["manifest_utf8"].tobytes())
        hashes = {k: v["sha256"] for k, v in meta["sources"].items()}
        result = np.zeros(split.c_off[-1], dtype=np.float64)
        for group, weight in WEIGHTS.items():
            native = matrix[archive.ORDER.index(group)]
            stressed, _, _ = horizon.recover_family(
                split, mode, group, meta["groups"][group], record, hashes, native
            )
            result += weight * stressed.astype(np.float64)
        return result, clean


def validate():
    val = Split("val")
    day = (val.col("ts").astype(np.int64) + 10800) // 86400
    sep22 = np.datetime64("2026-09-22", "D").astype(int)
    users = val.col("user_id").astype(np.int64)
    users = np.where(users > 0, users, -1 - val.col("feed_id").astype(np.int64))
    report = {}
    for mode in ("ordinary", "public", "private"):
        all35, clean = archived_scores(val, mode)
        anchor = (files.original("v19b", val) if mode == "ordinary"
                  else np.load(horizon.shared.ANCHORS[mode], mmap_mode="r"))
        wsp = anchor + branch.corrections(val, mode)[:, 0]
        scores = {"wsp5": wsp, "all35": all35, "equal": .5 * (wsp + all35)}
        metric = {name: tie_metrics(val.col("c_target"), score, val.c_off).pessimistic
                  for name, score in scores.items()}
        if mode == "ordinary":
            np.testing.assert_allclose(metric["wsp5"][clean].mean(), .40088406727366227, atol=1e-9, rtol=0)
            np.testing.assert_allclose(metric["all35"][clean].mean(), .401695224472718, atol=1e-8, rtol=0)
        for name, mask in (("sep22", clean & (day == sep22)), ("sep24", clean & (day == sep22 + 2)),
                           ("pooled", clean & np.isin(day, [sep22, sep22 + 2]))):
            report.setdefault(mode, {})[name] = {
                "means": {key: float(x[mask].mean()) for key, x in metric.items()},
                "all35_minus_wsp5": paired_delta((metric["all35"] - metric["wsp5"])[mask], users[mask]),
                "equal_minus_wsp5": paired_delta((metric["equal"] - metric["wsp5"])[mask], users[mask]),
                "equal_minus_all35": paired_delta((metric["equal"] - metric["all35"])[mask], users[mask]),
            }
        print(mode, {day: {key: round(value['delta'], 7) for key, value in part.items() if key != 'means'}
                     for day, part in report[mode].items()}, flush=True)
    OUT.mkdir(exist_ok=True)
    branch.save(OUT / "validation.json", report)


def build():
    assert (OUT / "validation.json").is_file()
    test, sample, perm = files.setup()
    files.NAMES.update(all35=ALL35, wsp5=branch.NAME.removesuffix(".parquet"))
    published = {"all35": files.load_file("all35", sample, perm)}
    wsp_folder = files.SUB if (files.SUB / branch.NAME).is_file() else branch.OUT
    with patch.object(files, "SUB", wsp_folder):
        published["wsp5"] = files.load_file("wsp5", sample, perm)
    all35, _ = archived_scores(test, "test")
    wsp5 = files.original("v19b", test) + branch.corrections(test, "test")[:, 0]
    post = files.rule(test)
    parity = {name: files.difference(files.cast_post(score, test, post), published[name][0], test)
              for name, score in (("all35", all35), ("wsp5", wsp5))}
    for check in parity.values():
        assert check["max_abs_score_error"] < 1e-4 and check["same_first"] >= .999 * test.n, check
    values = files.cast_post(.5 * (wsp5 + all35), test, post)
    assert np.isfinite(values).all()
    table = sample.with_columns(pl.Series("score", values[perm], dtype=pl.Float32))
    path = OUT / NAME
    tmp = path.with_suffix(".partial.parquet")
    table.write_parquet(tmp, compression="zstd")
    reread = pl.read_parquet(tmp)
    assert reread.equals(table) and reread.schema == sample.schema
    assert reread.select(files.KEYS).equals(sample.select(files.KEYS))
    assert reread.null_count().row(0) == (0, 0, 0)
    tmp.replace(path)
    branch.save(OUT / "submission.json", {
        "file": NAME, "sha256": files.sha(path), "rows": table.height, "feeds": test.n,
        "parity": parity, "parents": {key: evidence for key, (_, evidence) in published.items()},
        "validation_sha256": files.sha(OUT / "validation.json"),
    })
    print("PARQUET", path, files.sha(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "build"))
    if parser.parse_args().action == "validate":
        validate()
    else:
        build()
