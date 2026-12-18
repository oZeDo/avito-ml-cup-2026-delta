"""Build the sealed All35 WSP5 pilot across exactly sixteen fixed S5 members."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

import codex_all35_physical_wsp as physical
import codex_all35_physical_wsp_eval as evaluator
import codex_branch_candidate as branch
import codex_three_parquet_forensics as files
import codex_wsp_all35_blend as blend
from codex_modern_stack_inputs import digest
from codex_public_f5_horizon import PUBLIC_END_MSK
from codex_v20a_horizons import SENS


OUT = physical.OUT
NAME = "sub_all35_wsp5_pilot16_20261119.parquet"
ADDITIONAL = ("s5_g2g", "s5_g6a", "s5_g8a", "s5_g2p", "s5_g6b", "s5_g8b", "s5_g2q", "s5_g6c")
EDITED = (*physical.EXISTING, *ADDITIONAL)
PARENTS = {
    "all35": "e5b23a9132a61b862e0a6e007e3af963c29c9292677084e27663c81fb3fc4221",
    "wsp5": "d3094965de57f8ec700d89586800d086291bab2d540fa979120a05d88d8b923f",
    "v19b": "86976a4b2f18d5e3b6c1d7e836b2f64427c143956cf408372f2ed555108b6c7f",
}
WEIGHTS = dict(recipe35=.30, j2abc=.30, stack2=.40, s5_member=.30 / 35)
assert tuple(physical.PILOT) == ADDITIONAL and len(EDITED) == len(set(EDITED)) == 16


def sealed_horizons():
    ordinary_path, horizons_path = OUT / "validation_pilot.json", OUT / "pilot_horizons.json"
    ordinary, horizons = branch.read(ordinary_path), branch.read(horizons_path)
    assert ordinary["phase"] == "pilot" and tuple(ordinary["edited"]) == tuple(horizons["edited"]) == EDITED
    assert ordinary["weights"] == WEIGHTS and physical.WEIGHT == WEIGHTS["s5_member"]
    assert ordinary["program_sha"] == files.sha(branch.FIT / "fit.json")
    assert set(ordinary["exact_new_replays"]) == set(ADDITIONAL)
    ordinary_receipt = dict(path=ordinary_path.name, sha256=files.sha(ordinary_path))
    out = {"ordinary": dict(receipt=ordinary_receipt, panels=ordinary["results"])}
    for mode in ("public", "private"):
        result = horizons["results"][mode]
        assert set(result["exact"]) == set(ADDITIONAL)
        sensor = branch.read(SENS[mode] / "prepare.json")
        assert result["coverage"] == sensor["coverage"] and result["stress_sha"] == sensor["stress_sha"]
        for tag in ADDITIONAL:
            scored = branch.read(OUT / tag / f"{mode}.json")
            assert scored["program_sha"] == ordinary["program_sha"] and scored["sensor_sha"] == result["stress_sha"]
        out[mode] = dict(receipt=dict(path=horizons_path.name, sha256=files.sha(horizons_path)),
                         **result)
    for result in out.values():
        assert all(result["panels"][day]["fitted_minus_all35"]["delta"] > 0
                   for day in ("sep22", "sep24"))
    assert out["public"]["panels"]["pooled"]["fitted_minus_all35"]["ci95"][0] > 0
    return out


def test_sources(dataset):
    program = files.sha(branch.FIT / "fit.json")
    source = {}
    for tag in EDITED:
        archived = tag in physical.EXISTING
        path = branch.OUT / tag / "receipt.json" if archived else OUT / tag / "test.json"
        receipt = branch.read(path)
        assert receipt["program_sha"] == program and receipt["tag"] == tag
        checkpoint = physical.REPLAY.W / f"nn_{tag}_last.pt"
        assert receipt["parent"] == files.sha(checkpoint)
        evidence = receipt["domains"]["test"] if archived else receipt
        ref = physical.member_reference(tag, dataset)
        computed = digest(ref) if archived else digest(ref.astype("f8"))
        assert evidence["native_ref" if archived else "native"] == computed
        source[tag] = dict(
            archived=archived, checkpoint_sha256=receipt["parent"], receipt_sha256=files.sha(path),
            reference_sha256=computed, test_delta_sha256=evidence["delta_sha"],
            parity=evidence["parity"],
        )
    return source


def check_reconstruction(dataset, sample, perm, rule):
    files.NAMES.update(all35=blend.ALL35, wsp5=branch.NAME.removesuffix(".parquet"))
    published = {key: files.load_file(key, sample, perm) for key in ("all35", "v19b")}
    wsp5_directory = next(folder for folder in (files.SUB, branch.OUT, OUT / "references")
                          if (folder / branch.NAME).is_file())
    with patch.object(files, "SUB", wsp5_directory):
        published["wsp5"] = files.load_file("wsp5", sample, perm)
    for name, (_, receipt) in published.items():
        assert receipt["sha256"] == PARENTS[name]
    independent_all35 = files.cast_post(files.original("all35", dataset), dataset, rule)
    all35, _ = blend.archived_scores(dataset, "test")
    baseline = files.cast_post(all35, dataset, rule)
    v19b_raw = files.original("v19b", dataset)
    v19b_cast = files.cast_post(v19b_raw, dataset, rule)
    v19b, _ = published["v19b"]
    np.testing.assert_array_equal(v19b, v19b_cast)
    existing = branch.corrections(dataset, "test")[:, 0]
    wsp5_cast = files.cast_post(v19b_raw + existing, dataset, rule)
    archived_wsp5, _ = published["wsp5"]
    np.testing.assert_array_equal(wsp5_cast, archived_wsp5)
    parity = {
        "all35_direct": files.difference(independent_all35, published["all35"][0], dataset),
        "all35_cohort_archive": files.difference(baseline, published["all35"][0], dataset),
        "wsp5": files.difference(wsp5_cast, archived_wsp5, dataset),
    }
    for row in parity.values():
        assert row["max_abs_score_error"] < 1e-5 and row["same_first"] == dataset.n
    return all35, baseline, published, parity


def build_pilot():
    horizons = sealed_horizons()
    full_path = OUT / "validation_full.json"
    full_sha = files.sha(full_path)
    assert branch.read(full_path)["deployment_pass"] is False
    dataset, sample, perm = files.setup()
    assert sample.height == 2_904_806 and dataset.n == 28_595
    assert sample.schema == {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
    rule = files.rule(dataset)
    native, baseline, parents, parity = check_reconstruction(dataset, sample, perm, rule)
    sources = test_sources(dataset)
    _, edit, exact = evaluator.family_deltas(dataset, "test", ADDITIONAL)
    assert edit.shape == (sample.height, 1)
    changed = files.cast_post(native + edit[:, 0], dataset, rule)
    parent = parents["all35"][0]
    final = (parent.astype("f8") + (changed.astype("f8") - baseline)).astype("f4")
    assert np.isfinite(final).all() and final.dtype == np.float32
    table = sample.with_columns(pl.Series("score", final[perm], dtype=pl.Float32))
    destination = OUT / NAME
    if destination.exists():
        reread = pl.read_parquet(destination)
    else:
        partial = destination.with_suffix(".partial.parquet")
        table.write_parquet(partial, compression="zstd")
        reread = pl.read_parquet(partial)
    assert reread.equals(table) and reread.schema == sample.schema
    assert reread.select(files.KEYS).equals(sample.select(files.KEYS))
    assert reread.null_count().row(0) == (0, 0, 0)
    assert not reread.select(files.KEYS).is_duplicated().any()
    if not destination.exists():
        partial.replace(destination)
    is_public = dataset.col("ts").astype("i8") + 10_800 <= PUBLIC_END_MSK
    assert is_public.sum() == 8_580 and dataset.M[is_public].sum() == 888_896
    impact = {}
    for name, population in (("public_proxy", is_public), ("private_proxy", ~is_public)):
        impact[name] = {k: files.difference(final, value, dataset, population)
                        for k, (value, _) in parents.items() if k in ("all35", "wsp5")}
    assert files.sha(full_path) == full_sha
    assert "c_target" not in dataset._c and "c_pos" not in dataset._c
    paths = [Path(__file__), Path(physical.__file__), Path(evaluator.__file__), Path(branch.__file__),
             Path(files.__file__), Path(blend.__file__), physical.MANIFEST, branch.FIT / "fit.json"]
    source_hashes = {path.name: files.sha(path) for path in paths}
    receipt = {
        "file": NAME, "sha256": files.sha(destination), "bytes": destination.stat().st_size,
        "rows": reread.height, "feeds": dataset.n,
        "schema": {key: str(dtype) for key, dtype in reread.schema.items()},
        "keys_identical_to_sample": True, "unique_keys": True, "finite_scores": True,
        "edited_tags": EDITED, "weights": WEIGHTS, "source_sha256": source_hashes,
        "member_provenance": sources, "additional_test_replay_exact": exact,
        "validation": horizons, "full_gate_receipt_sha256": full_sha,
        "parents": {name: evidence for name, (_, evidence) in parents.items()},
        "reconstruction": parity, "test_delta_sha256": digest(edit), "label_free_test_impact": impact,
        "scope": "The fixed 16-member pilot is an offline comparison. Public and private archive cutoffs "
                 "are diagnostics on labeled VAL. The ready TEST file has no measured leaderboard result.",
    }
    branch.save(OUT / "submission_pilot16.json", receipt)
    print("PARQUET", destination, receipt["sha256"], receipt["bytes"], flush=True)
    print("PARITY", parity, flush=True)
    print("EXACT", exact, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build-pilot",))
    parser.parse_args()
    build_pilot()
