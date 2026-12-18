"""Cross-fit a click baseline on earlier randomized TRAIN and test exact-item offsets on VAL."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

for thread_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_var] = "3"

import lightgbm as lgb
import numpy as np

from common import Split, ndcg_groups
from codex_evaluate_frozen import boot

WORK = Path("C:/Users/xkito/avito_work")
PACK = WORK / "codex_item_archive_probe_v1"
FROZEN = WORK / "baseline_exports_20261117"
GAP = 1789419600
BASE_SHA = {"L": "1e7cb7ccc9b869baba7c6ad210c04cfa5db93fa9e6e48921a642256146fbde3e",
            "G": "dbd14cc265cdf87e6562c710ef60e0bbb3f1c4b7622af26c5d4f30249b93fed8"}
EXPECTED = {"L": .401695224472718, "G": .40131148778951836}
SEED = 20261117
PRIOR_CLICKS = 2.0
WEIGHT = .2


def row_indices(offsets, feeds):
    starts = offsets[feeds]
    lengths = offsets[feeds + 1] - starts
    ends = np.cumsum(lengths)
    return np.repeat(starts - (ends - lengths), lengths) + np.arange(ends[-1])


def features(train, feeds):
    lengths = train.M[feeds]
    starts = np.r_[0, np.cumsum(lengths, dtype=np.int64)[:-1]]
    rows = row_indices(train.c_off, feeds)
    fr = np.repeat(np.arange(len(feeds)), lengths)
    f = np.asarray(train.col("c_f")[rows], dtype=np.float32)
    cat = np.asarray(train.col("c_cat")[rows], dtype=np.int32)
    pos = train.col("c_pos")[rows]
    local_mu = np.add.reduceat(f, starts, axis=0) / lengths[:, None]
    centered = f - local_mu[fr]
    sd = np.sqrt(np.add.reduceat(centered ** 2, starts, axis=0) / lengths[:, None])
    z = centered / (.02 + sd[fr])
    hcat = train.col("h_cat")[row_indices(train.h_off, feeds)].astype(np.int32)
    assert np.all((hcat >= 0) & (hcat < 64)) and np.all((cat >= 0) & (cat < 64))
    history_counts = np.bincount(np.repeat(np.arange(len(feeds)) * 64, train.H[feeds]) + hcat,
                                 minlength=64 * len(feeds))
    feed_cat = fr * 64 + cat
    cat_counts = np.bincount(feed_cat, minlength=64 * len(feeds))
    return rows, np.column_stack((f, z, pos, cat, lengths[fr], train.H[feeds][fr],
                                 cat_counts[feed_cat] / lengths[fr],
                                 history_counts[feed_cat] / np.maximum(train.H[feeds][fr], 1))).astype(np.float32)


def split_users(train):
    users = train.col("user_id").astype(np.int64)
    keys = np.where(users != 0, users, -1 - train.col("feed_id").astype(np.int64))
    return ((keys.astype(np.uint64) * np.uint64(11400714819323198485)) >> np.uint64(63)).astype(np.int8)


def train_models(train, sources, folds):
    rng = np.random.default_rng(SEED)
    sample = rng.random(len(sources)) < .05
    train_ts = train.col("ts")
    models = {}
    details = {}
    for domain in ("L", "G"):
        models[domain] = {}
        details[domain] = {}
        for test_fold in (0, 1):
            kept = sample & (folds[sources] != test_fold)
            if domain == "G":
                kept &= train_ts[sources] < GAP
            picked = sources[kept]
            rows, x = features(train, picked)
            y = train.col("c_target")[rows]
            model = lgb.LGBMClassifier(n_estimators=80, learning_rate=.09, num_leaves=24,
                                       min_child_samples=150, max_bin=63, n_jobs=3,
                                       verbosity=-1, deterministic=True, force_col_wise=True, random_state=SEED)
            model.fit(x, y, categorical_feature=[11])
            models[domain][test_fold] = model.booster_
            details[domain][test_fold] = {"feeds": len(picked), "rows": len(rows),
                                          "min_ts": int(train_ts[picked].min()),
                                          "max_ts": int(train_ts[picked].max()),
                                          "clicked": int(y.sum())}
            print("fit", domain, test_fold, details[domain][test_fold], flush=True)
    return models, details


def build(out):
    train, val = Split("train"), Split("val")
    sources = np.flatnonzero(np.load(WORK / "train_rand_feeds.npy"))
    ts = train.col("ts")
    assert ts[sources].max() < val.col("ts").min()
    folds = split_users(train)
    ids, query_codes = np.unique(val.col("c_item"), return_inverse=True)
    models, details = train_models(train, sources, folds)
    qstats = {domain: np.zeros((3, len(ids)), dtype=np.float64) for domain in ("L", "G")}
    population = {domain: [0, 0, 0] for domain in ("L", "G")}
    for start in range(0, len(sources), 3000):
        feeds = sources[start:start + 3000]
        rows, x = features(train, feeds)
        item = train.col("c_item")[rows]
        code = np.searchsorted(ids, item).clip(max=len(ids) - 1)
        present = (ids[code] == item) & (item > 0)
        y = train.col("c_target")[rows]
        row_fold = np.repeat(folds[feeds], train.M[feeds])
        for domain, feed_mask in (("L", np.ones(len(feeds), dtype=bool)), ("G", ts[feeds] < GAP)):
            admissible = np.repeat(feed_mask, train.M[feeds])
            population[domain][0] += int(feed_mask.sum())
            population[domain][1] += int(admissible.sum())
            population[domain][2] += int(y[admissible].sum())
            use = admissible & present
            if not np.any(use):
                continue
            count, click, expected = qstats[domain]
            np.add.at(count, code[use], 1)
            np.add.at(click, code[use], y[use])
            for fold, model in models[domain].items():
                m = use & (row_fold == fold)
                if np.any(m):
                    np.add.at(expected, code[m], model.predict(x[m], num_threads=3))
        if start % 60000 == 0:
            print("aggregated", start, "/", len(sources), flush=True)
    info = {"seed": SEED, "prior_clicks": PRIOR_CLICKS, "blend_coefficient": WEIGHT,
            "source_mask": "inferred randomized TRAIN feeds; stored mask from nn3_flat.py",
            "source_max_ts": int(ts[sources].max()), "query_min_ts": int(val.col("ts").min()),
            "gap_source_max_ts": int(ts[sources[ts[sources] < GAP]].max()),
            "gap_cutoff_exclusive": GAP, "nuisance_training_by_predicted_fold": details,
            "population_feeds_rows_clicks": population, "source_sha256": sha(__file__), "domain": {}}
    for domain, (count, click, expected) in qstats.items():
        base_rate = population[domain][2] / population[domain][1]
        residual = np.log((click + PRIOR_CLICKS) / (expected + PRIOR_CLICKS))
        raw = np.log((click + PRIOR_CLICKS) / (count * base_rate + PRIOR_CLICKS))
        assert np.isfinite(residual).all() and np.all(residual[count == 0] == 0)
        coverage = count[query_codes] > 0
        np.savez_compressed(out / f"offsets_{domain}.npz", codes=query_codes.astype(np.int32), ids=ids,
                            count=count.astype(np.int32), click=click.astype(np.int32), expected=expected,
                            residual=residual, raw_control=raw)
        info["domain"][domain] = {"coverage_rows": float(coverage.mean()), "matched_source_rows": int(count.sum()),
                                  "matched_observed_clicks": int(click.sum()), "matched_expected_clicks": float(expected.sum()),
                                  "matched_source_rate": float(click.sum() / count.sum()),
                                  "unconditional_source_rate": base_rate,
                                  "query_rows_with_positive_source": float((click[query_codes] > 0).mean())}
    (out / "build.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info["domain"]), flush=True)


def sha(filename):
    return hashlib.sha256(Path(filename).read_bytes()).hexdigest()


def evaluate(out, baseline):
    val = Split("val")
    report = {"formula": "frozen + 0.2 * log((observed + 2) / (expected + 2))",
              "control": "same, expected = exposure count times domain-wide source CTR",
              "build": json.loads((out / "build.json").read_text()), "regimes": {}}
    clean = np.load(WORK / "x_fut_val.npy", mmap_mode="r")[val.c_off[:-1], 0] <= 0
    y = np.asarray(val.col("c_target"))
    users = val.col("user_id").astype(np.int64)
    groups = np.where(users != 0, users, -1 - val.col("feed_id").astype(np.int64))
    ts = val.col("ts").astype(np.int64)
    slices = {"early_half": clean & (ts <= np.median(ts)), "late_half": clean & (ts > np.median(ts))}
    for domain in ("L", "G"):
        path = baseline / f"frozen_{domain}.npy"
        assert sha(path) == BASE_SHA[domain], path
        incumbent = np.load(path)
        pack = np.load(out / f"offsets_{domain}.npz")
        assert np.array_equal(pack["ids"][pack["codes"]], val.col("c_item"))
        base = ndcg_groups(y, incumbent, val.c_off)
        assert abs(float(base[clean].mean()) - EXPECTED[domain]) < 1e-8
        names = ["residual_minus_frozen", "count_only_minus_frozen", "residual_minus_count_only"]
        deltas = []
        for field in ("residual", "raw_control"):
            score = incumbent + WEIGHT * pack[field][pack["codes"]]
            deltas.append(ndcg_groups(y, score, val.c_off) - base)
        deltas.append(deltas[0] - deltas[1])
        results = dict(zip(names, boot(deltas, clean, groups, 3000, SEED)))
        for key, mask in slices.items():
            for name, delta in zip(names, deltas):
                results[name][key] = float(delta[mask].mean())
        report["regimes"][domain] = {"baseline_clean": float(base[clean].mean()),
                                     "frozen_input_sha256": BASE_SHA[domain], "results": results}
        print(domain, json.dumps(results), flush=True)
    (out / "comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "evaluate"])
    parser.add_argument("--out", type=Path, default=PACK)
    parser.add_argument("--baseline", type=Path, default=FROZEN)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    start_time = time.perf_counter()
    if args.action == "build":
        if any(args.out.glob("offsets_*.npz")) or (args.out / "build.json").exists():
            raise FileExistsError(args.out)
        build(args.out)
    else:
        if (args.out / "comparison.json").exists():
            raise FileExistsError(args.out / "comparison.json")
        evaluate(args.out, args.baseline)
    print("elapsed seconds", time.perf_counter() - start_time)
