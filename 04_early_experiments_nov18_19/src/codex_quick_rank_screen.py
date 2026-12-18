"""Triage a fixed ranker change on Friday before consulting Saturday."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from common import Split


def paired_delta(deltas, users):
    """Cluster-robust uncertainty for the equal-feed mean; users may repeat."""
    delta = float(np.mean(deltas))
    _, group = np.unique(users, return_inverse=True)
    cluster = np.bincount(group, weights=deltas - delta)
    n = len(cluster)
    if n < 2:
        raise ValueError("At least two user groups are needed")
    se = float(np.sqrt(np.dot(cluster, cluster) * n / (n - 1)) / len(deltas))
    return dict(feeds=len(deltas), users=n, delta=delta, se=se,
                ci95=[delta - 1.96 * se, delta + 1.96 * se])


def evaluate(feeds, control, trial, user_keys, cohorts, practical_gain):
    if not (feeds.ndim == control.ndim == trial.ndim == user_keys.ndim == 1
            and len(feeds) == len(control) == len(trial) == len(user_keys)):
        raise ValueError("Input arrays must have the same one-dimensional layout")
    if np.any(feeds[1:] <= feeds[:-1]):
        raise ValueError("Expected sorted unique TRAIN feed indices")

    def measure(cohort):
        selected = cohorts(cohort)
        ix = np.searchsorted(feeds, selected)
        if np.any(ix >= len(feeds)) or not np.array_equal(feeds[ix], selected):
            raise ValueError(f"Missing feeds in {cohort}")
        a, b = control[ix], trial[ix]
        if not (np.isfinite(a).all() and np.isfinite(b).all()
                and np.min([a,b]) >= 0 and np.max([a,b]) <= 1 + 1e-7):
            raise ValueError(f"Invalid per-feed NDCG in {cohort}")
        return dict(control=float(a.mean()), trial=float(b.mean()),
                    **paired_delta(b - a, user_keys[ix]))

    friday = measure("fri_rf")
    result = dict(friday=friday, friday_s1=measure("fri_s1"),
                  practical_gain=practical_gain,
                  uncertainty="Paired user-cluster standard error conditional on this day and fixed predictions.")
    lower, upper = friday["ci95"]
    if upper < practical_gain:
        result["decision"] = "stop_for_this_effect_size"
    elif friday["delta"] < practical_gain or lower <= 0:
        result["decision"] = "inconclusive_no_full_run"
    else:
        saturday = measure("sat_rf")
        independent = measure("sat_s1")
        result.update(saturday=saturday, saturday_s1=independent)
        passed = saturday["delta"] > 0 and independent["delta"] > 0
        result["decision"] = "short_paired_gpu_pilot" if passed else "unconfirmed_no_full_run"
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="NPZ with TRAIN feed indices and paired per-feed NDCG")
    ap.add_argument("--control", default="left")
    ap.add_argument("--trial", default="right")
    ap.add_argument("--work", type=Path, default=Path("C:/Users/xkito/avito_work"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--practical-gain", type=float, default=.001)
    a = ap.parse_args()
    start = time.perf_counter()
    if not 0 < a.practical_gain < 1:
        raise ValueError("Invalid practical gain")
    with np.load(a.source) as data:
        feeds = data["feeds"]
        control = data[a.control].astype(np.float64)
        trial = data[a.trial].astype(np.float64)
    split = Split("train")
    if feeds.min() < 0 or feeds.max() >= split.n:
        raise ValueError("Invalid feed index")
    uid = split.col("user_id")[feeds].astype(np.int64)
    users = np.where(uid, uid, -split.col("feed_id")[feeds].astype(np.int64) - 1)
    directory = a.work / "codex_weekend_cut13_v1"
    result = evaluate(feeds, control, trial, users, lambda k: np.load(directory / (k+".npy")),
                      a.practical_gain)
    result.update(source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
                  trial=a.trial, control=a.control, seconds=time.perf_counter() - start)
    print(json.dumps(result, indent=2), flush=True)
    if a.out:
        tmp = a.out.with_name(a.out.name + ".tmp")
        tmp.write_text(json.dumps(result, indent=2))
        os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
