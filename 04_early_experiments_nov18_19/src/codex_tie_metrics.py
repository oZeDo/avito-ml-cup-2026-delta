"""Full-slate per-feed NDCG under the official and uniform exact-tie policies."""
from typing import NamedTuple

import numpy as np
from numba import njit


class TieMetrics(NamedTuple):
    pessimistic: np.ndarray
    uniform: np.ndarray


@njit(nogil=True)
def _measure(y, score, offsets):
    n = len(offsets) - 1
    official = np.ones(n, np.float64)
    uniform = np.ones(n, np.float64)
    if n == 0:
        return official, uniform
    prefix = np.zeros(int(np.max(np.diff(offsets))) + 1, np.float64)
    for rank in range(len(prefix) - 1):
        prefix[rank + 1] = prefix[rank] + 1. / np.log2(rank + 2.)
    for fi in range(n):
        lo, hi = offsets[fi], offsets[fi + 1]
        k = int(np.sum(y[lo:hi]))
        if k == 0:
            continue
        # For sparse clicks we only need the ranks of positives. Count their
        # exact score ties directly, avoiding a full sort and temporary order.
        if k <= 6:
            dcg = 0.
            random_dcg = 0.
            for i in range(lo, hi):
                if y[i] == 0:
                    continue
                greater = 0
                tied = 0
                tied_positives = 0
                for j in range(lo, hi):
                    if score[j] > score[i]:
                        greater += 1
                    elif score[j] == score[i]:
                        tied += 1
                        tied_positives += y[j]
                end = greater + tied
                dcg += (prefix[end] - prefix[end-tied_positives]) / tied_positives
                random_dcg += (prefix[end] - prefix[greater]) / tied
            official[fi] = dcg / prefix[k]
            uniform[fi] = random_dcg / prefix[k]
            continue
        order = np.argsort(score[lo:hi])[::-1]
        dcg = 0.
        random_dcg = 0.
        first = 0
        while first < len(order):
            key = score[lo + order[first]]
            end = first + 1
            positive = int(y[lo + order[first]])
            while end < len(order) and score[lo + order[end]] == key:
                positive += int(y[lo + order[end]])
                end += 1
            # Sorted positions [first, end). Official DCG puts all positives last.
            # Under a random tie every position has positive probability positive/group size.
            dcg += prefix[end] - prefix[end - positive]
            random_dcg += (prefix[end] - prefix[first]) * positive / (end - first)
            first = end
        official[fi] = dcg / prefix[k]
        uniform[fi] = random_dcg / prefix[k]
    return official, uniform


def tie_metrics(y, score, offsets):
    """Return float64 per-feed arrays: pessimistic NDCG and expected NDCG under random exact ties.

    Inputs are flat binary labels and finite scores in the same order, plus
    contiguous feed offsets such as [0, 3, 8]. A feed with zero positives gets
    1 under both policies. Equality compares the original score precision.
    Arithmetic means across feeds reproduce the competition aggregation.
    """
    y = np.asarray(y)
    score = np.asarray(score)
    offsets = np.asarray(offsets)
    if y.ndim != 1 or score.shape != y.shape or offsets.ndim != 1 or offsets.dtype.kind not in "iu":
        raise ValueError("Expected flat aligned labels and scores, and integer offsets")
    if len(offsets) == 0 or offsets[0] != 0 or offsets[-1] != len(y) or np.any(offsets[1:] <= offsets[:-1]):
        raise ValueError("Offsets must partition all rows into nonempty feeds")
    if score.dtype.kind not in "fiu" or not np.isfinite(score).all() or not np.all((y == 0) | (y == 1)):
        raise ValueError("Scores must be finite real numbers and labels must be binary")
    # float16 is exactly representable in float32 and Numba lacks float16 arrays.
    # Integers remain in their input precision, so large distinct IDs cannot collapse.
    if score.dtype == np.float16:
        score = score.astype(np.float32)
    if score.dtype.kind == "f" and score.dtype.itemsize > 8:
        raise ValueError("Supported floating score precisions are float16, float32 and float64")
    return TieMetrics(*_measure(y.astype(np.int8,copy=False), score, offsets.astype(np.int64,copy=False)))


def self_test():
    labels = [1, 0, 0]
    score = [.9, .9, .1]
    out = tie_metrics(labels, score, [0, 3])
    np.testing.assert_allclose(out.pessimistic,[1./np.log2(3.)])
    np.testing.assert_allclose(out.uniform,[(1.+1./np.log2(3.))/2.])
    k = 2**62
    a = tie_metrics([1,0,0,1],[k+1,k,k,k],[0,2,3,4])
    np.testing.assert_array_equal(a.pessimistic,[1.,1.,1.])
    np.testing.assert_array_equal(a.uniform,a.pessimistic)
    assert tie_metrics([],[],[0]).uniform.size == 0
    assert tie_metrics(labels,np.array(score,np.float16),[0,3]).uniform[0] == out.uniform[0]
    rng = np.random.default_rng(724)
    from common import ndcg_groups
    sizes = rng.integers(1,220,size=121)
    y = rng.integers(0,2,size=sizes.sum(),dtype=np.int8)
    s = rng.integers(-6,7,size=sizes.sum())
    off = np.r_[0,sizes.cumsum()]
    got = tie_metrics(y,s,off)
    np.testing.assert_allclose(got.pessimistic,ndcg_groups(y,s,off),atol=1e-13,rtol=0.)
    assert np.all(got.uniform>=got.pessimistic-1e-13)
    # Compare both paths with explicit group-by-score calculations, including
    # multiple tied positives and the switch from six positives to seven.
    for npos in range(1, 9):
        yy = np.zeros(23, np.int8)
        yy[rng.choice(len(yy), npos, replace=False)] = 1
        ranks = rng.integers(-2, 3, size=len(yy))
        dd = 1. / np.log2(np.arange(len(yy)) + 2.)
        ordered = np.sort(ranks)[::-1]
        uniform = sum(dd[ordered == key].sum()*yy[ranks == key].mean() for key in np.unique(ranks))
        pair = tie_metrics(yy, ranks, [0, len(yy)])
        np.testing.assert_allclose(pair.uniform, uniform / dd[:npos].sum(), atol=1e-13, rtol=0)
        np.testing.assert_allclose(pair.pessimistic, ndcg_groups(yy, ranks, np.array([0,len(yy)])), atol=1e-13, rtol=0)
    return dict(pessimistic=float(out.pessimistic[0]),uniform=float(out.uniform[0]))


def benchmark():
    from time import perf_counter
    from common import Split,ndcg_groups
    import codex_stage35_feed_gate as files
    split = Split("train")
    q,users,(_,fri,sat) = files.cohorts(split)
    fri = fri[~np.isin(users[fri],users[sat])]
    assert len(fri)==25589
    packed = np.r_[0,split.M[q].cumsum(dtype=np.int64)]
    m = split.M[q[fri]]
    cr,off = files.rows(packed[fri],m)
    rr,_ = files.rows(split.c_off[q[fri]],m)
    values = np.load(files.W/"codex_week13_early_stage_v1"/"staged_scores.npy",mmap_mode="r")
    assert files.digest(values)==files.STAGED
    score = files.z(values[cr],off,m)[0]
    y = split.col("c_target")[rr]
    # Exclude JIT initialization, disk reads and hashing from both timings.
    tie_metrics(y[:m[0]],score[:m[0]],np.array([0,m[0]],np.int64))
    trials = []
    for _ in range(5):
        start = perf_counter()
        out = tie_metrics(y,score,off)
        trials.append(perf_counter()-start)
    start = perf_counter()
    reference = ndcg_groups(y,score,off)
    existing_s = perf_counter()-start
    np.testing.assert_allclose(out.pessimistic,reference,atol=1e-13,rtol=0.)
    return dict(feeds=len(m),rows=len(y),warm_runs_seconds=trials,median_seconds=float(np.median(trials)),
                existing_official_only_seconds=existing_s,max_abs_error_official=float(np.max(np.abs(reference-out.pessimistic))),
                mean_pessimistic=float(out.pessimistic.mean()),mean_uniform=float(out.uniform.mean()))


if __name__=="__main__":
    import argparse
    import json
    import sys
    sys.path.insert(0,"E:/avito/src")
    parser=argparse.ArgumentParser()
    parser.add_argument("--benchmark",action="store_true")
    args=parser.parse_args()
    print(json.dumps({"test":self_test(),"friday":benchmark() if args.benchmark else None}),flush=True)
