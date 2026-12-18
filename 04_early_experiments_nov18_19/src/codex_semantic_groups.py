"""Frozen TRAIN-only semantic calibration from out-of-sample s1 feed scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "3"

import numpy as np
from scipy.optimize import minimize
from common import Split, ndcg_groups
from codex_evaluate_frozen import boot
from codex_prior_user_oof import baseline


WORK = Path("C:/Users/xkito/avito_work")
OUT = WORK / "codex_semantic_groups_v1"
GAP = 1789419600
ITEMS = 64
USERS = 16
PRIOR = 32.
SHARE = .25
TAGS = ("f4a", "f4b", "f4c")
MANIFEST = Path("server/codex_all35_manifest.json")


def unit(x):
    a = np.asarray(x, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def codebook(sample, count, seed):
    a = unit(sample)
    a = a[np.any(a, axis=1)]
    centers = a[np.random.default_rng(seed).choice(len(a), count, replace=False)].copy()
    for _ in range(12):
        labels = np.argmax(a @ centers.T, axis=1)
        for k in range(count):
            cluster = a[labels == k]
            if len(cluster):
                centers[k] = cluster.mean(axis=0)
        centers = unit(centers)
    return centers


def assign(x, centers):
    a = np.asarray(x, dtype=np.float32)
    result = (a @ centers.T).argmax(axis=1).astype(np.int16)
    result[~np.any(a, axis=1)] = len(centers)
    return result


def item_codes(table, emb_indices, centers):
    ids, ix = np.unique(emb_indices, return_inverse=True)
    codes = np.full(len(ids), ITEMS, dtype=np.int16)
    start = ids.searchsorted(0)
    for lo in range(start, len(ids), 8192):
        s = slice(lo, lo + 8192)
        codes[s] = assign(table[ids[s]], centers)
    return codes[ix]


def offsets(lens):
    return np.r_[0, np.cumsum(lens, dtype=np.int64)]


def row_indices(off, indices, lengths):
    count = int(lengths.sum())
    return np.arange(count) + np.repeat(off[indices] - offsets(lengths)[:-1], lengths)


def reference(work, train, rows, expected_rows):
    acc = np.zeros(len(rows) if rows is not None else expected_rows, np.float64)
    for t in TAGS:
        args = json.loads((work / f"nn_{t}_log.json").read_text())["args"]
        assert args["feeds"] == "dev" and not args.get("val_mix", 0)
        name = f"nn_{t}_trs1_last.npy" if train else f"nn_{t}L_val.npy"
        a = np.load(work / name, mmap_mode="r")
        assert a.shape[0] == expected_rows
        acc += a[rows, 0] if rows is not None else a[:, 0]
    return acc / len(TAGS)


def calibrate(logits, target, pos, lengths):
    """Fit only a common temperature and train-only position nuisance bins."""
    off = offsets(lengths)
    fr = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    observed = target / np.add.reduceat(target, off[:-1])[fr]
    maxpos = np.maximum.reduceat(pos, off[:-1])
    posbin = np.searchsorted([5, 15, 30, 60, 120], pos, side="right") + 6*(pos == maxpos[fr])
    def terms(params):
        score = params[0]*logits + params[1:][posbin]
        shifted = score - np.maximum.reduceat(score, off[:-1])[fr]
        exp = np.exp(shifted)
        sums = np.add.reduceat(exp, off[:-1])
        prob = exp / sums[fr]
        return shifted, sums, prob
    def objective(params):
        shifted, sums, prob = terms(params)
        err = (prob - observed) / len(lengths)
        loss = np.log(sums).mean() - np.dot(shifted, observed)/len(lengths)
        penalty = 1e-4
        grad = np.r_[np.dot(err, logits), np.bincount(posbin, err, minlength=12)]
        grad[1:] += 2*penalty*params[1:]
        return loss + penalty*np.dot(params[1:], params[1:]), grad
    fit = minimize(objective, np.r_[1., np.zeros(12)], jac=True, method="L-BFGS-B",
                   bounds=[(.15, 4.)] + [(None, None)]*12, options={"ftol":1e-10,"maxiter":100})
    if not fit.success:
        raise RuntimeError(fit.message)
    return observed, terms(fit.x)[2], fit.x


def coefficients(items, users, observed, expected):
    valid = items < ITEMS
    def counts(code, mask, n):
        return (np.bincount(code[mask], weights=w[mask], minlength=n) for w in (observed, expected))
    obs, exp = counts(items, valid, ITEMS)
    rate = (obs + PRIOR)/(exp + PRIOR)
    known = valid & (users < USERS)
    code = users.astype(np.int32)*ITEMS + items
    obs, exp = counts(code, known, ITEMS*USERS)
    local = (obs.reshape(USERS, ITEMS) + PRIOR*rate)/(exp.reshape(USERS, ITEMS) + PRIOR)
    global_bias = np.r_[np.log(rate), 0.]
    table = np.zeros((USERS + 1, ITEMS + 1))
    table[:-1, :ITEMS] = np.log(local)
    table[-1] = global_bias
    return global_bias, table


def prepare():
    if (OUT / "ready.json").exists():
        raise FileExistsError(OUT / "ready.json")
    tr, val = Split("train"), Split("val")
    held = np.load(WORK / "train_s1_feeds.npy")
    assert np.all(held[1:] > held[:-1])
    inferred = np.load(WORK / "train_rand_feeds.npy", mmap_mode="r")
    val_uid = np.unique(val.col("user_id"))
    uid = tr.col("user_id")[held]
    selected = np.flatnonzero(inferred[held] & ~np.isin(uid, val_uid[val_uid != 0]))
    feeds = held[selected]
    m = tr.M[feeds].astype(np.int64)
    ts = tr.col("ts")[feeds]
    assert ts.max() < val.col("ts").min()
    rows = row_indices(tr.c_off, feeds, m)
    held_off = offsets(tr.M[held])
    compact = row_indices(held_off, selected, m)
    ref = reference(WORK, True, compact, int(held_off[-1]))
    emb_idx = tr.col("c_emb")[rows]
    user_vectors = tr.col("user_emb")[feeds]
    early = np.flatnonzero(ts < GAP)
    archive_rows = np.flatnonzero(np.repeat(ts < GAP, m) & (emb_idx >= 0))
    rng = np.random.default_rng(941)
    sampled = np.sort(emb_idx[rng.choice(archive_rows, min(65536, len(archive_rows)), replace=False)])
    centers_i = codebook(tr.emb()[sampled], ITEMS, 118)
    centers_u = codebook(user_vectors[early], USERS, 119)
    print(f"Codebooks fit; {len(feeds)} held-out train feeds, {len(rows)} rows", flush=True)
    item = item_codes(tr.emb(), emb_idx, centers_i)
    user = np.repeat(assign(user_vectors, centers_u), m)
    vitem = item_codes(val.emb(), val.col("c_emb"), centers_i)
    vuser = np.repeat(assign(val.col("user_emb"), centers_u), val.M)
    val_ref = reference(WORK, False, None, int(val.c_off[-1]))
    vfr = val.feed_of_row()
    mu = np.add.reduceat(val_ref, val.c_off[:-1])/val.M
    sd = np.sqrt(np.add.reduceat((val_ref - mu[vfr])**2, val.c_off[:-1])/val.M)
    train_y = tr.col("c_target")[rows]
    train_pos = tr.col("c_pos")[rows]
    report = dict(protocol="train_s1_randomized_proxy_f4abc_residual_k64_u16_shrink32_mix025_v1",
                  group_source="Spherical k-means on TRAIN profiles strictly before Sep15, identical in both archive conditions",
                  teacher="Out-of-sample f4abc scores from models excluding s1. Models themselves used full training dates, including in gap stress.",
                  val_source="No validation targets in codebooks, calibration, mapping or feature inference. Named validation users excluded from all fitting rows.",
                  score_scale="Frozen + .25*raw_semantic_log_odds/(temperature*max(.25,per-feed f4abc raw score SD)).",
                  train_reference_tags=TAGS, inputs_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                      Path(__file__), MANIFEST, WORK/"train_rand_feeds.npy", WORK/"train_s1_feeds.npy")},
                  regimes={})
    OUT.mkdir(exist_ok=True)
    for name, subset in [("ordinary", np.ones(len(m), bool)), ("gap", ts < GAP)]:
        mask = np.repeat(subset, m)
        observed, expected, params = calibrate(ref[mask], train_y[mask], train_pos[mask], m[subset])
        global_b, conditional_b = coefficients(item[mask], user[mask], observed, expected)
        scale = SHARE/(params[0]*np.maximum(.25, sd[vfr]))
        global_delta = (scale*global_b[vitem]).astype(np.float32)
        personal_delta = (scale*conditional_b[vuser, vitem]).astype(np.float32)
        assert np.isfinite(global_delta).all() and np.isfinite(personal_delta).all()
        assert np.all(personal_delta[vitem == ITEMS] == 0)
        assert np.array_equal(global_delta[vuser == USERS], personal_delta[vuser == USERS])
        path = OUT / f"{name}.npz"
        np.savez_compressed(path, global_delta=global_delta, personal_delta=personal_delta,
                            tau=params[0], position=params[1:], global_bias=global_b, conditional_bias=conditional_b)
        report["regimes"][name] = dict(feeds=int(subset.sum()), rows=int(mask.sum()), tau=float(params[0]),
            nonzero_personal_share=float((personal_delta != 0).mean()),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(name, report["regimes"][name], flush=True)
    assert "c_target" not in val._c
    (OUT / "ready.json").write_text(json.dumps(report, indent=2))


def evaluate():
    report = json.loads((OUT / "ready.json").read_text())
    v = Split("val")
    labels = v.col("c_target")
    clean = np.load(WORK / "x_fut_val.npy", mmap_mode="r")[v.c_off[:-1], 0] <= 0
    keys = np.where(v.col("user_id") != 0, v.col("user_id"), -v.col("feed_id").astype(np.int64)-1)
    manifest = json.loads(MANIFEST.read_text())
    timestamp = v.col("ts").astype(np.int64)
    day = (timestamp + 10800)//86400
    for name, sfx in (("ordinary", "L"), ("gap", "G")):
        compact = WORK / "baseline_exports_20261117" / f"frozen_{sfx}.npy"
        base = np.load(compact) if compact.is_file() else baseline(WORK, manifest, sfx, v, {})
        assert base.dtype == np.float64 and base.shape == labels.shape
        delta_path = OUT / f"{name}.npz"
        assert hashlib.sha256(delta_path.read_bytes()).hexdigest() == report["regimes"][name]["sha256"]
        with np.load(delta_path) as p:
            scores = [base, base + p["global_delta"], base + p["personal_delta"]]
        base_nd, global_nd, personal_nd = [ndcg_groups(labels, s, v.c_off) for s in scores]
        assert abs(base_nd[clean].mean() - manifest[f"expected_{name}_clean"]) < 1e-8
        diffs = [personal_nd - base_nd, global_nd - base_nd, personal_nd - global_nd]
        r = report["regimes"][name]
        r["frozen_clean"] = float(base_nd[clean].mean())
        r["primary_personal_minus_frozen"], r["global_minus_frozen"], r["personal_minus_global"] = boot(diffs, clean, keys, 3000, 20261117)
        r["primary_day_slices"] = {str(int(k)):float(diffs[0][clean & (day == k)].mean()) for k in np.unique(day[clean])}
        print(name, r["primary_personal_minus_frozen"], flush=True)
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "evaluate"])
    arg = parser.parse_args()
    if arg.stage == "prepare":
        prepare()
    else:
        evaluate()
