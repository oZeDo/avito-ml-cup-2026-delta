"""TRAIN-only next-category transitions with temporal, user-disjoint s1 evaluation."""
import argparse
import json
import os
from pathlib import Path
import time

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[name] = "3"

import numpy as np
from numba import njit
from common import Split, ndcg_groups
from codex_evaluate_frozen import boot
from experiment_item_archive import WORK, FROZEN, BASE_SHA, EXPECTED, row_indices, sha

OUT = WORK/"codex_history_category_prior_v1"
CUTOFF,BEGIN,END = 1789419600,1789592400,1789851600
LAGS = (1,2,4,8)
WEIGHTS = (.50,.25,.15,.10)
STRENGTH = .08
CLIP = 2.5


@njit
def count_prefixes(feeds,off,cat,etype,source,item):
    marginal = np.zeros(64,np.int64)
    single = np.zeros((4,64,64),np.int32)
    typed = np.zeros((4,64,11,32,64),np.int32)
    pair = np.zeros((64,64,64),np.int32)
    skipped_same_item = 0
    for f in feeds:
        a,b = off[f],off[f+1]
        for k in range(a,b-8):
            if etype[k] != 1 or source[k] != 1 or cat[k] <= 0 or item[k] <= 0:
                continue
            seen = False
            for j in range(1,9):
                if item[k+j] == item[k]:
                    seen = True
            if seen:
                skipped_same_item += 1
                continue
            t = cat[k]
            marginal[t] += 1
            for j,lag in enumerate(LAGS):
                z = k+lag
                single[j,cat[z],t] += 1
                typed[j,cat[z],etype[z],source[z],t] += 1
            pair[cat[k+1],cat[k+2],t] += 1
    return marginal,single,typed,pair,skipped_same_item


def normalize_counts(marginal,single,typed,pair):
    global_p = (marginal+.25)/(marginal.sum()+16)
    # 40/80/60 are fixed pseudo-counts. Typed lags and bigrams shrink to the
    # corresponding untyped lag, which itself shrinks to the global category prior.
    singles = (single+40*global_p)/(single.sum(-1,keepdims=True)+40)
    types = np.empty_like(typed,dtype=np.float32)
    for j in range(4):
        types[j] = (typed[j]+80*singles[j,:,None,None,:])/(typed[j].sum(-1,keepdims=True)+80)
    pairs = (pair+60*singles[0,:,None,:])/(pair.sum(-1,keepdims=True)+60)
    return global_p,singles,types,pairs


@njit
def priors(starts,ends,cat,etype,source,global_p,typed,pairs):
    n = len(starts)
    recent = np.zeros((n,64))
    transition = np.zeros((n,64))
    for j in range(n):
        a,b = starts[j],ends[j]
        # A query with empty history receives precisely the global prior in both arms.
        a_recent = 2.*global_p.copy()
        for i in range(a,min(b,a+64)):
            if cat[i] > 0:
                a_recent[cat[i]] += np.exp(-(i-a)/8.)
        recent[j] = a_recent/a_recent.sum()
        available_w = 0.
        for k, lag in enumerate(LAGS):
            h = a+lag-1
            if h < b:
                w = WEIGHTS[k]
                transition[j] += w*typed[k,cat[h],etype[h],source[h]]
                available_w += w
        if b >= a + 2:
            transition[j] += .50*pairs[cat[a],cat[a+1]]
            available_w += .50
        transition[j] = transition[j]/available_w if available_w else global_p
    return recent,transition


def select(s):
    held = np.load(WORK/"train_s1_feeds.npy")
    uid,ts = s.col("user_id"),s.col("ts")
    ix = np.flatnonzero((ts[held] >= BEGIN) & (ts[held] < END) & (uid[held] > 0))
    query_users = np.unique(uid[held[ix]])
    f = np.flatnonzero((ts < CUTOFF) & (uid > 0) & ~np.isin(uid,query_users))
    sort = np.lexsort((s.col("feed_id")[f],ts[f],uid[f]))
    f = f[sort]
    f = np.sort(f[np.r_[uid[f[1:]] != uid[f[:-1]], True]])
    assert ts[f].max() < CUTOFF <= ts[held[ix]].min() and not np.intersect1d(uid[f],query_users).size
    assert np.unique(uid[f]).size == len(f)
    return held,ix,f


def compute(s,feeds,tables):
    global_p,_,typed,pairs = tables
    a,b = s.h_off[feeds],s.h_off[feeds+1]
    return priors(a,b,s.col("h_cat"),s.col("h_et"),s.col("h_es"),global_p,typed,pairs)


def history_test(s,feeds,tables):
    # Hold out exactly one eligible prefix per evaluation user, independent of
    # the fitting users. Category and all newer events stay outside its features.
    uid = s.col("user_id")[feeds]
    _,ids = np.unique(uid,return_index=True)
    a,b = s.h_off[feeds[ids]],s.h_off[feeds[ids]+1]
    hc,et,es,it = (s.col(x) for x in ("h_cat","h_et","h_es","h_item"))
    starts,ends,targets = [],[],[]
    for lo,hi in zip(a,b):
        eligible = np.flatnonzero((hc[lo:hi] > 0) & (et[lo:hi] == 1) & (es[lo:hi] == 1))
        for shift in eligible:
            k = lo+shift
            if k+8 >= hi:
                break
            if it[k] > 0 and not np.any(it[k+1:k+9] == it[k]):
                starts.append(k+1)
                ends.append(hi)
                targets.append(hc[k])
                break
    gp,_,typed,pairs = tables
    r,p = priors(np.asarray(starts),np.asarray(ends),hc,et,es,gp,typed,pairs)
    labels = np.asarray(targets)
    idx = np.arange(len(labels))
    return {"unique_users_and_prefixes":len(labels),
            "global_ce":float(-np.log(gp[labels]).mean()),
            "recency_ce":float(-np.log(r[idx,labels]).mean()),
            "transition_ce":float(-np.log(p[idx,labels]).mean()),
            "recency_top1":float((r.argmax(1)==labels).mean()),"transition_top1":float((p.argmax(1)==labels).mean())}


def standardize(x,rows,off):
    m = np.diff(off)
    c = x-(np.add.reduceat(x,off[:-1])/m)[rows]
    return c/((np.add.reduceat(c*c,off[:-1])/m)**.5+1e-9)[rows]


def s1_score(held,idx,s):
    raw_off = np.r_[0,np.cumsum(s.M[held],dtype=np.int64)]
    keep = row_indices(raw_off,idx)
    feeds = held[idx]
    off = np.r_[0,np.cumsum(s.M[feeds],dtype=np.int64)]
    rf = np.repeat(np.arange(len(feeds)),s.M[feeds])
    base = np.zeros(len(keep))
    for tag in ("f4a","f4b","f4c"):
        args = json.loads((WORK/f"nn_{tag}_log.json").read_text())["args"]
        parent = json.loads((WORK/f"nn_{args['init']}_log.json").read_text())["args"]
        assert args["feeds"]=="dev" and parent["feeds"]=="full" and not parent["init"]
        assert not args.get("val_mix",0) and not parent.get("val_mix",0)
        pred = np.load(WORK/f"nn_{tag}_trs1_last.npy",mmap_mode="r")
        assert len(pred)==raw_off[-1]
        base += standardize(pred[keep,0].astype(np.float64),rf,off)/3.
    return base


def score(s,feeds,baseline,tables,primary,secondary=False):
    gp,_,_,_ = tables
    recent,transition = compute(s,feeds,tables)
    np.testing.assert_allclose(recent.sum(1),1.,atol=2e-6)
    np.testing.assert_allclose(transition.sum(1),1.,atol=2e-6)
    rows = row_indices(s.c_off,feeds)
    rid = np.repeat(np.arange(len(feeds)),s.M[feeds])
    off = np.r_[0,np.cumsum(s.M[feeds],dtype=np.int64)]
    cat = s.col("c_cat")[rows]
    y = s.col("c_target")[rows]
    def correction(p):
        # A feed-specific constant cancels in ranking; explicitly center so a
        # one-category feed gets an exact zero adjustment in every candidate.
        x = np.clip(p[rid,cat],-CLIP,CLIP)
        return STRENGTH*(x-(np.add.reduceat(x,off[:-1])/s.M[feeds])[rid])
    nd = {"base":ndcg_groups(y,baseline,off)}
    for name,lr in (("recency_global",np.log(recent/gp)),("transition_global",np.log(transition/gp)),
                    ("transition_recent",np.log(transition/recent))):
        nd[name] = ndcg_groups(y,baseline+correction(lr),off)
    counts = np.bincount(rid*64+cat,minlength=len(feeds)*64).reshape(len(feeds),64)
    mixed = counts.max(1)/s.M[feeds] < .7
    unfamiliar = np.zeros(len(feeds),bool)
    hc = s.col("h_cat")
    for i,f in enumerate(feeds):
        lo,hi = off[i:i+2]
        clicked = cat[lo:hi][y[lo:hi] > 0]
        old = hc[s.h_off[f]:min(s.h_off[f+1],s.h_off[f]+20)]
        unfamiliar[i] = not np.any(np.isin(clicked,old))
    uid = s.col("user_id")[feeds].astype(np.int64)
    keys = np.where(uid!=0,uid,-1-s.col("feed_id")[feeds].astype(np.int64))
    contrasts = (("transition_recent","base"),("transition_global","base"),("recency_global","base"),
                 ("transition_global","recency_global"))
    delta = [nd[x]-nd[y_] for x,y_ in contrasts]
    masks = {"primary":primary,"mixed":primary & mixed,"all_click_categories_unfamiliar":primary & unfamiliar,
             "mixed_and_unfamiliar":primary & mixed & unfamiliar}
    if secondary:
        masks["all_late"] = np.ones(len(feeds),bool)
    result = {}
    for k,mask in masks.items():
        if not mask.any():
            continue
        values = boot(delta,mask,keys,2000,20261118)
        result[k] = {"feeds":int(mask.sum()),"scores":{n:float(v[mask].mean()) for n,v in nd.items()},
                     "deltas":{f"{x}_minus_{y_}":v for (x,y_),v in zip(contrasts,values)}}
    return result


def main():
    OUT.mkdir(exist_ok=True)
    start = time.monotonic()
    s = Split("train")
    held,idx,fit = select(s)
    query = held[idx]
    print("fit users",len(fit),"history events",int(s.H[fit].astype(np.int64).sum()),"query",len(query),flush=True)
    inputs = [s.h_off,s.col("h_cat"),s.col("h_et"),s.col("h_es"),s.col("h_item")]
    counts = count_prefixes(fit,*inputs)
    tables = normalize_counts(*counts[:4])
    n = int(counts[0].sum())
    assert all(a.sum()==n for a in counts[1]) and all(a.sum()==n for a in counts[2]) and counts[3].sum()==n
    random = np.load(WORK/"train_rand_feeds.npy")[query]
    report = {"fit_known_users":len(fit),"fit_history_events":int(s.H[fit].astype(np.int64).sum()),
              "history_click_prefix_examples":n,"repeats_excluded":int(counts[4]),
              "fit_max_ts":int(s.col("ts")[fit].max()),"query_min_ts":int(s.col("ts")[query].min()),
              "user_overlap":int(len(np.intersect1d(s.col("user_id")[fit],s.col("user_id")[query]))),
              "late_s1_feeds":len(query),"inferred_random_s1_feeds":int(random.sum()),
              "fixed_weight":STRENGTH,"fixed_clip":CLIP,"lags":LAGS,"lag_weights":WEIGHTS,
              "primary":"fixed transition/recency incremental log prior versus frozen f4 on inferred-random late s1",
              "history_prefix_holdout":history_test(s,query,tables),"source_sha256":sha(__file__)}
    print("prefix heldout",report["history_prefix_holdout"],flush=True)
    report["s1"] = score(s,query,s1_score(held,idx,s),tables,random,secondary=True)
    primary_result = report["s1"]["primary"]["deltas"]["transition_recent_minus_base"]
    report["official_val"] = {"status":"not opened because primary S1 delta did not exceed zero"}
    print("S1 primary",primary_result,flush=True)
    if primary_result["delta"] > 0.:
        v = Split("val")
        f = np.arange(v.n)
        clean = np.load(WORK/"x_fut_val.npy",mmap_mode="r")[v.c_off[:-1],0] <= 0
        report["official_val"] = {}
        for domain,digest in BASE_SHA.items():
            p = FROZEN/f"frozen_{domain}.npy"
            assert sha(p) == digest
            result = score(v,f,np.load(p),tables,clean)
            assert abs(result["primary"]["scores"]["base"]-EXPECTED[domain]) < 1e-8
            report["official_val"][domain] = result
    report["elapsed_s"] = time.monotonic()-start
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    print(OUT/"report.json",flush=True)


if __name__ == "__main__":
    main()
