"""Recompute both published OOF stackers after applying the same f5 observation cutoff as the eight neural models."""
import json
import os
import re
from time import perf_counter

os.environ["NUMBA_NUM_THREADS"] = "2"

import numpy as np
from catboost import CatBoost
from numba import set_num_threads

from codex_f5_density_pack import fill, NAMES
from codex_f5_missing_weight_steer import OUT as HORIZON
from codex_v19_fp32_eval import W, sources, baseline_check
from codex_exact18_family_eval import std
from codex_quick_rank_screen import paired_delta
from common import Split, ndcg_groups
from fk_feats import build, _infeed


def old_stack_sensor(v, cutoff):
    """The old fk_f5 averages duplicates at each item and timestamp before computing the future path."""
    t = Split("test")
    item = np.concatenate([s.col("c_item") for s in (v,t)]).astype(np.int64)
    clock = np.concatenate([s.col("ts") for s in (v,t)]).astype(np.int64)
    timestamp = np.repeat(clock, np.r_[v.M, t.M])
    raw = np.concatenate([s.col("c_f")[:,3:5] for s in (v,t)])
    keys, inverse, counts = np.unique((item << 32) + timestamp, return_inverse=True, return_counts=True)
    values = np.column_stack([np.bincount(inverse,weights=raw[:,k])/counts for k in range(2)])
    group = np.flatnonzero(np.r_[True,(keys[1:]>>32)!=(keys[:-1]>>32)])
    pos = np.arange(len(keys),dtype=np.int32)-np.repeat(group.astype(np.int32),np.diff(np.r_[group,len(keys)]))
    idx = inverse[:v.c_off[-1]]
    feed = v.feed_of_row()
    extras = np.zeros((v.n,4),dtype=np.float32)
    no_old = np.zeros(v.n,dtype=bool)
    original = np.load(W/"stale/x_f5_val.npy",mmap_mode="r")
    old_names = json.loads((W/"x_f5_names.json").read_text())
    cut = np.array(original,copy=True)
    past = {"f5p_d","f5p_dt","f5p_rel","f5_nearlier","f5_atmin","f5tr_d","f5tr_dt"}
    audits = {}
    for when in (int(clock.max()),cutoff):
        calc = fill(keys[idx],idx,(item[:len(idx)]<<32)+when,values[idx],keys,values,pos,extras,feed,no_old)
        for j,name in enumerate(old_names):
            if name in past:
                continue
            new = calc[:,NAMES.index(name)]
            if when==cutoff:
                cut[:,j] = new
            else:
                ref = original[:,j]
                np.testing.assert_array_equal(np.isfinite(new),np.isfinite(ref))
                valid = np.isfinite(ref)
                maximum = float(np.max(np.abs(new[valid]-ref[valid])))
                audits[name] = maximum
                assert maximum < 3e-6,(name,maximum)
    return cut,audits


def fitted_offset(v, tags, y, feed):
    lp = np.zeros(len(y))
    for tag in tags:
        p = np.load(W/f"nn_{tag}L_val.npy",mmap_mode="r")[:,0].astype(float)
        mx = np.maximum.reduceat(p,v.c_off[:-1])[feed]
        lp += p - (np.log(np.add.reduceat(np.exp(p-mx),v.c_off[:-1]))[feed]+mx)
    lp /= len(tags)
    slope, bias = 1., 0.
    for _ in range(30):
        prob = 1 / (1 + np.exp(-slope*lp-bias))
        error = prob-y
        w = prob*(1-prob)
        h = np.array([[(w*lp*lp).sum(),(w*lp).sum()],[(w*lp).sum(),w.sum()]])
        step = np.linalg.solve(h,[(error*lp).sum(),error.sum()])
        slope -= step[0]
        bias -= step[1]
    return (slope*lp+bias).astype(np.float32)


def trees(v, name, corrected, y, feed):
    joint = name=="rjl4"
    block = "f5r" if joint else "f5"
    tags = ("k2n","k2e","k2f","k2d") if joint else ("h2e","h2f","h2n","h2x","h2o","h2d")
    folder = "gjm" if joint else "gpm"
    log = (W/f"gpu_{'joint' if joint else 'l2'}_{name}.log").read_text(errors="replace")
    ends = {int(s):int(i) for s,i in re.findall(name+r" seed (\d+): clean [0-9.]+ it (\d+)",log)}
    assert set(ends)==set(range(4))
    cat = CatBoost().load_model(str(W/f"{folder}_{name}_0_0.cbm"))
    need = cat.feature_names_
    _, x, columns = build("val","stale",["base","x:"+block],["nn:"+k+"L" for k in tags])
    features = {k.replace("L_","_") if joint and k.startswith("nn_") else k:x[:,i] for i,k in enumerate(columns)}
    if joint:
        features["nn_mean_z"] = np.mean(np.stack([features[f"nn_{t}_0_z"] for t in tags]),axis=0)
    matrix = np.column_stack([features[n] for n in need])
    del features,x
    matrix[~np.isfinite(matrix)] = np.nan
    cut = matrix.copy()
    names = json.loads((W/f"x_{block}_names.json").read_text())
    for j,n in enumerate(names):
        assert n in need
        cut[:,need.index(n)] = corrected[:,j]
        if n in ("f5n_d","f5p_d"):
            for suffix,values in zip(("_z","_rk","_fm"),_infeed(corrected[:,j],v.c_off,v.M.astype(np.int64))):
                cut[:,need.index(n+suffix)] = values
    cut[~np.isfinite(cut)]=np.nan
    offset = fitted_offset(v,tags,y,feed)
    means = np.zeros((2,len(y)))
    for seed,end in ends.items():
        f = np.random.default_rng(100+seed).integers(0,5,v.n)[feed]
        for k in range(5):
            ix = np.flatnonzero(f==k)
            cat.load_model(str(W/f"{folder}_{name}_{seed}_{k}.cbm"))
            assert cat.feature_names_==need
            for a, data in enumerate((matrix,cut)):
                means[a,ix] += cat.predict(data[ix],prediction_type="RawFormulaVal",ntree_end=end,thread_count=5)/4
    native, stressed = (means+offset[None,:]).astype(np.float32)
    archived = np.load(W/f"pred_{name}_val.npy")
    max_error = float(np.max(np.abs(native-archived)))
    assert max_error < 2e-6,(name,max_error)
    return stressed,dict(native_max_abs=max_error,native_exact=bool(np.array_equal(native,archived)),
                         iterations=ends,weights_files=20,columns=len(need))


def main():
    start=perf_counter()
    set_num_threads(2)
    early = json.loads((HORIZON/"prepare.json").read_text())
    v,feed,_,_,native,masks,user = sources()
    y = v.col("c_target")
    old, proof = old_stack_sensor(v,early["cutoff"])
    r = np.load(HORIZON/"stress.npy",mmap_mode="r")
    current = np.load(W/"stale/x_f5r_val.npy",mmap_mode="r")
    from codex_f5_missing_weight_steer import CACHE
    origin = np.load(CACHE/"val/f5r.npy",mmap_mode="r")
    np.testing.assert_array_equal(current,origin)
    stacks,audits = {},{}
    for name,block in (("sbl6",old),("rjl4",r)):
        stacks[name],audits[name] = trees(v,name,block,y,feed)
        print(name,audits[name],flush=True)
    dest = W/"codex_f5_ensemble_horizon_v1"
    for tag, scores in stacks.items():
        np.save(dest / (tag+"_cut.npy"), scores)
    neural = np.load(dest/"neural_cut.npy")
    cut = .6*neural+sum(.2*std(stacks[t],v,feed) for t in stacks)
    np.save(dest/"ensemble_cut.npy",cut)
    reference = baseline_check(v,y,native,masks)
    cut_nd = ndcg_groups(y,cut,v.c_off)
    cut_nn = ndcg_groups(y,neural,v.c_off)
    report = {}
    for name in ("clean","early_clean","late_clean"):
        m=masks[name]
        report[name]=dict(ndcg=float(cut_nd[m].mean()),native=float(reference[m].mean()),
                          cost=paired_delta((cut_nd-reference)[m],user[m]),
                          cut_v19b_minus_v18b=paired_delta((cut_nd-cut_nn)[m],user[m]))
    evidence = dict(results=report, stack_replay=audits, old_sensor_replay=proof,cutoff=early["cutoff_msk"],
                    coverage=early["coverage"],seconds=perf_counter()-start,
                    scope="All 8 v19b neural components and both OOF stackers consume their f5 blocks restricted to the same archive cutoff. "
                          "Original labels are used only to reconstruct the historical baseline calibration and evaluate. "
                          "This is a diagnostic on VAL. Model parameters, ordinary historical TRAIN blocks and mix coefficients are fixed.")
    (dest/"all_stacks.json").write_text(json.dumps(evidence,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
