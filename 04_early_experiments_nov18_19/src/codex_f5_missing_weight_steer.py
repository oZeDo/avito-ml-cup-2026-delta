"""Shrink the common missing-observation direction in one frozen S5 first-layer matrix."""
import argparse
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import codex_v19_fp32_head as replay
from codex_modern_stack_inputs import digest, off, row_ids
from common import Split, ndcg_groups


TAG = "s5_g2e"
OUT = replay.W / "codex_f5_missing_weight_steer_v1"
CACHE = Path("E:/avito/cache_causal")
TARGET = .1471707566310004
ALPHA = .25
ARMS = ("native", "missing_shrink", "permuted_placebo")
FLAGS = ("f5n_d", "f5n_dt", "f5n_rel", "f5l_d", "f5l_dt", "f5max_d",
         "f5min_d", "f5n_up_s", "f4n_d", "f5n_slope", "f5n_frommin")


def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, allow_nan=False))


def bank(v, t):
    # The original GPU sort determines which raw reading represents equal item/time
    # keys. Deduplicate once before either timestamp horizon so the choice is shared.
    item = np.concatenate([s.col("c_item") for s in (v, t)]).astype(np.int64)
    clock = np.concatenate([s.col("ts") for s in (v, t)]).astype(np.int64)
    ts = np.repeat(clock, np.r_[v.M, t.M])
    raw = np.concatenate([s.col("c_f")[:,3:5] for s in (v,t)])
    original_key = (item << 22) + ts - clock.min()
    _, sort_idx = torch.sort(torch.from_numpy(original_key).cuda())
    order = sort_idx.cpu().numpy()
    first = np.r_[True, np.diff(original_key[order]) != 0]
    src = order[first]
    keys = (item[src] << 32) + ts[src]
    group = np.flatnonzero(np.r_[True, item[src[1:]] != item[src[:-1]]])
    position = np.arange(len(keys),dtype=np.int32)-np.repeat(group.astype(np.int32),np.diff(np.r_[group,len(keys)]))
    assert np.all(np.diff(keys)>0) and raw[:,1].min() == 0
    return (keys, raw[src], position, np.sort(clock), None)


def prepare():
    from numba import set_num_threads
    from codex_f5_density_pack import NAMES, feature_rows
    set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    v, t = Split("val"), Split("test")
    b = bank(v, t)
    ts=v.col("ts").astype(np.int64)
    items=v.col("c_item").astype(np.int64)
    q=(items<<32)+np.repeat(ts,v.M)
    ix=np.searchsorted(b[0],q,side="right").clip(max=len(b[0])-1)
    has=(b[0][ix]>>32==items)&(b[0][ix]>q)
    first_times=b[0][ix[has]] & ((1<<32)-1)
    times,counts=np.unique(first_times,return_counts=True)
    threshold=int(times[np.argmin(np.abs(np.cumsum(counts)-TARGET*len(q)))])
    assert threshold>ts.max()
    feeds=np.arange(v.n)
    old=np.load(CACHE/"val"/"f5r.npy",mmap_mode="r")
    assert np.array_equal(has,np.isfinite(old[:,0]))
    # Match the original archive with no cutoff before changing its horizon.
    proof=np.sort(np.random.default_rng(14025).choice(feeds,1200,replace=False))
    rr=row_ids(v.c_off[proof],v.M[proof])
    full=feature_rows(v,proof,b,b[3].max()-ts,b[3])
    expected=old[rr]
    equal=(full==expected)|(np.isnan(full)&np.isnan(expected))
    structural=[1,4,7,10,11,15,18,19,20,21]
    assert np.array_equal(np.isfinite(full),np.isfinite(expected)) and equal[:,structural].all()
    assert equal.mean()>.9999
    stress=feature_rows(v,feeds,b,threshold-ts,b[3])
    assert stress.shape==old.shape and np.isfinite(stress[:,0]).mean()<=TARGET+.0002
    near=np.isfinite(stress[:,0])
    assert abs(near.mean()-TARGET)<.0002
    vals=np.asarray(old)
    # The past, current, and all first-next values within the retained horizon
    # have the same observations as the original archive.
    for c in (3,4,5,11,15):
        stress[:,c]=vals[:,c]
    for key in FLAGS:
        j=NAMES.index(key)
        assert np.array_equal(np.isfinite(stress[:,j]),near)
        if j in (0,1,2,12,13,14,16):stress[near,j]=vals[near,j]
    second=np.isfinite(stress[:,17]);stress[second,17]=vals[second,17]
    assert np.all(stress[:,10]<=vals[:,10]) and np.all(stress[:,18:]<=vals[:,18:])
    np.save(OUT/"stress.npy",stress)
    tr=Split("train");fit=replay.data.select_feeds("devs1")
    mask=np.load(CACHE/"train_lag5"/"f5r_feeds.npy")
    # Uniform fitting-feeds, weighted here by their physical candidate rows.
    sample=np.sort(np.random.default_rng(63815).choice(fit,8192,replace=False))
    valid=mask[sample]; available=sample[valid]
    train_rows=row_ids(off(np.where(mask,tr.M,0))[available],tr.M[available])
    train_block=np.load(CACHE/"train_lag5"/"f5r.npy",mmap_mode="r")
    flag_index=[NAMES.index(k) for k in FLAGS]
    bad=~np.isfinite(train_block[train_rows][:,flag_index])
    missing_rows=int(tr.M[sample[~valid]].sum())
    mean=(bad.sum(axis=0)+missing_rows)/tr.M[sample].sum()
    write_time=datetime.fromtimestamp(threshold,timezone(timedelta(hours=3))).isoformat()
    by_day={}
    for day in np.unique((ts+10800)//86400):
        selected=np.repeat((ts+10800)//86400==day,v.M)
        by_day[str(np.datetime64(int(day),"D"))]=dict(rows=int(selected.sum()),regular=float(has[selected].mean()),stress=float(near[selected].mean()))
    save("prepare.json",dict(cutoff=threshold,cutoff_msk=write_time,coverage=float(near.mean()),
        target=TARGET,stress_sha=digest(stress),regular_sha=digest(old),coverage_by_day=by_day,
        full_rebuild_rows=len(rr),full_rebuild_agreement=float(equal.mean()),
        full_rebuild_agreement_by_column=equal.mean(0).tolist(),flags=list(FLAGS),fit_missing=mean.tolist(),
        fit_sample_sha=digest(sample),fit_sample_feeds=len(sample),fit_rows=int(tr.M[sample].sum()),
        fit_absent_rows=missing_rows,source_note="Same absolute closing time for all VAL items. Prior source = VAL and TEST published feature rows."))
    print("cutoff",write_time,"coverage",near.mean(),"native-source agreement",equal.mean(),flush=True)


class Edited(torch.nn.Module):
    def __init__(self, model, columns, mean):
        super().__init__()
        self.model=model; self.columns=columns
        layer=model.cnum[0]
        assert (layer.out_features,layer.in_features)==(320,417)
        self.old=layer.weight[:,columns].detach().clone()
        self.bias=layer.bias.detach().clone()
        # Each column shares the same first-future presence event. Preserve the
        # orthogonal complement and contract only their common direction.
        change=(-ALPHA*self.old.mean(1))[:,None].expand_as(self.old).contiguous()
        offset=-(change @ mean)
        self.edits=[(torch.zeros_like(change),torch.zeros_like(offset)),(change,offset),
                    (change.roll(160,0),offset.roll(160,0))]
        assert torch.allclose(self.edits[1][0].norm(),self.edits[2][0].norm())

    def forward(self,b):
        layer=self.model.cnum[0];scores=[]
        for delta,bias in self.edits:
            layer.weight[:,self.columns]=self.old+delta
            layer.bias.copy_(self.bias+bias)
            # The enclosing native scorer uses one autocast scope per batch.
            # Cast each edited FP32 matrix again instead of reusing its native
            # BF16 cache entry from an earlier arm of this same batch.
            with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                scores.append(self.model(b)[0])
        layer.weight[:,self.columns]=self.old
        layer.bias.copy_(self.bias)
        return scores[0],torch.stack(scores[1:],-1)


def score():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.35)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    pack=json.loads((OUT/"prepare.json").read_text())
    stress=np.load(OUT/"stress.npy",mmap_mode="r")
    assert digest(stress)==pack["stress_sha"]
    v=Split("val");source=replay.reference(TAG,v)
    native,cfg,checkpoint,scale=replay.load(TAG)
    names=json.loads((CACHE/"val"/"f5r_names.json").read_text())
    cols=[139*2+117+names.index(k) for k in FLAGS]
    assert cfg["crank"]==0 and len(names)==22
    model=Edited(native.cuda(),cols,torch.tensor(pack["fit_missing"],device="cuda",dtype=torch.float32)).eval()
    delta,bias=model.edits[1]
    metadata=dict(weight_delta_l2=float(delta.norm()),bias_delta_l2=float(bias.norm()),
                  edited_slice_l2=float(model.old.norm()),total_first_layer_l2=float(native.cnum[0].weight.detach().norm()),
                  native_sum_l2=float(model.old.sum(1).norm()),alpha=ALPHA,changed_columns=cols)
    table=replay.data.Table("val");parts=[];start=perf_counter()
    for mode in ("ordinary","stress"):
        reader=replay.BlindVal("val",hist_max=256,caus=1).open()
        i=replay.data.CAUS_BLOCKS.index("f5r")
        assert i==4 and reader.ca is reader.ca_sets[0]
        old,keep=reader.ca[i]
        assert digest(old)==pack["regular_sha"] and np.array_equal(keep,np.arange(22))
        if mode=="stress":reader.ca[i]=(stress,keep)
        out=replay.nn3_train.predict(model,reader,table,cells=30000,aux=True,workers=0)
        assert out.shape==(len(source),3) and np.isfinite(out).all()
        parts.append(out)
    scores=np.stack(parts,axis=1);parity=replay.parity(scores[:,0,0],source,v.c_off)
    assert parity["exact"]
    movements={}
    for i,env in enumerate(("ordinary","stress")):
        movements[env]={}
        for j in (1,2):
            d=scores[:,i,j].astype(np.float64)-scores[:,i,0]
            movements[env][ARMS[j]]=dict(changed=int(np.count_nonzero(d)),rms=float(np.sqrt(np.mean(d*d))))
            assert movements[env][ARMS[j]]["rms"]>0 and movements[env][ARMS[j]]["changed"]>1000
    np.save(OUT/"scores.npy",scores)
    save("sealed.json",dict(shape=list(scores.shape),columns=ARMS,environments=["ordinary","stress"],checkpoint_sha=checkpoint,
                           source_sha=replay.sha(Path(__file__)),scaler=scale,ingredients=metadata,
                           score_sha=digest(scores),reference_sha=digest(source),item_sha=digest(v.col("c_item")),
                           feed_sha=digest(v.col("feed_id")),offsets_sha=digest(v.c_off),parity=parity,
                           movements=movements,seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def evaluate():
    from codex_evaluate_frozen import zs
    from codex_modern_stack_v19b import ingredients,EXPECTED
    from codex_quick_rank_screen import paired_delta
    from codex_recent_embedding_residual import population
    pack=json.loads((OUT/"prepare.json").read_text())
    seal=json.loads((OUT/"sealed.json").read_text());p=np.load(OUT/"scores.npy")
    v=Split("val"); y=v.col("c_target")
    assert digest(p)==seal["score_sha"] and digest(v.col("c_item"))==seal["item_sha"]
    first,last,_=population(v);clean=np.load(replay.W/"x_fut_val.npy",mmap_mode="r")[v.c_off[:-1],0]<=0
    cohorts={"sep22":first[clean[first]],"sep24":last}
    key=np.where(v.col("user_id")>0,v.col("user_id"),-v.col("feed_id").astype(np.int64)-1)
    anchor=ingredients(v,"L")[0]; ref=ndcg_groups(y,anchor,v.c_off)
    assert abs(ref[clean].mean()-EXPECTED["L"])<1e-10 and seal["parity"]["exact"]
    base=zs(p[:,0,0].astype(np.float64),v)
    result={}
    rows_val=np.isfinite(np.load(CACHE/"val"/"f5r.npy",mmap_mode="r")[:,0])
    rows_stress=np.isfinite(np.load(OUT/"stress.npy",mmap_mode="r")[:,0])
    masks={"still_observed":rows_stress,"lost_under_stress":rows_val&~rows_stress,"missing_in_both":~rows_val}
    for name in ("standalone","one_s5_replaced_in_v19b"):
        res={};ordinary={}
        for i,env in enumerate(("ordinary","stress")):
            nd=[]
            for j in range(3):
                x=p[:,i,j].astype(np.float64)
                if name=="one_s5_replaced_in_v19b":x=anchor+.075*(zs(x,v)-base)
                nd.append(ndcg_groups(y,x,v.c_off))
            section={}
            for date,ids in cohorts.items():
                means={a:float(n[ids].mean()) for a,n in zip(ARMS,nd)}
                contrasts={}
                for a,b in ((1,0),(1,2),(2,0)):
                    contrasts[ARMS[a]+"_minus_"+ARMS[b]]=paired_delta((nd[a]-nd[b])[ids],key[ids])
                if i==0:ordinary[date]=[x[ids] for x in nd]
                else:
                    contrasts["native_stress_minus_native_ordinary"]=paired_delta(nd[0][ids]-ordinary[date][0],key[ids])
                    contrasts["edit_interaction_stress_minus_ordinary"]=paired_delta(
                        (nd[1]-nd[0])[ids]-(ordinary[date][1]-ordinary[date][0]),key[ids])
                section[date]=dict(means=means,comparisons=contrasts,feeds=len(ids),rows=int(v.M[ids].sum()))
                if name=="standalone":
                    # Row-level motion is descriptive and does not select an edit.
                    rr=row_ids(v.c_off[ids],v.M[ids])
                    shift=(p[:,i,1].astype(np.float64)-p[:,i,0])
                    mu=np.add.reduceat(shift,v.c_off[:-1])/v.M
                    shift=shift[rr]-np.repeat(mu[ids],v.M[ids])
                    last_group={}
                    for group,row_mask in masks.items():
                        select=row_mask[rr]
                        last_group[group]=dict(rows=int(select.sum()),target_rows=int(y[rr][select].sum()),
                            mean_centered_logit_delta=float(shift[select].mean()),
                            mean_positive_centered_logit_delta=float(shift[select&(y[rr]>0)].mean()))
                    section[date]["row_motion_by_observation"]=last_group
            res[env]=section
        result[name]=res
    main=result["standalone"]
    hi=main["stress"]["sep24"]["comparisons"];lo=main["stress"]["sep22"]["comparisons"]
    c="missing_shrink_minus_native"; alt="missing_shrink_minus_permuted_placebo"
    passed=hi[c]["delta"]>=.001 and hi[c]["ci95"][0]>0 and hi[alt]["ci95"][0]>0 and lo[c]["delta"]>0 and main["ordinary"]["sep24"]["comparisons"][c]["delta"]>=0
    save("result.json",dict(prepare=pack,sealed=seal,results=result,passed=bool(passed),sum_check=float(ref[clean].mean()),
        stress_scope="Only the single .075 S5 member is stressed in v19b. Seven networks and both VAL-tuned stackers retain their ordinary archived scores."))
    print("passed",bool(passed),"primary",hi[c],"placebo",hi[alt],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("prepare","score","evaluate"))
    {"prepare":prepare,"score":score,"evaluate":evaluate}[p.parse_args().mode]()
