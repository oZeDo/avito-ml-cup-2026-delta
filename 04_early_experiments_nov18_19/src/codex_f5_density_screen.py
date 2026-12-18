"""Choose a public-like f5 grid using public covariates and independent item buckets only."""
import json
import time
from pathlib import Path

import numpy as np

from common import Split
from codex_modern_stack_inputs import digest, off
from codex_weekend_cut13_prepare import WORK
import codex_stage_s1_surrogate as sur


OUT=WORK/"codex_f5_density_screen_v1.json"
ROOT=Path("E:/avito/cache_causal")
LEVELS=(1.,1.25,1.5,2.,3.)
FIELDS=("next","atmin_next","low_next","dt_0_6","dt_6_24","dt_24_48","dt_after48")
DT=np.array([6,24,48],np.float64)
BUCKETS=(3,11)


def feeds(s):
    f,forbidden,_,q,_=sur.selection(s)
    ids={};receipt={}
    for k in (21,22):
        batches=sur.previous.data.make_batches(s.M,f,10000,True,k*100,1024)
        receipt[k]=sur.AUDIT(batches,s,forbidden,q)
        ids[k]=np.sort(np.concatenate(batches[:3500]))
    assert receipt[21]["schedule_sha"]==sur.SCHEDULE
    return ids,receipt


def selected_rows(s,mask):
    item=s.col("c_item");rr=[];ii=[]
    for a in range(0,len(item),2_000_000):
        x=item[a:a+2_000_000];h=(x.astype(np.uint32)*np.uint32(2654435761))>>27
        idx=np.flatnonzero((x>0)&((h==BUCKETS[0])|(h==BUCKETS[1])))+a
        f=np.searchsorted(s.c_off[1:],idx,side="right")
        keep=mask[f]
        rr.append(idx[keep].astype(np.int32));ii.append(f[keep].astype(np.int32))
    return np.concatenate(rr),np.concatenate(ii)


def remaining(s,reference):
    # Same published query time receives the same observation boundary when replayed.
    # Feed ID is used only for sampling a quantile independently of candidates.
    feed=s.col("feed_id").astype(np.uint32)
    h=feed*np.uint32(2654435761)
    return np.sort(reference)[(h.astype(np.uint64)*len(reference)>>32).astype(np.int64)]


def stat(dt,atmin,small,include):
    v=dt[include];floor=atmin[include];low=small[include];ok=np.isfinite(v)
    hist=np.bincount(np.searchsorted(DT,v[ok],side="left"),minlength=4)
    return np.r_[ok.mean(),ok[floor].mean(),ok[low].mean(),hist/len(v)]


def next_dt(keys,query):
    take=np.searchsorted(keys,query,side="right")
    r=keys[np.minimum(take,len(keys)-1)]
    good=(take<len(keys)) & ((query>>32)==(r>>32))
    return np.where(good,(r-query)/3600.,np.inf)


def main():
    now=time.monotonic()
    tr,te,va=map(Split,("train","test","val"))
    ids,receipt=feeds(tr)
    train_ts=tr.col("ts").astype(np.int64)
    rng=np.random.default_rng(5).random(tr.n)
    rf=np.load(WORK/"train_rand_feeds.npy")
    threshold=.0273/rf.mean()
    grid=rf & (rng<threshold)
    grid3=rf & (rng<threshold*max(LEVELS))
    gridtime=np.sort(train_ts[grid]);assert len(gridtime)==86065
    # fa_total from fully observed native f5r: stored +inf is transformed into a
    # zero-valued observation with the explicit missing flag set by RankerV3.
    assert "fa_total" not in sur.previous.data.CAUS_DROP
    names=json.loads((ROOT/"train_lag5"/"f5r_names.json").read_text())
    assert names.index("fa_total")==21
    tot=len(gridtime)-np.searchsorted(gridtime,train_ts,side="right")
    cov=np.load(ROOT/"train_lag5"/"f5r_feeds.npy")
    caoff=off(np.where(cov,tr.M,0))
    fa=np.load(ROOT/"train_lag5"/"f5r.npy",mmap_mode="r")[:,21]
    for seed,f in ids.items():
        bad=tot[f]>=65520
        available=cov[f]
        assert np.array_equal(np.isinf(fa[caoff[f[available]]]),bad[available])
        receipt[seed].update(fa_total_infinite_feeds=int(bad.sum()),fa_total_infinite_rows=int(tr.M[f[bad]].sum()))
    query=np.zeros(tr.n,bool);query[np.union1d(ids[21],ids[22])]=True
    rr,own=selected_rows(tr,query|grid3)
    it=tr.col("c_item")[rr].astype(np.int64)
    key=(it<<32)+train_ts[own]
    use=query[own]; qr,qf=rr[use],own[use];qk=key[use];qi=it[use]
    floor,low=tr.col("c_f")[qr,4]<=1e-6,tr.col("c_f")[qr,4]<.02
    buck=(qi.astype(np.uint32)*np.uint32(2654435761))>>27
    te_ts=te.col("ts").astype(np.int64)
    e=np.argsort(te_ts,kind="stable")[:int(.3*te.n)]
    te_rows=te.feed_of_row();pub=np.isin(te_rows,e)
    fields=np.load(ROOT/"test"/"f5r.npy",mmap_mode="r")
    actual_floor=fields[:,names.index("f5_atmin")]==1
    np.testing.assert_array_equal(actual_floor,te.col("c_f")[:,4]<=1.e-6)
    te_dt=fields[:,names.index("f5n_dt")].astype(float)
    te_buckets=(te.col("c_item").astype(np.uint32)*np.uint32(2654435761))>>27
    selected=[buck==b for b in BUCKETS]
    target=stat(te_dt,actual_floor,te.col("c_f")[:,4]<.02,pub)
    target_split=[stat(te_dt,actual_floor,te.col("c_f")[:,4]<.02,pub&(te_buckets==b)) for b in BUCKETS]
    cap=remaining(tr,te_ts.max()-te_ts[e])[qf]/3600.
    weights=np.vstack([np.isin(qf,f) for f in ids.values()]).sum(0)
    assert (weights>=1).all()
    vr,vf=selected_rows(va,np.ones(va.n,bool))
    vk=(va.col("c_item")[vr].astype(np.int64)<<32)+va.col("ts")[vf]
    def report(dt):
        res={}
        for nm,mask in zip(("calibration","holdout"),selected):
            # A query appearing in both seed schedules receives two exposures.
            rep=np.repeat(np.flatnonzero(mask),weights[mask])
            values=stat(dt,floor,low,rep)
            res[nm]=dict(vector=values.tolist(),rms=float(np.sqrt(np.mean((values-target)**2))),
                         rms_to_bucket_matched_test=float(np.sqrt(np.mean((values-target_split[0 if nm=="calibration" else 1])**2))),
                         fit_rows=len(rep),low=int(low[rep].sum()),floor=int(floor[rep].sum()))
        return res
    bas=None;results={};train_only={}
    for m in LEVELS:
        bank=np.sort(key[grid3[own] & (rng[own]<threshold*m)])
        raw=next_dt(bank,qk)
        if m==1.:
            bas=report(raw)
            avail=cov[qf]
            old_rows=caoff[qf[avail]]+(qr[avail]-tr.c_off[qf[avail]])
            orig=np.load(ROOT/"train_lag5"/"f5r.npy",mmap_mode="r")
            assert np.array_equal(np.isfinite(raw[avail]),np.isfinite(orig[old_rows,0]))
            assert np.array_equal(floor[avail],orig[old_rows,15]==1)
        train_only[str(m)]=report(np.where(raw<=cap,raw,np.inf))
        full=np.minimum(raw,next_dt(np.sort(vk),qk))
        results[str(m)]=report(np.where(full<=cap,full,np.inf))
    best=min(results,key=lambda k:results[k]["calibration"]["rms"])
    res=dict(labels_read=False,fields=FIELDS,multipliers=LEVELS,public_hours=[float(np.min(cap)),float(np.max(cap))],
             target=target.tolist(),targets_by_listing_bucket=[v.tolist() for v in target_split],calibration_bucket=BUCKETS[0],holdout_bucket=BUCKETS[1],
             observed=bas,public_windows_with_val=results,public_windows_train_only=train_only,
             chosen_density=best,fit=receipt,seconds=time.monotonic()-now,seedgrid=5,
             sampling="Two actual stage schedules; two deterministic 1/32 listing buckets with every appearance. Fixed primary target is the complete label-free Public; per-bucket Public diagnostics expose sampling variability. If the archive has no feed in a requested window, it supplies zero observations.")
    OUT.write_text(json.dumps(res,indent=2))
    print("baseline",bas["holdout"],"target",target,"chosen",best,flush=True)
    for k,d in results.items():print(k,d["holdout"]["rms"],d["holdout"]["vector"],flush=True)


if __name__=="__main__":
    main()
