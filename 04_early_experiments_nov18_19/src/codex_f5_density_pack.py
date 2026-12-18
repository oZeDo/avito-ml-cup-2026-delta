"""Build the physically observed 22-column f5 block only for actual 3500-step TRAIN feeds."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit, prange, set_num_threads
from codex_f5_density_screen import WORK, ROOT, OUT as SCREEN, feeds, remaining
from codex_modern_stack_inputs import digest, off, row_ids
from codex_ndcgw_train import sha
from common import Split


OUT=WORK/"codex_f5_density_stage_v1"
NAMES=("f5n_d","f5n_dt","f5n_rel","f5p_d","f5p_dt","f5p_rel","f5l_d","f5l_dt",
       "f5max_d","f5min_d","f5_nlater","f5_nearlier","f5n_up_s","f4n_d","f5n_slope",
       "f5_atmin","f5n_frommin","f5n2_d","fa_6h","fa_24h","fa_48h","fa_total")
P=1.25
BASE_PROOF="49aeb396b4a657e6c2477eb0522cdaae274e591ef0806fe3c3715fc82f3e6ff4"


def write(path,x):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(path)


def sensor_arrays(s,sel):
    m=s.M[sel].astype(np.int64)
    rows=row_ids(s.c_off[sel],m)
    k=(s.col("c_item")[rows].astype(np.int64)<<32)+np.repeat(s.col("ts")[sel],m)
    return k,s.col("c_f")[rows,3:5].copy(),s.col("ts")[sel].copy()


def bank(tr,va,scale,include_val):
    rf=np.load(WORK/"train_rand_feeds.npy")
    grid=np.flatnonzero(rf&(np.random.default_rng(5).random(tr.n)<.0273*scale/rf.mean()))
    k,x,t=sensor_arrays(tr,grid)
    if include_val:
        k2,x2,t2=sensor_arrays(va,np.arange(va.n))
        k,x,t=np.r_[k,k2],np.r_[x,x2],np.r_[t,t2]
    order=np.argsort(k,kind="stable")
    keys=k[order];first=np.r_[True,keys[1:]!=keys[:-1]]
    v=x[order[first]];keys=keys[first]
    item=keys>>32
    starts=np.flatnonzero(np.r_[True,item[1:]!=item[:-1]])
    pos=np.arange(len(item),dtype=np.int32)-np.repeat(starts.astype(np.int32),np.diff(np.r_[starts,len(item)]))
    return keys,v,pos,np.sort(t).astype(np.int64),dict(train_feeds=len(grid),train_feed_sha=digest(grid),val_feeds=va.n if include_val else 0,
               unique_item_stamps=len(keys),duplicate_item_stamps=int(len(k)-len(keys)),keys_sha=digest(keys),sensor_values_sha=digest(v))


@njit(parallel=True)
def fill(key,hit,maxkey,current,keys,val,pos,fa,owner,old_missing):
    out=np.full((len(key),22),np.nan,np.float32)
    for i in prange(len(key)):
        k=key[i];item=k>>32;j=hit[i];f4=float(np.float64(current[i,0]));f5=float(np.float64(current[i,1]));f=owner[i]
        out[i,10]=0.;out[i,11]=0.;out[i,15]=1. if f5<=1.e-6 else 0.
        for c in range(4):
            out[i,18+c]=fa[f,c]
        if old_missing[f]:
            out[i,21]=np.inf
        if j>0 and keys[j-1]>>32==item:
            v0=np.float64(val[j-1,1]);dp=f5-v0
            out[i,3]=dp;out[i,4]=(k-keys[j-1])/3600.;out[i,5]=dp/(v0+.02);out[i,11]=pos[j-1]+1
        if j<len(keys) and keys[j]==k:j+=1
        if j==len(keys) or keys[j]>maxkey[i] or keys[j]>>32!=item:continue
        v1=np.float64(val[j,1]);dn=v1-f5;dt=(keys[j]-k)/3600.
        out[i,0]=dn;out[i,1]=dt;out[i,2]=dn/(f5+.02)
        out[i,12]=np.sign(np.rint(dn*1.e5));out[i,13]=np.float64(val[j,0])-f4
        out[i,14]=dn/max(dt,.05);out[i,16]=1. if f5<=1.e-6 and v1>1.e-6 else 0.
        p=j+1;vlo=v1;vhi=v1
        while p<len(keys) and keys[p]<=maxkey[i] and keys[p]>>32==item:
            current5=np.float64(val[p,1]);vlo=min(vlo,current5);vhi=max(vhi,current5)
            if p==j+1:out[i,17]=current5-f5
            p+=1
        out[i,10]=p-j;out[i,6]=np.float64(val[p-1,1])-f5;out[i,7]=(keys[p-1]-k)/3600.
        out[i,8]=vhi-f5;out[i,9]=vlo-f5
    return out


def feature_rows(tr,ids,b,cap,old_clock):
    keys,v,pos,clock,_=b
    m=tr.M[ids].astype(np.int64);local=np.repeat(np.arange(len(ids),dtype=np.int32),m)
    rows=row_ids(tr.c_off[ids],m)
    ts=tr.col("ts")[ids].astype(np.int64)
    key=(tr.col("c_item")[rows].astype(np.int64)<<32)+ts[local]
    horizon=cap[ids]
    bounds=ts[:,None]+np.minimum(horizon[:,None],np.array([21600,86400,172800,1<<24])[None,:])
    fa=np.searchsorted(clock,bounds,side="right")-np.searchsorted(clock,ts,side="right")[:,None]
    missing=(len(old_clock)-np.searchsorted(old_clock,ts,side="right"))>=65520
    arr=fill(key,np.searchsorted(keys,key),key+horizon[local],tr.col("c_f")[rows,3:5],keys,v,pos,fa,local,missing)
    with np.errstate(over="ignore"):
        return arr.astype(np.float16)


def smoke(tr,va):
    b=bank(tr,va,1.,False)
    mask=np.load(ROOT/"train_lag5"/"f5r_feeds.npy");feeds0=np.flatnonzero(mask)
    f=np.sort(np.random.default_rng(25019).choice(feeds0,2000,replace=False));offset=off(np.where(mask,tr.M,0))
    expected=np.load(ROOT/"train_lag5"/"f5r.npy",mmap_mode="r")[row_ids(offset[f],tr.M[f])]
    got=feature_rows(tr,f,b,np.full(tr.n,1<<22,np.int64),b[3])
    x=got.astype(float);y=expected.astype(float)
    same=(x==y)|(np.isnan(x)&np.isnan(y))
    bad=np.isfinite(x)!=np.isfinite(y)
    # Sparse exact-second duplicates can select different readings on different
    # sort backends. All coverage, timing and counting columns must match exactly.
    structural=[1,4,7,10,11,15,18,19,20,21]
    assert not bad.any() and same[:,structural].all()
    dif=np.where(np.isfinite(x)&np.isfinite(y),np.abs(np.nan_to_num(x,nan=0,posinf=0)-np.nan_to_num(y,nan=0)),0.)
    receipt=dict(feeds=len(f),rows=len(x),same_by_column=same.mean(0).tolist(),max_abs_by_column=dif.max(0).tolist(),
               same_fraction=float(same.mean()),finite_mismatches=int(bad.sum()),structural_bitexact=True)
    assert same.mean()>.998,receipt
    return receipt


def main(smoke_only):
    set_num_threads(3 if smoke_only else min(8,__import__("numba").config.NUMBA_NUM_THREADS))
    tr=Split("train");va=Split("val")
    names=json.loads((ROOT/"train_lag5"/"f5r_names.json").read_text())
    assert tuple(names)==NAMES
    evidence=smoke(tr,va);print("SMOKE",evidence,flush=True)
    if smoke_only:return
    OUT.mkdir(exist_ok=True)
    if (OUT/"pack.json").exists():
        old=json.loads((OUT/"pack.json").read_text())
        assert old["source_sha"]==sha(__file__) and old["scores_file_sha"]==sha(OUT/"sensors.npy")
        return
    screen=json.loads(SCREEN.read_text());assert float(screen["chosen_density"])==P
    k,proof=feeds(tr)
    assert all(proof[seed]["schedule_sha"]==screen["fit"][str(seed)]["schedule_sha"] for seed in k)
    ix=np.union1d(k[21],k[22]);include=np.zeros(tr.n,bool);include[ix]=True
    offsets=off(np.where(include,tr.M,0))
    te=Split("test");t=te.col("ts").astype(np.int64)
    public=np.argsort(t,kind="stable")[:int(.3*te.n)]
    cap=remaining(tr,t.max()-t[public])
    b=bank(tr,va,P,True)
    tr_ts=tr.col("ts").astype(np.int64);rf=np.load(WORK/"train_rand_feeds.npy")
    old_clock=np.sort(tr_ts[rf&(np.random.default_rng(5).random(tr.n)<.0273/rf.mean())])
    tmp=OUT/"sensors.partial.npy"
    arr=np.lib.format.open_memmap(tmp,mode="w+",shape=(int(offsets[-1]),22),dtype=np.float16)
    for j in range(0,len(ix),4096):
        ids=ix[j:j+4096]
        arr[offsets[ids[0]]:offsets[ids[-1]+1]]=feature_rows(tr,ids,b,cap,old_clock)
        if j%(4096*32)==0:print("pack",j,len(ix),flush=True)
    arr.flush();del arr;tmp.replace(OUT/"sensors.npy");np.save(OUT/"offsets.npy",offsets)
    write(OUT/"pack.json",dict(scale=P,original_missing_fa_total_preserved=True,fit_feeds=len(ix),rows=int(offsets[-1]),
              query_feeds_sha=digest(ix),offsets_sha=digest(offsets),cap_sha=digest(cap),scores_file_sha=sha(OUT/"sensors.npy"),
              source_sha=sha(__file__),screen_sha=sha(SCREEN),smoke=evidence,bank=b[-1],schedules=proof,names=NAMES))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--smoke",action="store_true")
    main(ap.parse_args().smoke)
