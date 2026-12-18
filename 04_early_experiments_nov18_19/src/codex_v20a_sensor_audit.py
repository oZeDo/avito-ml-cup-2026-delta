"""Independent all-row clock/count audit and raw-value reconstruction at both fixed f5 cutoffs."""
import numpy as np

from codex_v20a_horizons import C,OUT,NAMES,SENS,TARGET,read,write,digest
from common import Split


def audit(mode):
    v,t=Split("val"),Split("test")
    pack=read(SENS[mode]/"prepare.json")
    bound=pack["cutoff"]
    cut=np.load(SENS[mode]/"stress.npy",mmap_mode="r")
    native=np.load(C/"val/f5r.npy",mmap_mode="r")
    qnative=np.load(C/"all5/val/f5q.npy",mmap_mode="r")
    assert tuple(read(C/"val/f5r_names.json"))==tuple(read(C/"all5/val/f5q_names.json"))==NAMES
    assert digest(cut)==pack["stress_sha"] and digest(native)==digest(qnative)==pack["regular_sha"]
    ts=np.concatenate([s.col("ts").astype(np.int64) for s in (v,t)])
    items=np.concatenate([s.col("c_item").astype(np.int64) for s in (v,t)])
    times=np.repeat(ts,np.r_[v.M,t.M]);raw=np.concatenate([s.col("c_f")[:,3:5] for s in (v,t)]).astype(np.float64)
    k=(items<<32)+times
    uniq,first,ct=np.unique(k,return_index=True,return_counts=True)
    n=len(cut);ts_r=times[:n];it=items[:n]
    current=np.searchsorted(uniq,k[:n]);start=np.searchsorted(uniq,it<<32)
    stop=np.searchsorted(uniq,(it<<32)+bound,side="right")
    assert np.array_equal(uniq[current],k[:n]) and bound>=ts[:v.n].max()
    later=stop-current-1;earlier=current-start
    np.testing.assert_array_equal(cut[:,10],later.astype(np.float16))
    np.testing.assert_array_equal(cut[:,11],earlier.astype(np.float16))
    has=later>0
    for j in (0,1,2,6,7,8,9,12,13,14,16):
        assert np.array_equal(has,np.isfinite(cut[:,j]))
    assert np.array_equal(later>1,np.isfinite(cut[:,17]))
    for j,dt in ((1,(uniq[current[has]+1]&0xffffffff)-ts_r[has]),(7,(uniq[stop[has]-1]&0xffffffff)-ts_r[has])):
        np.testing.assert_array_equal(cut[has,j],(dt/3600).astype(np.float32).astype(np.float16))
    for j in (3,4,5,11,15):
        np.testing.assert_array_equal(cut[:,j],native[:,j])
    ts_sorted=np.sort(ts)
    for j,window in enumerate((21600,86400,172800,1<<24),18):
        count=np.searchsorted(ts_sorted,np.minimum(ts[:v.n]+window,bound),"right")-np.searchsorted(ts_sorted,ts[:v.n],"right")
        np.testing.assert_array_equal(cut[:,j],np.repeat(count.astype(np.float16),v.M))
    assert np.isfinite(cut[:,21]).all() and raw[:,1].min()==0
    boundary=int(np.datetime64("2026-09-27T11:32:00","s").astype(np.int64))-10800
    subset=np.repeat((t.col("ts")<=boundary) if mode=="public" else (t.col("ts")>boundary),t.M)
    testing=np.load(C/"test/f5r.npy",mmap_mode="r")
    observed=int(np.isfinite(testing[subset,0]).sum())
    assert observed/subset.sum()==TARGET[mode]==pack["target"]
    sample=np.random.default_rng(44107).choice(np.flatnonzero(has),12000,replace=False)
    checked=0;ambiguous=0; maximum=np.zeros(22);unequal=np.zeros(22,np.int64)
    used=(0,1,2,6,7,8,9,10,12,13,14,16,17)
    for i in sample:
        a=current[i]+1;b=stop[i]
        if np.any(ct[a:b]>1):
            ambiguous+=1;continue
        val=raw[first[a:b]];f4,f5=raw[i]
        dn=val[0,1]-f5;dt=((uniq[a]&0xffffffff)-ts_r[i])/3600
        target=(dn,dt,dn/(f5+.02),val[-1,1]-f5,((uniq[b-1]&0xffffffff)-ts_r[i])/3600,
                val[:,1].max()-f5,val[:,1].min()-f5,b-a,np.sign(np.round(dn*1e5)),
                val[0,0]-f4,dn/max(dt,.05),float(f5<=1e-6 and val[0,1]>1e-6),
                val[1,1]-f5 if b-a>1 else np.nan)
        pred=np.asarray(target,np.float32).astype(np.float16).astype(float)
        actual=cut[i,list(used)].astype(float)
        assert np.array_equal(np.isfinite(pred),np.isfinite(actual))
        d=np.nan_to_num(np.abs(pred-actual))
        maximum[list(used)]=np.maximum(maximum[list(used)],d)
        unequal[list(used)]+=d!=0
        checked+=1
    assert checked>10500 and max(maximum)<.001
    OUT.mkdir(exist_ok=True)
    write(OUT/f"audit_{mode}.json",dict(names=NAMES,cutoff=bound,cutoff_msk=pack["cutoff_msk"],
          val_rows=n,val_have=int(has.sum()),achieved=float(has.mean()),target_rows=int(subset.sum()),
          target_have=observed,target=TARGET[mode],full_structural_rows=n,all_4_feed_counts_exact=True,
          has_next_second_past_times_last_times_exact=True,raw_numeric_unique_next_paths=checked,
          excluded_numeric_sample_duplicate_item_times=ambiguous,sample_nonidentical_by_col=dict(zip(NAMES,map(int,unequal))),
          sample_max_difference_by_col=dict(zip(NAMES,map(float,maximum))),native_sha=digest(native),
          censored_sha=digest(cut),source_archive="all published VAL/TEST feature measurements, before or at the one absolute cutoff; no targets"))
    print("AUDITED",mode,has.mean(),checked,maximum.max(),flush=True)
