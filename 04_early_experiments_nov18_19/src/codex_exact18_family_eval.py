"""Evaluate the predeclared v19b family expansion. No submission output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="2"
import numpy as np
from common import Split,ndcg_groups


def std(p,ds,feed):
    p=p.astype(np.float64)
    p-= (np.add.reduceat(p,ds.c_off[:-1])/ds.M)[feed]
    return p/(np.sqrt(np.add.reduceat(p*p,ds.c_off[:-1])/ds.M)[feed]+1e-9)


def blends(ds,reg,m,w):
    f=ds.feed_of_row();n=len(f)
    old=np.zeros(n);full=np.zeros(n)
    tags=m["old8"]+m["add"]
    for tag in tags:
        p=np.load(w/f"nn_{tag}{reg}_{ds.name}.npy",mmap_mode="r")
        z=std(p[:,0] if p.ndim==2 else p,ds,f)
        if tag in m["old8"]: old+=.075*z
        full+=(.6/len(tags))*z
    for tag,k in m["fixed_stack"].items():
        p=np.load(w/f"pred_{tag}_{ds.name}.npy",mmap_mode="r")
        z=std(p[:,0] if p.ndim==2 else p,ds,f)
        old+=k*z;full+=k*z
    old/=sum([.075]*len(m["old8"])+list(m["fixed_stack"].values()))
    full/=sum([.6/len(tags)]*len(tags)+list(m["fixed_stack"].values()))
    assert np.isfinite(old).all() and np.isfinite(full).all()
    return old,full


def paired(a,b,key):
    x=b-a;ids,group=np.unique(key,return_inverse=True);delta=x.mean()
    d=np.bincount(group,weights=x-delta);se=np.sqrt((d@d)*len(ids)/(len(ids)-1))/len(x)
    return {"feeds":len(x),"users":len(ids),"v19b":float(a.mean()),"exact18":float(b.mean()),
            "delta":float(delta),"se":float(se),"ci95_user":[float(delta-1.96*se),float(delta+1.96*se)]}


def rankdiff(a,b,s,groups):
    stats=np.zeros((s.n,5))
    for i,(lo,hi) in enumerate(zip(s.c_off[:-1],s.c_off[1:])):
        ia=np.argsort(-a[lo:hi],kind="stable");ib=np.argsort(-b[lo:hi],kind="stable")
        inv=np.empty(len(ia),int);inv[ib]=np.arange(len(ia))
        dx=np.abs(inv[ia]-np.arange(len(ia)))
        stats[i,0]=ia[0]!=ib[0];stats[i,1]=np.mean(dx)
        stats[i,2]=np.mean(dx>0)
        for c,k in ((3,5),(4,10)):
            kk=min(k,len(dx));stats[i,c]=np.sum(inv[ia[:kk]]<kk)/kk
    return {k:{"feeds":int(q.sum()),**dict(zip(("top1_changed","mean_abs_rank_change",
              "fraction_positions_changed","top5_overlap","top10_overlap"),stats[q].mean(0).tolist()))}
            for k,q in groups.items()}


def original_post(raw,ds,w):
    names=json.loads((w/"x_fut_names.json").read_text())
    ar=np.load(w/f"x_fut_{ds.name}.npy",mmap_mode="r")
    view=ar[:,[names.index("fut_h"+str(i)) for i in range(7)]].sum(1)
    up=view>0;dn=(ar[:,names.index("fut_cand")]>0)&~up
    f=ds.feed_of_row();hi=np.maximum.reduceat(raw,ds.c_off[:-1]);lo=np.minimum.reduceat(raw,ds.c_off[:-1])
    span=hi-lo+1e-6;p=raw.copy()
    p[up]=hi[f[up]]+span[f[up]]*(1+np.minimum(view[up],50)/50)
    p[dn]=lo[f[dn]]-span[f[dn]]
    return (p.astype(np.float32)+np.random.default_rng(0).random(len(p))*1e-5).astype(np.float32)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work",type=Path,default=Path("C:/Users/xkito/avito_work"))
    ap.add_argument("--manifest",type=Path,default=Path("server/codex_public_exact18_manifest.json"))
    ap.add_argument("--out",type=Path,default=Path("C:/Users/xkito/avito_work/codex_public_exact18_eval.json"))
    args=ap.parse_args();w=args.work;m=json.loads(args.manifest.read_text())
    assert len(m["old8"])==8 and len(m["add"])==10 and len(set(m["old8"]+m["add"]))==18
    assert m["weight_neural"]==.6 and m["fixed_stack"]=={"sbl6":.2,"rjl4":.2}
    ds=Split("val");label=ds.col("c_target")
    clean=np.load(w/"x_fut_val.npy",mmap_mode="r")[ds.c_off[:-1],0]<=0
    key=ds.col("user_id").astype(np.int64);key=np.where(key>0,key,-1-ds.col("feed_id").astype(np.int64))
    date=(ds.col("ts").astype(np.int64)+10800)//86400
    out={"manifest":m,"manifest_sha256":hashlib.sha256(args.manifest.read_bytes()).hexdigest(),"val":{}}
    for name,reg,want in (("ordinary","L",.4004169172),("gap_mixed","G",.4005376364)):
        old,full=blends(ds,reg,m,w)
        a,b=[ndcg_groups(label,p,ds.c_off) for p in (old,full)]
        assert abs(a[clean].mean()-want)<1e-8
        subsets={"clean":clean,"all":np.ones(ds.n,bool),"early_clean":clean&(date==date.min()),
                 "late_clean":clean&(date==date.min()+2)}
        out["val"][name]={k:paired(a[q],b[q],key[q]) for k,q in subsets.items()}
        print(name,out["val"][name]["clean"],flush=True)
    te=Split("test");old,full=blends(te,"L",m,w)
    order=np.argsort(te.col("ts"),kind="stable")
    early=np.zeros(te.n,bool);early[order[:int(np.floor(te.n*.3))]]=True
    groups={"all":np.ones(te.n,bool),"first_30pct_by_time":early,"remaining_by_time":~early}
    out["test"]={"scope":"Rank disagreement only. The chronologically first 30% is a date diagnostic.",
                 "raw":rankdiff(old,full,te,groups),
                 "existing_common_postprocess":rankdiff(original_post(old,te,w),original_post(full,te,w),te,groups)}
    args.out.write_text(json.dumps(out,indent=2))
    print("test",out["test"]["raw"]["all"],flush=True)


if __name__=="__main__":main()
