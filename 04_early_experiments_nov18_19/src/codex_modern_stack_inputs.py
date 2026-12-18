"""Compact random-S1 inference for two full-coverage J2s and matched level-two input construction."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from common import Split

W = Path("C:/Users/xkito/avito_work")
C = Path("E:/avito/cache_causal")
PACK = W/"codex_modern_stack_v1"
TAGS = {"modern":("cx_j2full21","cx_j2full22"),"legacy":("k2e","k2f")}
BLOCKS = ("uk_c","oc_c","fs_c","tm_c","f5q")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def off(m):
    return np.r_[0,np.cumsum(m,dtype=np.int64)]


def forward_mask(s):
    # Two substantial validation dates; the calendar tail has just two post-midnight feeds.
    day=(s.col("ts").astype(np.int64)+10800)//86400
    dates,n=np.unique(day,return_counts=True)
    boundary=dates[n>=1000][-1]
    return day>=boundary


def row_ids(starts, m):
    return np.repeat(starts-off(m)[:-1],m)+np.arange(np.sum(m,dtype=np.int64))


def source():
    s=Split("train"); held=np.load(W/"train_s1_feeds.npy")
    assert np.all(np.diff(held)>0)
    selected=np.flatnonzero(np.load(W/"train_rand_feeds.npy",mmap_mode="r")[held])
    q=held[selected]; lengths=s.M[q]
    assert len(q)==29948 and lengths.sum(dtype=np.int64)==3019868
    return s,q,row_ids(s.c_off[q],lengths),row_ids(off(s.M[held])[selected],lengths)


def plan():
    from nn3_data import select_feeds
    s,q,rows,local=source()
    assert np.intersect1d(select_feeds("full"),q).size==0 and np.intersect1d(select_feeds("dev"),q).size==0
    day=(s.col("ts").astype(np.int64)+10800)//86400
    dr=C/"all5"/"train_lag5"
    mask=np.load(dr/"uk_c_feeds.npy"); assert mask[q].all()
    rcount=int(s.M[mask].sum(dtype=np.int64))
    for b in BLOCKS:
        assert np.array_equal(np.load(dr/f"{b}_feeds.npy"),mask),b
        assert np.load(dr/f"{b}.npy",mmap_mode="r").shape[0]==rcount,b
    info=dict(feeds=len(q),rows=len(rows),early_first_five=int(((day[q]-day.min())<5).sum()),
              all5_covered=int(mask[q].sum()),all5_rows=rcount,feed_sha=digest(q),
              global_row_sha=digest(rows),s1_row_sha=digest(local),feed_id_sha=digest(s.col("feed_id")[q]),
              item_id_sha=digest(s.col("c_item")[rows]),conditions={})
    for family,tags in TAGS.items():
        for tag in tags:
            log=json.loads((W/f"nn_{tag}_log.json").read_text()); cfg=log["args"]
            assert not cfg.get("val_mix") and cfg["feeds"]==("full" if family=="modern" else "dev")
            if family=="modern":
                assert not cfg["init"] and log["final"]["step"]==90708
            else:
                parent=json.loads((W/f"nn_{cfg['init']}_log.json").read_text())["args"]
                assert parent["feeds"]=="full" and not parent["init"] and not parent.get("val_mix")
            info["conditions"][tag]=dict(seed=cfg["seed"],feeds=cfg["feeds"],init=cfg["init"],step=log["final"]["step"])
    PACK.mkdir(parents=True,exist_ok=True)
    (PACK/"plan.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info),flush=True)


def used(s,q):
    ids=[]
    for i in range(0,len(q),1024):
        f=q[i:i+1024]
        ids.append(np.unique(s.col("c_emb")[row_ids(s.c_off[f],s.M[f])]))
        ids.append(np.unique(s.col("h_emb")[row_ids(s.h_off[f],np.minimum(s.H[f],256))]))
    ids=np.unique(np.concatenate(ids))
    return ids[ids>=0].astype(np.int64)


def extract():
    os.environ.update(AVITO_CAUS=str(C/"all5").replace("\\","/"),CAUS_EXTRA="f5q",AVITO_LAG="5",AVITO_TEACHER="",AVITO_NP_BATCH="1")
    import torch
    from nn3_data import Feeds,Table
    from nn3_train import predict
    from codex_embedding_repair import load_model
    info=json.loads((PACK/"plan.json").read_text())
    s,q,rows,local=source()
    assert digest(rows)==info["global_row_sha"] and digest(local)==info["s1_row_sha"] and digest(q)==info["feed_sha"]
    held=np.load(W/"train_s1_feeds.npy")
    reader=None; table=None
    for tag in TAGS["modern"]:
        final=PACK/f"{tag}_s1.npy"; meta=PACK/f"{tag}_s1.json"
        if final.exists() and meta.exists():
            p=np.load(final,mmap_mode="r"); md=json.loads(meta.read_text())
            assert md["global_row_sha"]==info["global_row_sha"] and md["score_sha"]==digest(p) and p.shape==(len(rows),3)
            continue
        all_file=W/f"nn_{tag}_trs1_last.npy"
        if all_file.exists():
            raw=np.load(all_file,mmap_mode="r")
            assert raw.shape==(int(s.M[held].sum(dtype=np.int64)),3)
            p=np.asarray(raw[local],dtype=np.float32); method="existing S1 output"
        else:
            if reader is None:
                reader=Feeds("train",256,caus=1).open()
                # Ordinary inference uses rf=1 on this selected subset. Remove supervision before batching.
                reader.c["tgt"]=None; reader.c["pos"]=None
                assert reader.ca_ok[q].all() and reader.c["rf"][q].all()
                table=Table("train",used=used(s,q))
            model,cfg=load_model(tag,W,"cuda")
            assert cfg["tag"]==tag and cfg["feeds"]=="full" and cfg["hist_max"]==256 and not cfg["init"]
            p=predict(model,reader,table,q,cells=14000,aux=True,workers=0); method="selected S1 inference"
            del model; torch.cuda.empty_cache()
        assert p.shape==(len(rows),3) and p.dtype==np.float32 and np.isfinite(p).all()
        tmp=PACK/f"{tag}.tmp.npy"; np.save(tmp,p); os.replace(tmp,final)
        md=dict(tag=tag,global_row_sha=info["global_row_sha"],score_sha=digest(p),source=method)
        meta.write_text(json.dumps(md)); print(md,flush=True)


def logits(tag, split, version, src_local, q, size):
    if split=="trs1" and tag in TAGS["modern"]:
        p=np.load(PACK/f"{tag}_s1.npy",mmap_mode="r")
        s,selected,_,_=source()
        if not np.array_equal(q,selected):
            index=np.searchsorted(selected,q)
            assert np.array_equal(selected[index],q)
            p=p[row_ids(off(s.M[selected])[index],s.M[q])]
    elif split=="trs1":
        p=np.load(W/f"nn_{tag}_trs1_last.npy",mmap_mode="r")[src_local]
    else:
        p=np.load(W/f"nn_{tag}{version}_{split}.npy",mmap_mode="r")
    assert p.shape==(size,3) and np.isfinite(p).all(),(tag,split,version,p.shape)
    return p


def features(split, family, version="L", sample=None, targets=True):
    """Exact two-tag specialization of codex_joint_features.assemble (f5r, fin=1, no position)."""
    from fk_feats import _infeed
    if split=="trs1":
        s,q,rows,local=source()
        if sample is not None:
            i=np.asarray(sample); hold=np.load(W/"train_s1_feeds.npy"); q=q[i]
            rows=row_ids(s.c_off[q],s.M[q]); local=row_ids(off(s.M[hold])[np.searchsorted(hold,q)],s.M[q])
    else:
        s=Split(split); q=np.arange(s.n); rows=local=slice(None)
    m=s.M[q].astype(np.int64); bounds=off(m); n=int(bounds[-1]); fr=np.repeat(np.arange(len(q)),m)
    raw=np.asarray(s.col("c_f")[rows]); cols=[(f"f{k+1}",raw[:,k]) for k in range(5)]
    cols.extend([("cat",s.col("c_cat")[rows]),("hour",np.repeat(((s.col("ts")[q].astype(np.int64)+10800)//3600)%24,m))])
    means=[]; lp=np.zeros(n)
    for idx,tag in enumerate(TAGS[family]):
        p=logits(tag,split,version,local,q,n); name=f"nn_s{idx}"
        for k in range(3):
            cols.append((f"{name}_{k}",p[:,k]))
            if k<2:
                z,r,_=_infeed(p[:,k],bounds,m); cols.extend([(f"{name}_{k}_z",z),(f"{name}_{k}_rk",r)])
                if k==0: means.append(z)
        z=p[:,0].astype(np.float64); mx=np.maximum.reduceat(z,bounds[:-1])[fr]
        lp=lp+z-(np.log(np.add.reduceat(np.exp(z-mx),bounds[:-1]))[fr]+mx)
    lp/=len(TAGS[family]);cols.append(("nn_mean_z",np.mean(means,axis=0)))
    def group(name,col):
        z,r,mu=_infeed(col,bounds,m); cols.extend([(name+"_z",z),(name+"_rk",r),(name+"_fm",mu)])
    for k in range(5): group(f"f{k+1}",raw[:,k])
    path={"trs1":W/"x_f5r_trs1.npy","val":C/"val"/"f5r.npy","test":W/"x_f5r_test.npy"}[split]
    sensors=np.asarray(np.load(path,mmap_mode="r")[local],dtype=np.float32)
    for k,name in enumerate(json.loads((W/"x_f5r_names.json").read_text())):
        cols.append((name,sensors[:,k]))
        if name in ("f5n_d","f5p_d"):group(name,sensors[:,k])
    X=np.empty((n,len(cols)),np.float32)
    for k,(_,v) in enumerate(cols): X[:,k]=v
    X[~np.isfinite(X)]=np.nan
    y=s.col("c_target")[rows].astype(np.float32) if targets and split!="test" else None
    return X,y,fr,[name for name,_ in cols],s,lp,q


def check():
    from types import SimpleNamespace
    import codex_joint_features as legacy
    legacy.tags=list(TAGS["legacy"]);legacy.blocks=[]; legacy.keep={}
    legacy.a=SimpleNamespace(domain="normal",f5=1,f5b="f5r",fin=1,agree=0,xb="",pos=0,base=",".join(legacy.tags))
    i=np.unique(np.linspace(0,29947,53,dtype=int))
    X,y,g,names,s,lp,q=features("trs1","legacy",sample=i)
    a,b,c,nm,_,z=legacy.assemble("trs1",q)
    renamed=[v.replace("nn_k2e_","nn_s0_").replace("nn_k2f_","nn_s1_") for v in nm]
    assert renamed==names and np.array_equal(X,a,equal_nan=True) and np.array_equal(y,b) and np.array_equal(g,c)
    np.testing.assert_allclose(lp,z,atol=1e-12,rtol=0)
    print("legacy assembly identical",X.shape,"including calibrated log-softmax input",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("plan","extract","check"));a=p.parse_args()
    {"plan":plan,"extract":extract,"check":check}[a.action]()
