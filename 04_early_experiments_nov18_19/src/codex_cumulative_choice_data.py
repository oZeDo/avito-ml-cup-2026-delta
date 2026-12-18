"""Build matched, dated panels for a recurrent choice model using frozen external ranking offsets."""
import argparse
import json
from pathlib import Path

import numpy as np
from common import Split
from codex_stage35_feed_gate import z
from codex_modern_stack_inputs import off,row_ids,digest


W=Path("C:/Users/xkito/avito_work")
OUT=W/"codex_cumulative_choice_v1"


def base(panel):
    if panel=="official":
        import codex_branch_candidate as bc
        s=Split("val")
        f=np.arange(s.n)
        baseline=bc.files.original("v19b",s)+bc.corrections(s,"ordinary")[:,0]
        return s,f,baseline
    s=Split("train")
    if panel=="friday":
        import codex_cut15_branch_program as bc
        _,f,m,o,rr,_=bc.cohort("fri")
        a=np.load(bc.ref.STRONG/"fri_sparse_score.npy").astype("f8")
        for tag in bc.ref.TAGS:
            score=bc.load("fri",tag,0).astype("f8")
            old=bc.archived(rr,tag)
            a+=.4*(z(old+(score[:,1]-score[:,0]),o,m)[0]-z(old,o,m)[0])
        return s,f,a
    src=W/"codex_full_cut13_rf_bank_v1"/"fit"
    f=np.load(src/"feeds.npy")
    scores=np.load(src/"scores.npy",mmap_mode="r")
    assert digest(scores)==json.loads((src/"sealed.json").read_text())["score_sha"]
    m=s.M[f]
    o=off(m)
    v=Split("val")
    u=s.col("user_id")[f]
    vu=v.col("user_id")
    friday=np.load(W/"codex_dense_f5_teacher_v1"/"fri_feeds.npy")
    exclude=np.unique(np.r_[vu[vu>0],s.col("user_id")[friday][s.col("user_id")[friday]>0]])
    keep=~np.isin(u,exclude)
    a=.5*(z(scores[:,0],o,m)[0]+z(scores[:,1],o,m)[0])
    return s,f[keep],a[np.repeat(keep,m)]


def prepare(panel):
    OUT.mkdir(exist_ok=True)
    s,f,a=base(panel)
    m=s.M[f]
    o=off(m)
    r=row_ids(s.c_off[f],m)
    owner=np.repeat(np.arange(len(f)),m)
    emb=s.emb()
    ev=s.col("c_emb");uv=s.col("user_emb")[f].astype("f4")
    uv/=np.maximum(np.linalg.norm(uv,axis=1,keepdims=True),1.e-8)
    projection=np.linalg.qr(np.random.default_rng(32219).normal(size=(128,16)))[0].astype("f4")
    a_std=z(a,o,m)[0].astype("f4")
    x=np.empty((len(r),25),dtype="f2")
    for start in range(0,len(r),65536):
        sl=slice(start,start+65536)
        idx=ev[r[sl]]
        v=emb[np.maximum(idx,0)].astype("f4")
        v*=np.sqrt(128.)/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-8)
        v[idx<0]=0
        x[sl,:16]=v@projection
        x[sl,16]=np.einsum("ij,ij->i",v,uv[owner[sl]])
        x[sl,17:22]=s.col("c_f")[r[sl]]
        x[sl,22]=a_std[sl]
        x[sl,23]=np.log1p(m[owner[sl]])/5
        x[sl,24]=np.log1p(s.H[f][owner[sl]])/5
    assert np.isfinite(x).all() and np.isfinite(a).all()
    # Only the training pack includes true positions. Held outcomes are separate, read by the evaluator.
    pack=dict(x=x,cat=s.col("c_cat")[r],anchor=a,feeds=f,offsets=o,
              user=s.col("user_id")[f],item=s.col("c_item")[r],feed_id=s.col("feed_id")[f])
    if panel=="train":
        pack.update(y=s.col("c_target")[r],pos=s.col("c_pos")[r])
    np.savez(OUT/(panel+".npz"),**pack)
    print(panel,len(f),len(r),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=("train","friday","official"))
    prepare(p.parse_args().panel)
