"""One fixed 22 -> 24 Sep transfer of fresh VAL click residuals through continuous embeddings."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="3"
import numpy as np
from codex_modern_stack_v19b import ingredients
from codex_modern_stack_inputs import off,row_ids,digest
from codex_modern_stack_eval import archive
from codex_quick_rank_screen import paired_delta
from common import Split,ndcg_groups

W=Path("C:/Users/xkito/avito_work");OUT=W/"codex_recent_embedding_residual_v1"
CATEGORY=64;DIM=128;PENALTY=64.;SHARE=.5;CLIP=.5;SD_FLOOR=.5


def file_sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        while chunk:=f.read(8<<20):h.update(chunk)
    return h.hexdigest()


def write(p,data):
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2));os.replace(tmp,p)


def population(v):
    ts=v.col("ts").astype(np.int64);day=(ts+10800)//86400
    sep22=np.datetime64("2026-09-22","D").astype(np.int64)
    base=np.flatnonzero(day==sep22);raw_query=np.flatnonzero(day==sep22+2)
    clean=np.load(W/"x_fut_val.npy",mmap_mode="r")[v.c_off[raw_query],0]<=0
    eligible=raw_query[clean]
    u=v.col("user_id");common=np.intersect1d(u[base][u[base]>0],u[raw_query][u[raw_query]>0])
    src=base[~np.isin(u[base],common)];q=eligible[~np.isin(u[eligible],common)]
    assert len(base)==7542 and ts[src].max()<ts[q].min() and not np.intersect1d(u[src][u[src]>0],u[q]).size
    return src,q,dict(original_source=len(base),original_query=len(raw_query),query_clean=len(eligible),
                      overlap_known_users=len(common),source=len(src),query=len(q),source_rows=int(v.M[src].sum()),
                      query_rows=int(v.M[q].sum()),min_date_gap_hours=float(ts[q].min()-ts[src].max())/3600)


def source_scores(v):
    pred=np.zeros(v.c_off[-1],np.float64);info={}
    for tag in ("g2e","g2f"):
        parent=W/f"nn_{tag}_log.json";child=W/f"nn_s5_{tag}_log.json";file=W/f"nn_s5_{tag}L_val.npy"
        def read(p):return json.loads(p.read_text())
        a,b=read(child),read(parent)
        assert a["args"]["init"]==tag and a["args"]["feeds"]=="devs1" and a["args"]["caus"]==1
        assert b["args"]["feeds"]=="full" and not b["args"]["init"] and not b["args"]["caus"]
        assert all(not x["args"].get(k,0) for x in (a,b) for k in ("val_mix","distill"))
        assert a["final"]["step"]==11733 and b["final"]["step"]==136062
        p=np.load(file,mmap_mode="r")
        assert p.shape[0]==v.c_off[-1] and np.isfinite(p[:,0]).all()
        pred+=.5*p[:,0].astype(np.float64)
        info[tag]={t.name:file_sha(t) for t in (parent,child,file)}
    return pred,info


def unit(x):
    x=x.astype(np.float32)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)


def inputs(v,table,f):
    m=v.M[f].astype(np.int64);rows=row_ids(v.c_off[f],m);bounds=off(m)
    emb=v.col("c_emb")[rows];valid=emb>=0
    c=np.zeros((len(rows),DIM),np.float32);c[valid]=unit(table[emb[valid]])
    u=unit(v.col("user_emb")[f])
    cat=v.col("c_cat")[rows].astype(np.int64)
    assert cat.min()>=0 and cat.max()<CATEGORY
    x=np.zeros((len(rows),CATEGORY+2*DIM),np.float32)
    x[np.arange(len(rows)),cat]=1.
    x[:,CATEGORY:CATEGORY+DIM]=c
    x[:,CATEGORY+DIM:]=np.sqrt(DIM)*c*np.repeat(u,m,axis=0)
    present=np.any(c!=0,axis=1)
    return x,rows,m,bounds,present,np.any(u!=0,axis=1)


def moments(x,m,offsets,y,score):
    y=y.astype(np.float64)
    p=np.exp(score-np.repeat(np.maximum.reduceat(score,offsets[:-1]),m))
    p/=np.repeat(np.add.reduceat(p,offsets[:-1]),m)
    k=np.add.reduceat(y,offsets[:-1])
    assert np.all(k>=1) and np.isfinite(p).all()
    err=y/np.repeat(k,m)-p
    # Within-slate feature covariance is the Fisher matrix of the conditional softmax loss.
    expected=np.add.reduceat(x*p.astype(np.float32)[:,None],offsets[:-1],axis=0)
    centered=(x-np.repeat(expected,m,axis=0))*np.sqrt(p).astype(np.float32)[:,None]
    return (centered.T@centered).astype(np.float64),np.asarray(x.T@err.astype(np.float32),dtype=np.float64)


def checks():
    rng=np.random.default_rng(391);x=rng.normal(size=(7,8)).astype(np.float32)
    m=np.array([3,4]);o=off(m);score=rng.normal(size=7);y=np.array([1,1,0,0,1,0,0])
    h,g=moments(x,m,o,y,score)
    def gradient(beta):
        a=score+x@beta
        p=np.exp(a-np.repeat(np.maximum.reduceat(a,o[:-1]),m))
        p/=np.repeat(np.add.reduceat(p,o[:-1]),m)
        return x.T@(p-y/np.repeat(np.add.reduceat(y,o[:-1]),m))
    t=rng.normal(size=8);eps=1e-4
    np.testing.assert_allclose(-g,gradient(t*0),atol=5e-7)
    np.testing.assert_allclose(h@t,(gradient(eps*t)-gradient(-eps*t))/(2*eps),atol=2e-6)
    assert np.linalg.eigvalsh(h).min()>-1e-6


def fit_and_seal():
    checks();v=Split("val");src,q,counts=population(v)
    raw,meta=source_scores(v);table=v.emb()
    dimension=CATEGORY+2*DIM
    H=np.zeros((dimension,dimension));g=np.zeros(dimension)
    # A separate control uses the exact category submatrix and gradient of the same likelihood.
    train_targets=v.col("c_target");train_k=0
    for i in range(0,len(src),96):
        f=src[i:i+96];x,r,m,o,_,_=inputs(v,table,f)
        y=train_targets[r];train_k+=int(y.sum());hc,gc=moments(x,m,o,y,raw[r]);H+=hc;g+=gc
    bcat=np.linalg.solve(H[:CATEGORY,:CATEGORY]+np.eye(CATEGORY)*PENALTY,g[:CATEGORY])
    bfull=np.linalg.solve(H+np.eye(dimension)*PENALTY,g)
    score={k:[] for k in ("control","challenger")};crows=urows=0
    for i in range(0,len(q),96):
        f=q[i:i+96];x,r,m,o,seen,useq=inputs(v,table,f);crows+=int(seen.sum());urows+=int((m*useq).sum())
        base=raw[r];z=base-np.repeat(np.add.reduceat(base,o[:-1])/m,m)
        sd=np.sqrt(np.add.reduceat(z*z,o[:-1])/m).clip(SD_FLOOR)
        for name,d in (("control",x[:,:CATEGORY]@bcat),("challenger",x@bfull)):
            centered=d-np.repeat(np.add.reduceat(d,o[:-1])/m,m)
            score[name].append(SHARE*np.clip(centered/np.repeat(sd,m),-CLIP,CLIP))
    OUT.mkdir(exist_ok=True)
    qrows=row_ids(v.c_off[q],v.M[q]);anchor,_,_=ingredients(v,"L")
    packed=dict(q=q,anchor=anchor[qrows],**{k:np.concatenate(a) for k,a in score.items()})
    assert all(np.isfinite(a).all() for a in packed.values())
    np.savez_compressed(OUT/"sealed.npz",**packed)
    md=dict(protocol="fresh_22_to_24_listwise_ridge_v1",source_fit_model=meta,
            script=file_sha(__file__),sealed_sha=file_sha(OUT/"sealed.npz"),source_ids=digest(src),
            query_ids=digest(q),query_row_sha=digest(qrows),source_clicks=train_k,counts=counts,
            coefficients=dict(category_control_norm=float(np.linalg.norm(bcat)),full_category_norm=float(np.linalg.norm(bfull[:CATEGORY])),
                              item_norm=float(np.linalg.norm(bfull[CATEGORY:CATEGORY+DIM])),interaction_norm=float(np.linalg.norm(bfull[CATEGORY+DIM:]))),
            penalty=PENALTY,share=SHARE,clip=CLIP,sd_floor=SD_FLOOR,query_candidate_embedding_coverage=crows/len(qrows),
            query_user_embedding_row_coverage=urows/len(qrows),
            nonzero_adjustment={k:float(np.mean(np.abs(packed[k])>1e-12)) for k in score},
            bound=SHARE*CLIP,gate="Challenger minus exact ordinary v19b and challenger minus v19b + category control must both reach +.001 with positive user-clustered 95% lower bounds.")
    write(OUT/"manifest.json",md)
    print("Sealed all query adjustments before metric evaluation",md["counts"],flush=True)


def evaluate():
    v=Split("val");src,q,counts=population(v);md=json.loads((OUT/"manifest.json").read_text())
    assert md["script"]==file_sha(__file__) and md["sealed_sha"]==file_sha(OUT/"sealed.npz")
    assert md["source_ids"]==digest(src) and md["query_ids"]==digest(q)
    rawrows=row_ids(v.c_off[q],v.M[q]);qoff=off(v.M[q]);u=v.col("user_id")[q].astype(np.int64)
    keys=np.where(u>0,u,-1-v.col("feed_id")[q].astype(np.int64))
    with np.load(OUT/"sealed.npz") as a:
        assert np.array_equal(a["q"],q);anchor=a["anchor"]
        y=v.col("c_target")[rawrows]
        nd={k:ndcg_groups(y,p,qoff) for k,p in (("v19b",anchor),("category",anchor+a["control"]),("embedding",anchor+a["challenger"]))}
    with np.load(archive("codex_cohort_families_v1.npz")) as ref:
        assert np.array_equal(ref["val_feed_ids"],v.col("feed_id")) and np.array_equal(ref["val_offsets"],v.c_off)
        np.testing.assert_array_equal(nd["v19b"],ref["v19b_ndcg_L"][q])
    pairs={k:paired_delta(nd[a]-nd[b],keys) for k,a,b in (("embedding_minus_v19b","embedding","v19b"),
               ("embedding_minus_category","embedding","category"),("category_minus_v19b","category","v19b"))}
    good=all(pairs[k]["delta"]>=.001 and pairs[k]["ci95"][0]>0 for k in ("embedding_minus_v19b","embedding_minus_category"))
    result=dict(ndcg={k:float(a.mean()) for k,a in nd.items()},paired=pairs,passed=good,
                counts=counts,changed_ndcg_feeds=int((nd["embedding"]!=nd["v19b"]).sum()),
                source_labels="Sep22 official VAL only; both s5 parents and both causal stages trained on TRAIN. Legacy VAL-tuned stacks enter only the fixed incumbent used for evaluation.",
                limit="One pair of validation dates; user-disjoint rows do not resolve date drift. The repeated VAL development and subsequent label-free appearances in s5 sensor inputs limit transfer claims.",
                manifest_sha=file_sha(OUT/"manifest.json"))
    write(OUT/"result.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    start=perf_counter();fit_and_seal();evaluate();print("seconds",perf_counter()-start)
