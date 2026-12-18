"""Joint two-seed Thursday calibration of two frozen raw-input ablations."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="2"
import numpy as np
from numba import njit
from scipy.optimize import minimize
from common import Split,ndcg_groups
import codex_stage35_feed_gate as src
from codex_quick_rank_screen import paired_delta

OUT=src.W/"codex_cut13_raw_ablations_v1"
REFERENCE=("codex_week13_early_stage_v1","codex_week13_early_seed22_v1")
COLUMNS=["native","no_raw_history","no_raw_user"]
FLOOR=.10
L2=.01


def z(s,off):
    return src.z(s,off,np.diff(off))[0]


def inputs(native,pred,off):
    m=np.diff(off)
    f,_=src.z(native,off,m)
    # Derive both contrasts from the replayed forward pass, which shared the same
    # batching and precision in each variant. The old native file remains the anchor.
    _,rs=src.z(pred[:,0],off,m)
    dif=pred[:,0,None].astype(np.float64)-pred[:,1:].astype(np.float64)
    mean=np.add.reduceat(dif,off[:-1],axis=0)/m[:,None]
    dif-=np.repeat(mean,m,axis=0)
    dif/=np.repeat(np.maximum(rs,FLOOR),m)[:,None]
    return f,np.clip(dif,-2.,2.)


def combine(f,x,b,off):
    if np.all(b==0):
        return f,f.mean(1)
    members=np.column_stack([z(f[:,s]+x[:,s,:]@b,off) for s in range(2)])
    return members,members.mean(1)


@njit
def list_ce(f,x,off,y,coefficients,weights):
    # Derivative includes restandardizing each adjusted seed before taking its mean.
    n=off.size-1
    width=int(np.max(np.diff(off)))
    v=np.zeros((2,width),np.float64)
    derivatives=np.zeros((2,width,2),np.float64)
    merge=np.zeros(width,np.float64)
    loss=0.
    grad=np.zeros(2,np.float64)
    for i in range(n):
        lo,hi=off[i],off[i+1]
        length=hi-lo
        for seed in range(2):
            avg=0.;dx0=0.;dx1=0.
            for j in range(length):
                k=lo+j
                a=f[k,seed]+coefficients[0]*x[k,seed,0]+coefficients[1]*x[k,seed,1]
                v[seed,j]=a
                avg+=a;dx0+=x[k,seed,0];dx1+=x[k,seed,1]
            avg/=length;dx0/=length;dx1/=length
            var=0.
            for j in range(length):
                v[seed,j]-=avg;var+=v[seed,j]**2
            sd=np.sqrt(var/length);scale=max(sd,1e-8)
            a0=0.;a1=0.
            for j in range(length):
                v[seed,j]/=scale
                a0+=v[seed,j]*x[lo+j,seed,0];a1+=v[seed,j]*x[lo+j,seed,1]
            a0=a0/length if sd>1e-8 else 0.
            a1=a1/length if sd>1e-8 else 0.
            for j in range(length):
                derivatives[seed,j,0]=(x[lo+j,seed,0]-dx0-v[seed,j]*a0)/scale
                derivatives[seed,j,1]=(x[lo+j,seed,1]-dx1-v[seed,j]*a1)/scale
        mx=-1e300;positives=0.;positive_sum=0.
        for j in range(length):
            merge[j]=.5*(v[0,j]+v[1,j]);mx=max(mx,merge[j])
            positives+=y[lo+j];positive_sum+=y[lo+j]*merge[j]
        denom=0.
        for j in range(length):
            merge[j]=np.exp(merge[j]-mx);denom+=merge[j]
        loss+=weights[i]*(mx+np.log(denom)-positive_sum/positives)
        for j in range(length):
            diff=weights[i]*(merge[j]/denom-y[lo+j]/positives)
            for k in range(2):
                grad[k]+=.5*diff*(derivatives[0,j,k]+derivatives[1,j,k])
    return loss+.5*L2*np.dot(coefficients,coefficients),grad+L2*coefficients


def fit(d,y):
    f,x,off=d
    k=np.add.reduceat(y,off[:-1]).astype(np.int64)
    assert np.all((k>0)&(k<=np.diff(off)))
    idcg=np.r_[0.,np.cumsum(1./np.log2(np.arange(k.max())+2))]
    weights=k/idcg[k];weights/=weights.sum()
    def fun(b):
        return list_ce(f,x,off,y,b,weights)
    opt=minimize(fun,np.zeros(2),jac=True,bounds=[(-.5,.5)]*2,method="L-BFGS-B",
                 options={"maxiter":50,"ftol":1e-12,"gtol":1e-8})
    assert opt.success and np.all(np.abs(opt.x)<=.5),opt.message
    return opt.x,dict(iterations=int(opt.nit),native_loss=fun(np.zeros(2))[0],
                      fitted_loss=float(opt.fun),gradient=opt.jac.tolist())


def parity(ref,replay,off):
    d=replay.astype(np.float64)-ref
    e=bool(np.array_equal(replay,ref))
    # An original row attaining the highest native score also attains the highest replay score.
    top_orig=np.repeat(np.maximum.reduceat(ref,off[:-1]),np.diff(off))
    top_new=np.repeat(np.maximum.reduceat(replay,off[:-1]),np.diff(off))
    agree=float(np.mean(np.logical_or.reduceat((ref==top_orig)&(replay==top_new),off[:-1])))
    report=dict(exact=e,equal_fraction=float(np.mean(d==0)),rmse=float(np.sqrt(np.mean(d*d))),
                max_abs=float(np.max(np.abs(d))),pearson=1. if e else float(np.corrcoef(replay,ref)[0,1]),
                top1_with_ties=agree)
    assert report["pearson"]>=.999999 and report["equal_fraction"]>=.999
    assert report["rmse"]<=.002 and report["max_abs"]<=.125 and agree>=.9999,report
    return report


def read_arrays(s,q,off):
    anchors=[];masked=[];proof={}
    row,_=src.rows(s.c_off[q],s.M[q])
    row_hash=src.digest(row)
    item_hash=src.digest(s.col("c_item")[row])
    ce,w,known=src.load(q)
    for j,folder in enumerate(REFERENCE):
        seed=21+j
        dest=OUT/("seed"+str(seed))
        md=src.read(dest/"sealed.json")
        refdir=src.W/folder
        old=src.read(refdir/"staged_pred.json")
        done=src.read(refdir/"staged_done.json")
        assert md["seed"]==seed and md["tag"]==f"cx_week13_stage35k{seed}" and md["columns"]==COLUMNS
        assert md["query_sha"]==src.QUERY==src.digest(q) and md["checkpoint_sha"]==old["checkpoint_sha"]==done["checkpoint_sha"]
        assert np.array_equal(q,np.load(dest/"feeds.npy")) and np.array_equal(off,np.load(dest/"offsets.npy"))
        assert md["offsets_sha"]==src.digest(off) and md["item_sha"]==item_hash and md["row_sha"]==row_hash
        ref=np.load(refdir/"staged_scores.npy",mmap_mode="r")
        p=np.load(dest/"scores.npy",mmap_mode="r")
        assert p.dtype==ref.dtype==np.float32 and p.shape==(off[-1],3) and ref.shape==(off[-1],)
        assert np.isfinite(p).all() and np.isfinite(ref).all()
        assert old["score_sha"]==md["reference_sha"]==src.digest(ref)
        assert md["native_sha"]==src.digest(p[:,0]) and md["score_sha"]==src.digest(p)
        assert np.array_equal(q,np.load(refdir/"staged_ids.npy")) and old["query_sha"]==src.QUERY
        if seed==21:assert np.array_equal(ref,known)
        check=parity(ref,p[:,0],off)
        assert isinstance(md["parity"],dict) and check["exact"]==bool(md["parity"]["exact"])
        proof[str(seed)]=dict(seed=seed,checkpoint_sha=md["checkpoint_sha"],reference_sha=md["reference_sha"],
                              score_sha=md["score_sha"],array_parity=check,scorer_parity=md["parity"])
        anchors.append(ref);masked.append(p)
    return (ce,w),anchors,masked,proof


def subset(s,q,ix,anchors,pred,ce_w,packed):
    fids=q[ix]
    rr,off=src.rows(packed[ix],s.M[fids])
    values=[inputs(a[rr],p[rr],off) for a,p in zip(anchors,pred)]
    f=np.column_stack([v[0] for v in values])
    x=np.stack([v[1] for v in values],axis=1)
    strong=(z(ce_w[0][rr],off)+z(ce_w[1][rr],off))*.5
    rows,_=src.rows(s.c_off[fids],s.M[fids])
    return (f,x,off),strong,rows


def metric(d,strong,y,beta,users,s1):
    f,x,off=d
    members,cal=combine(f,x,beta,off)
    # f is the standardized exact old file. combine preserves it bitwise at beta=0.
    orig=f.mean(axis=1)
    vals=dict(seed21_native=f[:,0],seed22_native=f[:,1],seed21_adjusted=members[:,0],seed22_adjusted=members[:,1],
              direct_native=orig,direct_adjusted=cal,strong=strong,
              native20=.8*strong+.2*orig,adjusted20=.8*strong+.2*cal)
    nd={key:ndcg_groups(y,score,off) for key,score in vals.items()}
    pairs=dict(direct=("direct_adjusted","direct_native"),paired20=("adjusted20","native20"),
               seed21=("seed21_adjusted","seed21_native"),seed22=("seed22_adjusted","seed22_native"),
               native20_vs_strong=("native20","strong"),adjusted20_vs_strong=("adjusted20","strong"))
    out={}
    for k,mask in (("rf",np.ones(len(users),bool)),("s1",s1)):
        out[k]=dict(n=int(mask.sum()),mean_ndcg={name:float(v[mask].mean()) for name,v in nd.items()},
                    paired={name:paired_delta((nd[a]-nd[b])[mask],users[mask]) for name,(a,b) in pairs.items()})
    return out


def decide(measure):
    fri=measure("fri")
    r=fri["rf"]["paired"]
    passed=r["direct"]["delta"]>=.001 and r["direct"]["ci95"][0]>0 and r["paired20"]["ci95"][0]>0 and all(r[k]["delta"]>0 for k in ("seed21","seed22"))
    if not passed:return dict(decision="stop_after_friday",friday=fri,saturday={"status":"labels unopened"})
    sat=measure("sat")
    replicated=all(sat["rf"]["paired"][k]["delta"]>0 for k in ("direct","paired20","seed21","seed22"))
    return dict(decision="replicated_on_saturday" if replicated else "not_replicated_on_saturday",friday=fri,saturday=sat)


def run():
    s=Split("train");q,users,(thu,fri,sat)=src.cohorts(s)
    fri=fri[~np.isin(users[fri],users[sat])]
    assert [len(i) for i in (thu,fri,sat)]==[26490,25589,23723]
    assert all(np.intersect1d(users[a],users[b]).size==0 for a,b in ((thu,fri),(thu,sat),(fri,sat)))
    packed=np.r_[0,np.cumsum(s.M[q],dtype=np.int64)]
    anchor,ref,pred,proof=read_arrays(s,q,packed)
    s1=np.zeros(s.n,bool);s1[np.load(src.W/"train_s1_feeds.npy")]=True
    get=lambda ix:subset(s,q,ix,ref,pred,anchor,packed)
    d,_,rows=get(thu);beta,optimizer=fit(d,s.col("c_target")[rows]);del d,rows
    def measure(name):
        ix=fri if name=="fri" else sat
        data,strong,rr=get(ix)
        return metric(data,strong,s.col("c_target")[rr],beta,users[ix],s1[q[ix]])
    result=decide(measure)
    result.update(coefficients=dict(zip(("raw_history","raw_user"),beta.tolist())),optimizer=optimizer,
        query_sha=src.QUERY,scorers=proof,anchor_sha=list(src.BASE),
        cohorts={k:dict(feeds=len(ix),s1=int(s1[q[ix]].sum()),sha=src.digest(q[ix])) for k,ix in (("thu",thu),("fri",fri),("sat",sat))},
        objective="Thursday; full-list K/IDCG-weighted CE on mean of two restandardized corrected seed scores; L2=.01; bounds [-.5,.5] per shared coefficient.",
        formula="For each replay seed, center native-minus-ablated scores by feed, divide by max(native SD,.10), then clip to +/-2. Add their linear combination to old native feed-z, renormalize each adjusted seed, average the two. Fixed20 replaces just .10 per seed, alongside .40+.40 of the two cut15 references.",
        limitations="Only direct raw history/U inputs are masked. Published candidate and causal inputs can encode personalization. User-cluster uncertainty conditions on this calendar and these seeds.",
        script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=OUT/"calibration.json"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2),encoding="utf-8");os.replace(tmp,path)
    print(json.dumps({"decision":result["decision"],"weights":result["coefficients"],"friday":result["friday"]},indent=2))


def proof():
    rng=np.random.default_rng(342);m=np.array([1,5,7,9,4]);off=np.r_[0,m.cumsum()]
    scores=rng.normal(size=(off[-1],2,3))
    for i in range(2):scores[:,i,1:]+=.4*scores[:,i,:1]
    def construct(raw):
        uv=[inputs(raw[:,i,0],raw[:,i,:],off) for i in range(2)]
        return np.column_stack([a for a,_ in uv]),np.stack([b for _,b in uv],axis=1)
    f,x=construct(scores)
    assert np.max(abs(x))<=2 and np.all(x[0]==0)
    fp=np.concatenate([rng.permutation(np.arange(a,b)) for a,b in zip(off[:-1],off[1:])])
    a,b=construct(scores[fp]+np.repeat(rng.normal(size=(len(m),2,1)),m,axis=0))
    np.testing.assert_allclose(a,f[fp],atol=1e-13);np.testing.assert_allclose(b,x[fp],atol=1e-13)
    _,zero=combine(f,x,np.zeros(2),off)
    np.testing.assert_array_equal(zero,f.mean(1))
    y=np.zeros(off[-1],np.int8);y[off[:-1]]=1;y[[3,5]]=1
    w=np.ones(len(m))/len(m);p=np.array([-.15,.32])
    v,g=list_ce(f,x,off,y,p,w)
    calc=lambda b:list_ce(f,x,off,y,b,w)[0]
    eps=1e-5
    grad=np.array([(calc(p+e*eps)-calc(p-e*eps))/(2*eps) for e in np.eye(2)])
    np.testing.assert_allclose(g,grad,atol=1e-8)
    _,zd=combine(f,x,p,off)
    truth=np.mean([np.logaddexp.reduce(zd[a:b])-zd[a:b][y[a:b]>0].mean() for a,b in zip(off[:-1],off[1:])])
    np.testing.assert_allclose(v,truth+.5*L2*(p@p),atol=1e-12)
    for effect,expected in ((.0009,["fri"]),(.0011,["fri","sat"])):
        seen=[]
        def measure(k):
            seen.append(k);good=dict(delta=effect,ci95=[.0001,.0015])
            return {"rf":{"paired":{key:good for key in ("direct","paired20","seed21","seed22")}}}
        decide(measure);assert seen==expected
    _,u,(t,f,s)=src.cohorts(Split("train"));f=f[~np.isin(u[f],u[s])]
    assert [len(x) for x in (t,f,s)]==[26490,25589,23723]
    print("PASS shared gradient vs finite differences, independent numpy objective, feed permutation/translation, singleton, beta-zero reference, gate, real user-disjoint cohort sizes")


if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("--test",action="store_true")
    proof() if arg.parse_args().test else run()
