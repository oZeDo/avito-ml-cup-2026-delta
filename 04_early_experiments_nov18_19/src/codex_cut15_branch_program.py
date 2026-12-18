"""Fit five physical residual branch multipliers on Sep17, realize the joint edit on Sep18."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="3"

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import codex_prefix_preference as ref
import numpy as np
import torch
from scipy.optimize import minimize

OUT = ref.pre.W/"codex_cut15_branch_program_v1"
BRANCHES=("raw_history","learned_history","causal","candidate_self","history_cross")
H=.20
RIDGE=.01
SPECS=dict(branches=list(BRANCHES),dose=H,ridge=RIDGE,loss="K/IDCG-weighted mean list cross entropy on anchored logits",
           fit="Sep17 known users disjoint from Sep18/19, common five-vector across the two parents",
           placebo="np.roll(beta,1)",threshold="gain >= .001 lower CI>0 vs untouched and same doses permuted on Sep18",
           inputs="No y or position in either network; measured physical dense perturbations around exact EMA.",
           inference="Identical cells=22000, workers=0, actual weight and bias edits, BF16; standardize within full feed after archive anchoring.")


def write(name,obj):
    ref.write(OUT/name,obj)


def get_program():
    import codex_branch_weight_program as bp
    assert tuple(bp.BRANCHES)==BRANCHES
    return bp


def cohort(day):
    s=ref.Split("train")
    f=np.load(ref.STRONG/f"{day}_feeds.npy")
    assert len(f)=={"thu":19081,"fri":25589}[day] and (np.diff(f)>0).all()
    m=s.M[f]
    ts=s.col("ts")[f].astype("int64")
    assert np.all((ts+10800)//86400==np.datetime64("2026-09-"+("17" if day=="thu" else "18"),"D").astype(int))
    q=np.load(ref.LATE/"query_union.npy");idx=np.searchsorted(q,f)
    assert np.array_equal(q[idx],f)
    off=ref.off(m); rr=ref.row_ids(ref.off(s.M[q])[idx],m)
    uid=s.col("user_id")[f].astype("int64")
    uid=np.where(uid>0,uid,-1-s.col("feed_id")[f].astype("int64"))
    return s,f,m,off,rr,uid


def init():
    OUT.mkdir(parents=True,exist_ok=True)
    bp=get_program()
    parents=ref.read(ref.OUT/"ready.json")["parents"]
    _,f,_,_,_,u=cohort("thu");_,v,_,_,_,w=cohort("fri")
    assert not np.intersect1d(u[u>0],w[w>0]).size
    write("plan.json",dict(spec=SPECS,parents=parents,source=ref.sha(__file__),program=ref.sha(bp.__file__),
          query_sha={"thu":ref.digest(f),"fri":ref.digest(v)},rho="Program dates refer to MSK. Original parents trained strictly before Sep15. RF inferred.",
          sparse={day:ref.sha(ref.STRONG/f"{day}_sparse_score.npy") for day in ("thu","fri")}))


def basis(shard):
    p=np.eye(5)
    inds=list(range(3)) if shard==0 else list(range(3,5))
    return np.array([np.zeros(5),*[v for i in inds for v in (-H*p[i],H*p[i])]],np.float32),inds


def score(day,tag,shard):
    bp=get_program();start=time.perf_counter();md=ref.read(OUT/"plan.json")
    assert md["source"]==ref.sha(__file__) and md["program"]==ref.sha(bp.__file__)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    s,f,m,o,rr,uid=cohort(day)
    assert md["query_sha"][day]==ref.digest(f)
    rd=ref.pre.TemporalFeeds("train",256,caus=1,query_only=True).open()
    assert rd.c["pos"] is None and rd.c["tgt"] is None and rd.ca_ok[f].all()
    tab=ref.pre.data.Table("train",used=ref.used(s,f))
    net,_=ref.load(tag,md)
    if day=="thu":
        profiles,idx=basis(shard)
    else:
        fit=ref.read(OUT/"fit.json")
        assert fit["plan_sha"]==ref.sha(OUT/"plan.json")
        w=np.array(fit["coefficients"]);idx=[]
        profiles=np.array([np.zeros(5),w,np.roll(w,1)],np.float32)
    net.eval()
    test=rd.cpu_batch(f[:8]);g=tab.to_gpu(test)
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
        native=net(ref.batch_inputs(g))[0].clone()
        edited=bp.ScaledRanker(net,profiles).eval()
        c,r=edited(g)
        assert torch.equal(native,c) and torch.isfinite(r[g["cm"]]).all()
        if day=="thu":assert all((r[...,i][g["cm"]]!=native[g["cm"]]).any() for i in range(r.shape[-1]))
    # Each call returns the same physical zero weights at its start, including after the batch-level proof.
    pred=ref.predict(edited,rd,tab,f,cells=22000,aux=True,workers=0)
    assert pred.shape==(o[-1],len(profiles)) and np.isfinite(pred).all()
    name=f"{day}_{tag}_{shard}"
    out=OUT/(name+".npy");np.save(out,pred)
    write(name+".json",dict(source=md["source"],program=md["program"],parent=md["parents"][tag],scores=ref.digest(pred),
          profiles=profiles.tolist(),indices=idx,seconds=time.perf_counter()-start,query=ref.digest(f),rows=int(o[-1])))
    print(name,"done",time.perf_counter()-start,flush=True)


def load(day,tag,shard):
    key=f"{day}_{tag}_{shard}"
    s=np.load(OUT/(key+".npy"),mmap_mode="r");info=ref.read(OUT/(key+".json"))
    md=ref.read(OUT/"plan.json")
    assert info["source"]==md["source"] and info["program"]==md["program"] and info["parent"]==md["parents"][tag]
    assert ref.digest(s)==info["scores"] and info["query"]==md["query_sha"][day]
    return s


def archived(rr,tag):
    schema=ref.read(ref.FORWARD/"train.json")["schema"]
    return np.load(ref.FORWARD/"train.npy",mmap_mode="r")[rr,schema.index(tag+"_click")].astype("float64")


def check_native(new,prior):
    err=new.astype("float64")-prior
    rmse=float(np.sqrt(np.mean(err**2)));corr=float(np.corrcoef(new,prior)[0,1])
    assert rmse<.035 and corr>.9998
    return dict(rmse=rmse,pearson=corr,exact_fraction=float(np.mean(err==0)))


def objectives(anchor,x,y,m,off):
    n=np.arange(len(m))
    repeat=np.repeat(n,m)
    k=np.add.reduceat(y,off[:-1]).astype(int)
    assert np.all(k>=1)
    ids=np.r_[0,(1/np.log2(np.arange(1,max(k)+1)+1)).cumsum()]
    wt=k/ids[k];wt/=wt.sum()
    target=y.astype("float64")/k[repeat]
    def fun(beta):
        a=anchor+x@beta
        mx=np.maximum.reduceat(a,off[:-1]);term=np.exp(a-mx[repeat])
        den=np.add.reduceat(term,off[:-1])
        loss=wt@(mx+np.log(den)-np.add.reduceat(target*a,off[:-1]))+RIDGE*np.dot(beta,beta)/2
        grad=x.T@((term/den[repeat]-target)*wt[repeat])+RIDGE*beta
        return loss,grad
    return fun


def fit():
    s,f,m,o,rr,uid=cohort("thu")
    md=ref.read(OUT/"plan.json")
    anchor=np.load(ref.STRONG/"thu_sparse_score.npy").astype("float64")
    x=np.zeros((len(anchor),5),dtype="float64")
    audit={}
    for tag in ref.TAGS:
        old=archived(rr,tag);zero=None
        for sh in (0,1):
            a=load("thu",tag,sh);profiles,inds=basis(sh)
            if zero is None:zero=a[:,0].astype("float64");audit[tag]=check_native(zero,old)
            else:assert np.array_equal(a[:,0],zero)
            for j,i in enumerate(inds):
                lo=ref.slate_z(old+(a[:,1+2*j].astype("float64")-zero),o,m)[0]
                hi=ref.slate_z(old+(a[:,2+2*j].astype("float64")-zero),o,m)[0]
                x[:,i]+=.4*(hi-lo)/(2*H)
    y=s.col("c_target")[ref.row_ids(s.c_off[f],m)]
    assert ref.sha(ref.STRONG/"thu_sparse_score.npy")==md["sparse"]["thu"]
    obj=objectives(anchor,x,y,m,o)
    zero,grad=obj(np.zeros(5))
    sol=minimize(obj,np.zeros(5),method="L-BFGS-B",jac=True,bounds=[(-H,H)]*5,
                 options=dict(gtol=1e-10,ftol=1e-13,maxiter=100))
    assert sol.success and np.max(abs(sol.x))<=H and np.isfinite(sol.fun)
    write("fit.json",dict(plan_sha=ref.sha(OUT/"plan.json"),coefficients=sol.x.tolist(),placebo=np.roll(sol.x,1).tolist(),
          objective_native=zero,objective_fitted=sol.fun,initial_gradient=grad.tolist(),fit_ndcg_is_selection_only=True,
          n=len(f),rows=len(y),native_parity=audit,source_sha=md["source"],design_sha=ref.digest(x)))
    print("coefficients",sol.x,flush=True)


def evaluate():
    s,f,m,o,rr,u=cohort("fri")
    anchor=np.asarray(np.load(ref.STRONG/"fri_sparse_score.npy"),dtype="float64")
    y=s.col("c_target")[ref.row_ids(s.c_off[f],m)];nd=lambda v:ref.tie_metrics(y,v,o).pessimistic
    md=ref.read(OUT/"plan.json")
    assert ref.sha(ref.STRONG/"fri_sparse_score.npy")==md["sparse"]["fri"]
    scores=[anchor.copy() for _ in range(3)];state={}
    for tag in ref.TAGS:
        a=load("fri",tag,0);orig=archived(rr,tag);zero=a[:,0].astype("float64")
        state[tag]=check_native(zero,orig);z0=ref.slate_z(orig,o,m)[0]
        single=[]
        for j in range(3):
            physical=orig+(a[:,j].astype("float64")-zero)
            dz=ref.slate_z(physical,o,m)[0]-z0
            scores[j]+=.4*dz
            single.append(nd(physical))
        state[tag]["single_edit_native"]=ref.paired_delta(single[1]-single[0],u)
        state[tag]["single_edit_placebo"]=ref.paired_delta(single[1]-single[2],u)
    assert np.array_equal(anchor,scores[0])
    q=list(map(nd,scores));assert abs(q[0].mean()-.38698791415729944)<1e-12
    names=("native","edit","placebo")
    deltas={f"{names[a]}_minus_{names[b]}":ref.paired_delta(q[a]-q[b],u) for a,b in ((1,0),(1,2),(2,0))}
    gate=all(deltas[key]["delta"]>=.001 and deltas[key]["ci95"][0]>0 for key in ("edit_minus_native","edit_minus_placebo"))
    np.savez_compressed(OUT/"fri_per_feed.npz",feeds=f,user=u,**dict(zip(names,q)))
    report=dict(plan=md,fit=ref.read(OUT/"fit.json"),means={k:float(v.mean()) for k,v in zip(names,q)},contrasts=deltas,
                parent_replays=state,n=len(f),rows=int(o[-1]),gate=gate,per_feed_sha=ref.sha(OUT/"fri_per_feed.npz"))
    write("result.json",report);print(report["means"],deltas,gate,flush=True)


def wave(day):
    specs=[(t,sh) for t in ref.TAGS for sh in ((0,1) if day=="thu" else (0,))]
    children=[]
    for i,(tag,shard) in enumerate(specs):
        log=(OUT/f"{day}_{tag}_{shard}.log").open("w")
        proc=subprocess.Popen([sys.executable,"-B","-u",__file__,"score",day,tag,str(shard)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i+4)),stdout=log,stderr=subprocess.STDOUT)
        children.append((proc,log))
    codes=[p.wait() for p,h in children]
    for p,h in children:h.close()
    if any(codes):raise RuntimeError((day,codes))


def proof():
    rng=np.random.default_rng(9);m=np.array([3,7,4]);o=ref.off(m);x=rng.normal(size=(m.sum(),5))
    a=rng.normal(size=m.sum());y=np.zeros(m.sum());y[[0,4,6,11]]=1
    fun=objectives(a,x,y,m,o);w=np.array([-.05,.1,.02,-.2,.15])
    grad=fun(w)[1];eye=np.eye(5)
    numerical=np.array([(fun(w+1e-5*d)[0]-fun(w-1e-5*d)[0])/2e-5 for d in eye])
    np.testing.assert_allclose(grad,numerical,atol=1e-7)
    assert np.array_equal(np.sort(np.roll(w,1)),np.sort(w))
    print("PASS per-slate objective, ridge gradient and equal-dose placebo")


if __name__=="__main__":
    cmd=argparse.ArgumentParser();cmd.add_argument("action",choices=("proof","launch","score","fit","evaluate"))
    cmd.add_argument("day",nargs="?");cmd.add_argument("tag",nargs="?");cmd.add_argument("shard",nargs="?",type=int);args=cmd.parse_args()
    if args.action=="proof":proof()
    elif args.action=="score":score(args.day,args.tag,args.shard)
    elif args.action=="fit":fit()
    elif args.action=="evaluate":evaluate()
    else:init();wave("thu");fit();wave("fri");evaluate()
