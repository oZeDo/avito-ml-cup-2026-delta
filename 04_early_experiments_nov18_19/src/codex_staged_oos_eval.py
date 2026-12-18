"""Predeclared paired, clustered comparison of full-list NDCG on held S1 feeds."""
import json
import numpy as np
import codex_staged_oos_screen as run
from codex_modern_stack_inputs import forward_mask,off,row_ids,digest
from codex_quick_rank_screen import paired_delta
from common import Split,ndcg_groups


def normalize(x,lengths):
    offsets=off(lengths)[:-1]
    centered=x.astype(np.float64)-np.repeat(np.add.reduceat(x.astype(np.float64),offsets)/lengths,lengths)
    sd=np.sqrt(np.add.reduceat(centered**2,offsets)/lengths)
    return centered/np.repeat(sd+1e-9,lengths)


def keys(s,f):
    u=s.col("user_id")[f].astype(np.int64)
    return np.where(u>0,u,-1-s.col("feed_id")[f].astype(np.int64))


def decide(measure):
    result={d:measure(d) for d in ("thu","fri")}
    trials=("d5_minus_dev","blend_d5_minus_blend_dev","blend_d5_minus_f4")
    comparisons=[result["fri"]["paired"][k] for k in trials]
    if any(m["ci95"][1]<.001 for m in comparisons):
        status="stop_for_requested_effect_size"
    elif any(m["delta"]<.001 or m["ci95"][0]<=0 for m in comparisons):
        status="inconclusive_no_promotion"
    else:
        result["sat"]=measure("sat")
        good=all(result["sat"]["paired"][k]["delta"]>0 for k in trials)
        status="positive_saturday_replication" if good else "unconfirmed_on_saturday"
    return dict(status=status,**result)


def gate_check():
    calls=[]
    def result(d,delta,lo,hi):
        calls.append(d)
        return {"paired":{k:dict(delta=delta,ci95=[lo,hi]) for k in
                ("d5_minus_dev","blend_d5_minus_blend_dev","blend_d5_minus_f4")}}
    r=decide(lambda d:result(d,.0011,-.001,.003))
    assert calls==["thu","fri"] and r["status"]=="inconclusive_no_promotion"
    calls.clear()
    r=decide(lambda d:result(d,.0011,.0001,.0021))
    assert calls==["thu","fri","sat"] and r["status"]=="positive_saturday_replication"
    arr=np.array([2.,2.,3.,1.,-4.,-4.])
    z=normalize(arr,np.array([2,2,2]))
    assert z[0]==z[1]==z[-1]==z[-2]==0 and z[2]>z[3]


def official():
    v=Split("val")
    f=np.flatnonzero(forward_mask(v))
    clean=np.load(run.W/"x_fut_val.npy",mmap_mode="r")[v.c_off[f],0]<=0
    rows=row_ids(v.c_off[f],v.M[f]);offsets=off(v.M[f]);labels=v.col("c_target")[rows]
    nd={}
    for arm,tag in run.TAGS.items():
        path=run.W/f"nn_{tag}_val_last.npy"
        assert run.sha(path)==run.read(run.OUT/f"{arm}_done.json")["val_sha"]
        p=np.load(path,mmap_mode="r")
        assert p.shape[0]==v.c_off[-1] and np.isfinite(p[rows,0]).all()
        nd[arm]=ndcg_groups(labels,p[rows,0],offsets)
    return {k:dict(dev=float(nd["dev"][mask].mean()),d5=float(nd["d5"][mask].mean()),
                   paired=paired_delta((nd["d5"]-nd["dev"])[mask],keys(v,f)[mask]))
            for k,mask in (("last_day",np.ones(len(f),bool)),("last_day_clean",clean))}


def main():
    s=Split("train");_,q,days=run.cohorts(s)
    proof=run.read(run.OUT/"proof_server.json")
    assert proof["source"]==run.sources() and run.sha(run.REF)==proof["reference_sha"]
    lengths=s.M[q];offsets=off(lengths)
    with np.load(run.REF) as archive:
        assert np.array_equal(q,archive["feeds"])
        f4=normalize(archive["score"],lengths)
    p={"f4":f4}
    for arm in run.TAGS:
        raw=np.load(run.OUT/f"{arm}_q.npy",mmap_mode="r")
        md=run.read(run.OUT/f"{arm}_sealed.json")
        done=run.read(run.OUT/f"{arm}_done.json")
        assert md["score_sha"]==digest(raw) and md["query_sha"]==proof["query_sha"]==digest(q)
        assert md["checkpoint_sha"]==done["checkpoint_sha"] and md["proof_sha"]==run.sha(run.OUT/"proof_server.json")
        assert md["rows"]==len(raw)==offsets[-1] and np.isfinite(raw).all()
        p[arm]=normalize(raw,lengths)
        p["blend_"+arm]=(p[arm]+f4)*.5
    raw=np.load(run.OUT/"raw_q.npy",mmap_mode="r")
    md=run.read(run.OUT/"raw_sealed.json")
    assert md["checkpoint_sha"]==proof["parent_sha"]==run.PARENT_SHA
    assert md["query_sha"]==digest(q) and md["proof_sha"]==run.sha(run.OUT/"proof_server.json")
    assert md["score_sha"]==digest(raw) and md["rows"]==len(raw)==offsets[-1] and np.isfinite(raw).all()
    p["raw"]=normalize(raw,lengths)

    def measure(d):
        ids=days[d];ix=np.searchsorted(q,ids);m=s.M[ids]
        assert np.array_equal(q[ix],ids)
        sr=row_ids(offsets[ix],m);yr=row_ids(s.c_off[ids],m)
        y=s.col("c_target")[yr];g=off(m);users=keys(s,ids)
        nd={k:ndcg_groups(y,a[sr],g) for k,a in p.items()}
        paired={a+"_minus_"+b:paired_delta(nd[a]-nd[b],users) for a,b in
                (("d5","dev"),("blend_d5","blend_dev"),("blend_d5","f4"),("blend_dev","f4"),
                 ("d5","raw"),("dev","raw"),("f4","raw"))}
        return dict(feeds=len(ids),rows=len(yr),ndcg={k:float(v.mean()) for k,v in nd.items()},paired=paired)
    r=decide(measure)
    r["official_forward_diagnostic"]=official()
    r["limitations"]=("Both stages exclude every S1 feed from their supervised rows. "
                      "Users can recur and the non-S1 fit includes dates through Sep 20 00:00:48 MSK, so this is a feed holdout. "
                      "Lag-5 label archives close by Sep 15 00:00:48 MSK for every stage-two fit feed. Earlier S1 labels "
                      "can enter those archives, precluding blanket OOS claims for early S1. The f5q sensor "
                      "uses later unlabeled appearances, and the exposure selector uses the historical f3a proxy. "
                      "Validation was reused during previous competition development. Uncertainty is conditional on each day.")
    r["proof_sha"]=run.sha(run.OUT/"proof_server.json")
    run.write(run.OUT/"decision.json",r)
    print(json.dumps(r,indent=2),flush=True)


if __name__=="__main__":
    main()
