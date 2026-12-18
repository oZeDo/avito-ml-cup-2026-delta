"""One 3,500-step production devs1 replay with the evaluated S1 feeds and their S1 users removed."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import codex_staged_oos_screen as previous
from codex_staged_oos_eval import normalize,keys
from codex_modern_stack_inputs import forward_mask,off,row_ids,digest
from codex_quick_rank_screen import paired_delta
from common import Split,ndcg_groups

W=previous.W
OUT=W/"codex_stage_s1_surrogate_v1"
BASE=previous.OUT
ARM="s1sur"
TAG="cx_stageoos_s1sur21"
DEV=previous.TAGS["dev"]
BASE_PROOF="88881e0bf56374eb1178a5e3fa8c8a14b5f89b4f362a9ce2249b11ab8d3e831f"
FIT_SHA="c723e4b76e414c388a44d52f26a964658d8c4e050819ace94efc709ac6d5a031"
FORBIDDEN_SHA="964a37a5ba93fcf2b2a84b1c3653a28e6f3927f350a030ea46983da703250aa2"
SCHEDULE="df0289caa37f2a32b0d7122a6b90ec8eb0cc628b344d43c658a0a4321661c969"
AUDIT=previous.audit_batches
ORIGINAL_SOURCES=previous.sources
CONTRASTS={"direct":("dev","surrogate"),"paired_f4_blends":("dev50","surrogate50"),"dev50_vs_f4":("dev50","f4")}
K4_CONTRASTS={"paired_k4_blends":("dev_k4","surrogate_k4"),"dev_k4_vs_k4":("dev_k4","k4")}
K4_PATH=W/"codex_s1_reference_k4_v1.npz"
K4_SCORE_SHA="ffecd61b44a48004089c8b741421e02ff62efe19a1f167c5eacd16660e32ffbf"


def sources():
    return {**ORIGINAL_SOURCES(),Path(__file__).name:previous.sha(__file__)}


def selection(s):
    held,q,days=previous.cohorts(s)
    uid=s.col("user_id")
    known=np.unique(uid[q][uid[q]>0])
    original=previous.data.select_feeds("devs1");dev=previous.data.select_feeds("dev")
    assert np.array_equal(original,np.union1d(dev,held))
    forbidden=np.union1d(q,held[np.isin(uid[held],known)])
    fit=np.setdiff1d(original,forbidden)
    extras=np.setdiff1d(fit,dev)
    assert digest(fit)==FIT_SHA and digest(forbidden)==FORBIDDEN_SHA
    assert np.array_equal(extras,np.setdiff1d(held,forbidden))
    assert np.isin(dev,fit).all() and not np.intersect1d(uid[extras],known).size
    assert np.intersect1d(q,fit).size==0 and np.intersect1d(known,uid[dev]).size==889
    return fit,forbidden,extras,q,days


def recipe():
    with patch.dict(previous.TAGS,{ARM:TAG}):
        _,cfg=previous.recipe(ARM)
    dev=previous.recipe("dev")[1]
    assert cfg==dict(dev,tag=TAG,feeds=ARM)
    return cfg


def coverage(s,f,extras):
    ts=s.col("ts");m=s.M[f].astype(np.int64);early=previous.data.day_off(ts)[f]<11
    empty=ts[f].astype(np.int64)-5*86400<=int(ts.min())
    added=np.isin(f,extras)
    def group(mask):
        return dict(feeds=int(mask.sum()),feed_share=float(mask.mean()),rows=int(m[mask].sum()),
                    row_share=float(m[mask].sum()/m.sum()))
    return dict(total=len(f),total_rows=int(m.sum()),added_s1=group(added),before_dev_dates=group(early),
                no_prior_train_source_at_lag5=group(empty),archive_future_limit=int(ts[f].max())-5*86400)


def cache_coverage(s,f,extras,old):
    root=Path(previous.data.CAUS)/"train_lag5"
    mask=np.load(root/"uk_c_feeds.npy")
    compact=off(np.where(mask,s.M,0))
    flags=np.isin(f,extras)
    empty=s.col("ts")[f].astype(np.int64)-5*86400<=int(s.col("ts").min())
    rng=np.random.default_rng(512048)
    subsets={k:np.sort(rng.choice(f[v],min(512,v.sum()),replace=False)) for k,v in
             (("supplement_empty",flags&empty),("supplement_nonempty",flags&~empty),("late_non_s1",~flags))}
    result={}
    for b in previous.data.CAUS_BLOCKS:
        member=np.load(root/f"{b}_feeds.npy")
        assert np.array_equal(member,mask) and digest(member)==old["archive"][b]["mask_sha"] and member[f].all()
        arr=np.load(root/f"{b}.npy",mmap_mode="r")
        assert list(arr.shape)==old["archive"][b]["shape"] and len(arr)==compact[-1]
        keep=previous.data.caus_keep()[b]
        md={}
        for label,ids in subsets.items():
            rr=row_ids(compact[ids],s.M[ids])
            sample=arr[rr][:,keep]
            md[label]=dict(sample_feeds=len(ids),sample_rows=len(rr),missing_cell_share=float((~np.isfinite(sample)).mean()))
            if b=="fs_c":
                names=previous.read(root/"fs_c_names.json")
                exposure=arr[rr,names.index("it_imp_all")]
                assert np.isfinite(exposure).all()
                if label=="supplement_empty":assert np.all(exposure==0)
                md[label]["rows_any_prior_item_impression"]=float((exposure>0).mean())
        result[b]=md
    return result


def control():
    old=previous.read(BASE/"proof_server.json")
    assert previous.sha(BASE/"proof_server.json")==BASE_PROOF and old["source"]==ORIGINAL_SOURCES()
    assert old["parent_sha"]==previous.sha(W/"nn_g2e_last.pt")==previous.PARENT_SHA
    assert old["stats_sha"]==previous.sha(previous.data.CAUS_STATS) and old["used_sha"]==previous.sha(W/"emb_used_d5s1.npy")
    assert old["steps"]==3500 and old["horizon"]==11733 and old["freeze_steps"]==1500
    done=previous.read(BASE/"dev_done.json");seal=previous.read(BASE/"dev_sealed.json")
    assert done["proof_sha"]==seal["proof_sha"]==BASE_PROOF and done["args"]==old["arms"]["dev"]["cfg"]==previous.recipe("dev")[1]
    assert done["checkpoint_sha"]==seal["checkpoint_sha"]==previous.sha(W/f"nn_{DEV}_last.pt")
    assert seal["score_sha"]==digest(np.load(BASE/"dev_q.npy",mmap_mode="r"))
    assert done["val_sha"]==previous.sha(W/f"nn_{DEV}_val_last.npy")
    return old,done,seal


def gate(primary,days):
    return (primary["direct"]["delta"]>=.001 and all(primary[k]["ci95"][0]>0 for k in CONTRASTS)
            and all(day[k]["delta"]>0 for day in days for k in CONTRASTS))


def proof(server):
    OUT.mkdir(exist_ok=True)
    s=Split("train");fit,forbidden,extras,q,days=selection(s)
    cfg=recipe();bs=previous.data.make_batches(s.M,fit,10000,True,2100,1024)
    observed=AUDIT(bs,s,forbidden,q)
    assert observed["schedule_sha"]==SCHEDULE and observed["steps"]==3500 and observed["fit_feeds"]==436180
    accepted={k:{"delta":.0011,"ci95":[.00001,.0021]} for k in CONTRASTS}
    assert gate(accepted,[accepted,accepted])
    assert not gate(accepted,[accepted,dict(accepted,direct={"delta":0.,"ci95":[-.01,.01]})])
    assert not gate(dict(accepted,paired_f4_blends={"delta":.01,"ci95":[-.01,.03]}),[accepted,accepted])
    assert not gate(dict(accepted,direct={"delta":.0009,"ci95":[.0001,.0017]}),[accepted,accepted])
    md=dict(source=sources(),matched_proof=BASE_PROOF,arms={ARM:dict(cfg=cfg,population_sha=digest(fit),**observed)},
            exclusion_sha=digest(forbidden),exclusions=len(forbidden),extra_s1=len(extras),query_sha=digest(q),
            days={k:len(v) for k,v in days.items()},population=coverage(s,fit,extras),
            schedule=coverage(s,np.concatenate(bs[:3500]),extras),
            decision_rule="Pooled Thu+Fri direct dev minus surrogate >=.001. Pooled direct, dev50 minus surrogate50 and dev50 minus F4 must each have positive user-clustered 95% lower bounds. All three individual-day effects must be positive on both days. Secondary veto: both equal-weight K4 contrasts must have positive pooled estimates, and positive Saturday estimates on replication. Saturday opens only after the pooled gate and veto pass.",
            source_policy="Rows and users selected from TRAIN IDs, days and exposure membership only. F4 and K4 enter only the evaluation.")
    if server:
        old,done,seal=control()
        md.update(parent_sha=old["parent_sha"],stats_sha=old["stats_sha"],dev_done=done,dev_seal=seal,
                  sampled_feature_missing=cache_coverage(s,np.concatenate(bs[:3500]),extras,old))
    previous.write(OUT/("proof_server.json" if server else "proof_local.json"),md)
    print(json.dumps({k:md[k] for k in ("population","schedule","exclusions","extra_s1")},indent=2),flush=True)


def train_or_predict(action):
    md=previous.read(OUT/"proof_server.json")
    assert md["source"]==sources() and md["matched_proof"]==BASE_PROOF and md["dev_done"]==control()[1]
    s=Split("train");fit,forbidden,_,q,_=selection(s)
    select=previous.data.select_feeds
    def chosen(name):
        return fit if name==ARM else select(name)
    def audited(batches,split,_held,query):
        assert np.array_equal(query,q)
        return AUDIT(batches,split,forbidden,query)
    with ExitStack() as stack:
        for obj,name,value in ((previous,"OUT",OUT),(previous,"sources",sources),(previous,"audit_batches",audited),
                               (previous.data,"select_feeds",chosen)):
            stack.enter_context(patch.object(obj,name,value))
        stack.enter_context(patch.dict(previous.TAGS,{ARM:TAG}))
        (previous.fit if action=="fit" else previous.predict)(ARM)


def official():
    v=Split("val");f=np.flatnonzero(forward_mask(v));m=v.M[f]
    rows=row_ids(v.c_off[f],m);ofs=off(m);labels=v.col("c_target")[rows]
    nd={}
    for key,folder,arm,tag in (("dev",BASE,"dev",DEV),("surrogate",OUT,ARM,TAG)):
        path=W/f"nn_{tag}_val_last.npy"
        assert previous.sha(path)==previous.read(folder/f"{arm}_done.json")["val_sha"]
        nd[key]=ndcg_groups(labels,np.load(path,mmap_mode="r")[rows,0],ofs)
    clean=np.load(W/"x_fut_val.npy",mmap_mode="r")[v.c_off[f],0]<=0
    users=keys(v,f)
    return {k:dict(dev=float(nd["dev"][mask].mean()),surrogate=float(nd["surrogate"][mask].mean()),
                   dev_minus_surrogate=paired_delta((nd["dev"]-nd["surrogate"])[mask],users[mask]))
            for k,mask in (("forward",np.ones(len(f),bool)),("forward_clean",clean))}


def evaluate():
    s=Split("train");_,q,days=previous.cohorts(s);m=s.M[q];packed=off(m)
    old,_,_=control();proof=previous.read(OUT/"proof_server.json")
    assert proof["source"]==sources() and proof["matched_proof"]==BASE_PROOF
    assert previous.sha(previous.REF)==old["reference_sha"]==previous.REFERENCE_SHA
    item_sha=digest(s.col("c_item")[row_ids(s.c_off[q],m)])
    with np.load(previous.REF) as a:
        assert np.array_equal(q,a["feeds"]) and item_sha==a["item_sha"].item()
        scores={"f4":normalize(a["score"],m)}
    k4_sha=previous.sha(K4_PATH)
    with np.load(K4_PATH) as a:
        meta=json.loads(a["source"].item())
        assert meta["family"]=="k4" and meta["tags"]==["k2n","k2e","k2f","k2d"]
        assert meta["score_sha"]==digest(a["score"])==K4_SCORE_SHA and meta["query_sha"]==digest(q)
        assert a["item_sha"].item()==item_sha==meta["item_sha"]
        assert np.array_equal(q,a["feeds"]) and a["score"].shape==(packed[-1],) and np.isfinite(a["score"]).all()
        scores["k4"]=normalize(a["score"],m)
    for key,folder,arm in (("dev",BASE,"dev"),("surrogate",OUT,ARM)):
        seal=previous.read(folder/f"{arm}_sealed.json")
        done=previous.read(folder/f"{arm}_done.json")
        assert seal["proof_sha"]==done["proof_sha"]==previous.sha(folder/"proof_server.json")
        assert seal["checkpoint_sha"]==done["checkpoint_sha"] and seal["query_sha"]==digest(q)
        a=np.load(folder/f"{arm}_q.npy",mmap_mode="r")
        assert digest(a)==seal["score_sha"] and len(a)==packed[-1] and np.isfinite(a).all()
        scores[key]=normalize(a,m);scores[key+"50"]=(scores[key]+scores["f4"])*.5
        scores[key+"_k4"]=(scores[key]+scores["k4"])*.5
    def measure(f):
        ix=np.searchsorted(q,f);l=s.M[f]
        assert np.array_equal(q[ix],f)
        r=row_ids(packed[ix],l);labels=s.col("c_target")[row_ids(s.c_off[f],l)]
        nd={k:ndcg_groups(labels,p[r],off(l)) for k,p in scores.items()}
        u=keys(s,f)
        return dict(ndcg={k:float(a.mean()) for k,a in nd.items()},
                    pairs={k:paired_delta(nd[a]-nd[b],u) for k,(a,b) in {**CONTRASTS,**K4_CONTRASTS}.items()})
    a,b=days["thu"],days["fri"]
    result={k:measure(f) for k,f in (("thu",a),("fri",b),("primary_pooled",np.union1d(a,b)))}
    pooled=result["primary_pooled"]["pairs"]
    result["primary_pass"]=gate(pooled,[result[k]["pairs"] for k in ("thu","fri")])
    result["k4_pooled_pass"]=all(pooled[k]["delta"]>0 for k in K4_CONTRASTS)
    result["k4_reference_sha"]=k4_sha
    result["decision"]="stop_after_pooled_primary" if not result["primary_pass"] else "stop_after_pooled_k4"
    if result["primary_pass"] and result["k4_pooled_pass"]:
        result["sat"]=measure(days["sat"])
        result["decision"]="positive_saturday_replication" if all(p["delta"]>0 for p in result["sat"]["pairs"].values()) else "unconfirmed_saturday"
    result["official_forward_diagnostic"]=official()
    result["proof_sha"]=previous.sha(OUT/"proof_server.json")
    result["limits"]="A single reduced training run and reused development dates. Both stages use the production-style f5q sensor with later unlabeled appearances; v19b used f5r. Non-S1 dev can share query users; pretraining excludes all S1 labels and both arms' lagged archives predate the held feeds. The primary was fixed after observing dev versus d5 and prior F4 performance."
    previous.write(OUT/"decision.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("proof","fit","predict","evaluate"))
    p.add_argument("--server",action="store_true")
    a=p.parse_args()
    if a.action=="proof":proof(a.server)
    elif a.action=="evaluate":evaluate()
    else:train_or_predict(a.action)
