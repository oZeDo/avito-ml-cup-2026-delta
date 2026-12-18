"""Fixed 3,500-step production-stage replay. Both training populations exclude S1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.update(AVITO_CAUS="E:/avito/cache_causal/all5", CAUS_EXTRA="f5q",
                  AVITO_LAG="5", AVITO_TEACHER="", AVITO_NP_BATCH="1")
import numpy as np
import torch
from common import Split
from codex_modern_stack_inputs import digest, off, row_ids, used
from codex_ndcgw_train import capture_args, sha
from codex_ndcgw_full_train import construct_exact_cpu
import nn3_data as data
import nn3_train as trainer

W = Path(data.W)
OUT = W/"codex_staged_oos_screen_v1"
REF = W/"codex_staged_oos_reference_v1.npz"
COHORT = W/"codex_weekend_cut13_v1"
TAGS = {"dev":"cx_stageoos_dev21", "d5":"cx_stageoos_d521"}
STEPS, HORIZON, SEED = 3500, 11733, 21
DAYS = ("thu","fri","sat")
PARENT_SHA = "4f009448d54990a280c8f504d23d10f5cdf27ad089b546d32f3b191427493639"
REFERENCE_SHA = "387a04ef88e468c577be2bf9c63329d850f6f59b2413dfa3d1f729ad6102ed8b"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,indent=2))
    os.replace(tmp,path)


def cohorts(s):
    held = np.load(W/"train_s1_feeds.npy")
    rf = np.load(W/"train_rand_feeds.npy",mmap_mode="r")
    expected = read(COHORT/"plan.json")["selections"]
    by_day = {}
    for day in DAYS:
        name = day+"_s1"
        f = np.load(COHORT/(name+".npy"))
        assert digest(f)==expected[name]["index_sha256"] and np.isin(f,held).all() and rf[f].all()
        by_day[day] = f
    q = np.unique(np.concatenate(list(by_day.values())))
    assert len(q)==7434 and int(s.M[q].sum())==768570 and np.all(np.diff(held)>0)
    return held,q,by_day


def reference():
    from codex_history_category_prior import s1_score
    s = Split("train")
    held,q,_ = cohorts(s)
    ix = np.searchsorted(held,q)
    assert np.array_equal(held[ix],q)
    scores = s1_score(held,ix,s)
    files = [W/f"nn_{tag}_trs1_last.npy" for tag in ("f4a","f4b","f4c")]
    logs = [W/f"nn_{tag}_log.json" for tag in ("f4a","f4b","f4c")]
    logs += [W/f"nn_{read(p)['args']['init']}_log.json" for p in logs]
    provenance = {p.name:sha(p) for p in files+logs}
    np.savez_compressed(REF,feeds=q,score=scores,
                        item_sha=digest(s.col("c_item")[row_ids(s.c_off[q],s.M[q])]),
                        source=json.dumps(provenance,sort_keys=True))
    print("Reference",REF,sha(REF),len(q),len(scores),flush=True)


def recipe(arm):
    historical = read(W/"nn_s5_g2e_log.json")
    a = historical["args"].copy()
    assert historical["final"]["step"]==HORIZON and a["feeds"]=="devs1" and a["init"]=="g2e"
    a.update(tag=TAGS[arm],feeds=arm,stop_step=STEPS,eval_every=1_000_000,pred_test=0,pred_s1=0,resume_auto=0)
    cli = [v for k,v0 in a.items() for v in ("--"+k,str(v0))]
    cfg = capture_args(cli)
    assert all(cfg[k]==v for k,v in a.items())
    assert cfg["epochs"]==1.5 and cfg["freeze_steps"]==1500 and cfg["seed"]==SEED
    assert cfg["warm"]==1000 and cfg["lr_trunk"]==.00015 and cfg["lr"]==.0005 and cfg["ema"]==.9995
    assert not any(cfg[n] for n in ("sub_p","feedw","htask","val_mix","rand_mix","hist_mix","distill","max_feeds"))
    return cli,cfg


def sources():
    names=("codex_staged_oos_screen.py","codex_staged_oos_eval.py","codex_ndcgw_train.py",
           "codex_ndcgw_full_train.py","nn3_data.py","nn3_model.py","nn3_arch.py","nn3_train.py",
           "nn_model.py","codex_modern_stack_inputs.py","common.py","codex_quick_rank_screen.py")
    return {n:sha(Path(__file__).with_name(n)) for n in names}


def parent_log():
    old=read(W/"nn_g2e_log.json")
    a=old["args"]
    assert old["final"]["step"]==136062 and a["feeds"]=="full" and a["epochs"]==6 and a["seed"]==21
    assert not any(a.get(k,0) for k in ("init","caus","max_feeds","val_mix","htask","rand_mix","hist_mix","distill"))
    return old


def audit_batches(batches,s,held,q):
    assert len(batches)>=STEPS
    chosen=batches[:STEPS]
    fit=np.concatenate(chosen)
    assert len(np.unique(fit))==len(fit) and not np.intersect1d(held,fit).size
    h=hashlib.sha256()
    for ids in chosen:
        h.update(np.asarray([len(ids)],dtype="<i4").tobytes())
        h.update(ids.astype("<i4").tobytes())
    u,ts=s.col("user_id"),s.col("ts")
    known_q=u[q];known_q=known_q[known_q>0]
    maximum=int(ts[fit].max())
    assert maximum-5*86400<int(ts[q].min())
    return dict(schedule_sha=h.hexdigest(),steps=len(chosen),fit_feeds=len(fit),
                fit_rows=int(s.M[fit].sum()),min_fit_ts=int(ts[fit].min()),max_fit_ts=maximum,
                latest_possible_lag5_source_ts=maximum-5*86400,
                overlap_known_eval_users=len(np.intersect1d(known_q,u[fit])),
                fit_day_counts=np.bincount(data.day_off(ts)[fit],minlength=14).tolist(),
                fit_random=int(np.load(W/"train_rand_feeds.npy",mmap_mode="r")[fit].sum()))


def proof(server):
    from codex_staged_oos_eval import gate_check
    gate_check()
    OUT.mkdir(exist_ok=True)
    s=Split("train")
    held,q,_=cohorts(s)
    full=data.select_feeds("full")
    assert np.array_equal(full,np.setdiff1d(np.arange(s.n),held))
    assert len(full)==int((s.n-len(held)))
    parent=parent_log()
    ref=sha(REF)
    assert ref==REFERENCE_SHA,ref
    with np.load(REF) as a:
        assert np.array_equal(a["feeds"],q) and a["score"].shape==(int(s.M[q].sum()),) and np.isfinite(a["score"]).all()
        assert a["item_sha"].item()==digest(s.col("c_item")[row_ids(s.c_off[q],s.M[q])])
    ts=s.col("ts")
    result=dict(source=sources(),reference_sha=ref,parent_log_sha=sha(W/"nn_g2e_log.json"),
                production_stage_log_sha=sha(W/"nn_s5_g2e_log.json"),source_fit_sha=digest(full),
                parent_direct_fit_n=len(full),parent_q_shared_known_users=len(np.intersect1d(s.col("user_id")[full],s.col("user_id")[q][s.col("user_id")[q]>0])),
                raw_parent_step=parent["final"]["step"],query_sha=digest(q),query_min_ts=int(ts[q].min()),
                query_max_ts=int(ts[q].max()),horizon=HORIZON,steps=STEPS,seed=SEED,
                freeze_steps=1500,scheduled_epoch_batches=int(HORIZON/1.5),arms={})
    assert len(data.make_batches(s.M,data.select_feeds("devs1"),10000,True,0,1024))*1.5==HORIZON
    day=data.day_off(ts)
    for arm in TAGS:
        _,cfg=recipe(arm)
        f=data.select_feeds(arm)
        assert np.array_equal(f,np.setdiff1d(np.flatnonzero(day>=(11 if arm=="dev" else 5)),held))
        bl=data.make_batches(s.M,f,cfg["cells"],True,SEED*100,cfg["max_b"])
        result["arms"][arm]=dict(cfg=cfg,population=len(f),population_sha=digest(f),**audit_batches(bl,s,held,q))
    if server:
        d=Path(data.CAUS)/"train_lag5"
        all5=data.select_feeds("d5s1")
        counts=int(s.M[all5].sum())
        assert len(all5)==1853872 and data.caus_dim()==139
        archive={}
        for b in data.CAUS_BLOCKS:
            mask=np.load(d/f"{b}_feeds.npy")
            assert np.array_equal(np.flatnonzero(mask),all5)
            arr=np.load(d/f"{b}.npy",mmap_mode="r")
            assert len(arr)==counts
            archive[b]={"shape":list(arr.shape),"dtype":str(arr.dtype),"mask_sha":digest(mask),
                        "schema_sha":sha(Path(data.CAUS)/"val"/f"{b}_names.json")}
        result["archive"]=archive
        st=np.load(data.CAUS_STATS)
        assert st.shape==(2,139) and np.isfinite(st).all()
        result["stats_sha"]=sha(data.CAUS_STATS)
        result["used_sha"]=sha(W/"emb_used_d5s1.npy")
        ckfile=W/"nn_g2e_last.pt"
        ck=torch.load(ckfile,map_location="cpu",weights_only=False)
        assert ck["args"]==parent["args"] and ck["step"]==136062
        assert "c_mu" not in ck["model"]
        model,bias=construct_exact_cpu(recipe("dev")[1])
        difference=model.load_state_dict(ck["model"],strict=False)
        roots={k.split(".")[0] for k in difference.missing_keys}
        assert not difference.unexpected_keys and roots=={"c_mu","c_sd","cnum"}
        bias.load_state_dict(ck["bias"],strict=True)
        result["parent_sha"]=sha(ckfile)
        assert result["parent_sha"]==PARENT_SHA
        result["fresh_keys"]=sorted(roots)
    else:
        # Exercise the exact real constructors without copying the production raw checkpoint to this host.
        with patch.object(data,"caus_dim",return_value=139),patch.object(data,"CAUS_STATS",str(W/"caus_stats_f5r.npy")):
            cfg=recipe("dev")[1]; raw_cfg=dict(cfg,caus=0)
            base,_=construct_exact_cpu(raw_cfg)
            torch.manual_seed(SEED)
            dev,_=construct_exact_cpu(cfg)
            torch.manual_seed(SEED)
            d5,_=construct_exact_cpu(recipe("d5")[1])
            for net in (dev,d5):
                diff=net.load_state_dict(base.state_dict(),strict=False)
                assert not diff.unexpected_keys and {k.split(".")[0] for k in diff.missing_keys}=={"c_mu","c_sd","cnum"}
            assert all(torch.equal(x,d5.state_dict()[k]) for k,x in dev.state_dict().items())
        result["cpu_fixture"]="Both branches exactly match after loading a generated raw V3 state; local f5r statistics served only as a 139-column shape fixture."
    write(OUT/("proof_server.json" if server else "proof_local.json"),result)
    print(json.dumps({k:{kk:v for kk,v in vv.items() if kk!="cfg"} for k,vv in result["arms"].items()},indent=2),flush=True)


class BlindQuery(data.Feeds):
    def open(self):
        super().open()
        self.c["tgt"]=None
        self.c["pos"]=None
        return self

    def cpu_batch(self,fid,seed=0):
        batch=super().cpu_batch(fid,seed)
        assert batch["rf"].all() and not {"y","pos","last","tz"}.intersection(batch)
        return batch


def fit(arm):
    cli,cfg=recipe(arm)
    evidence=read(OUT/"proof_server.json")
    assert evidence["source"]==sources() and evidence["parent_sha"]==sha(W/"nn_g2e_last.pt")
    assert evidence["stats_sha"]==sha(data.CAUS_STATS) and evidence["arms"][arm]["cfg"]==cfg
    done=OUT/f"{arm}_done.json"; checkpoint=W/f"nn_{cfg['tag']}_last.pt"
    if done.exists():
        prev=read(done)
        assert prev["proof_sha"]==sha(OUT/"proof_server.json") and prev["checkpoint_sha"]==sha(checkpoint)
        return
    actual=data.make_batches
    sizing_calls=[];fit_calls=[]
    s=Split("train");held,q,_=cohorts(s)
    def fixed_horizon(M,ids,cells,shuffle,seed=0,max_b=1024,chunk=60000):
        if shuffle and seed==0:
            assert not sizing_calls and digest(ids)==evidence["arms"][arm]["population_sha"]
            sizing_calls.append(True)
            return range(int(HORIZON/1.5))
        batches=actual(M,ids,cells,shuffle,seed,max_b,chunk)
        if shuffle:
            assert seed==SEED*100 and not fit_calls
            assert audit_batches(batches,s,held,q)["schedule_sha"]==evidence["arms"][arm]["schedule_sha"]
            fit_calls.append(True)
        return batches
    def table_ids(ids,key):
        assert key==arm and digest(ids)==evidence["arms"][arm]["population_sha"]
        return np.load(W/"emb_used_d5s1.npy")
    with patch.object(data,"make_batches",fixed_horizon),patch.object(data,"used_emb",table_ids),patch.object(sys,"argv",["nn3_train.py",*cli]):
        trainer.main()
    assert sizing_calls==fit_calls==[True]
    log=read(W/f"nn_{cfg['tag']}_log.json")
    assert log["args"]==cfg and len(log["log"])==1 and log["final"]["step"]==STEPS
    write(done,dict(proof_sha=sha(OUT/"proof_server.json"),checkpoint_sha=sha(checkpoint),
                    val_sha=sha(W/f"nn_{cfg['tag']}_val_last.npy"),args=cfg))


def predict(arm):
    done=read(OUT/f"{arm}_done.json");cfg=done["args"]
    path=W/f"nn_{TAGS[arm]}_last.pt"
    assert sha(path)==done["checkpoint_sha"] and done["proof_sha"]==sha(OUT/"proof_server.json")
    ck=torch.load(path,map_location="cpu",weights_only=False)
    assert ck["args"]==cfg and ck["step"]==STEPS
    model,_=construct_exact_cpu(cfg)
    model.load_state_dict(ck["model"],strict=True);model=model.cuda().eval()
    s=Split("train");_,q,_=cohorts(s)
    table=data.Table("train",used=used(s,q))
    scores=trainer.predict(model,BlindQuery("train",256,caus=1),table,q,cells=14000,workers=3)
    assert scores.shape==(int(s.M[q].sum()),) and np.isfinite(scores).all()
    np.save(OUT/f"{arm}_q.npy",scores)
    write(OUT/f"{arm}_sealed.json",dict(query_sha=digest(q),checkpoint_sha=sha(path),score_sha=digest(scores),
                                         proof_sha=done["proof_sha"],rows=len(scores)))
    if arm=="dev":
        del model,ck
        torch.cuda.empty_cache()
        raw_path=W/"nn_g2e_last.pt"
        assert sha(raw_path)==PARENT_SHA
        ck=torch.load(raw_path,map_location="cpu",weights_only=False)
        raw_args={**capture_args(["--tag","g2e"]),**ck["args"]}
        assert ck["args"]==parent_log()["args"] and not raw_args["caus"]
        raw,_=construct_exact_cpu(raw_args)
        raw.load_state_dict(ck["model"],strict=True)
        scores=trainer.predict(raw.cuda().eval(),BlindQuery("train",256,caus=0),table,q,cells=14000,workers=3)
        assert scores.shape==(int(s.M[q].sum()),) and np.isfinite(scores).all()
        np.save(OUT/"raw_q.npy",scores)
        write(OUT/"raw_sealed.json",dict(query_sha=digest(q),checkpoint_sha=PARENT_SHA,
                                         score_sha=digest(scores),rows=len(scores),proof_sha=done["proof_sha"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("reference","proof","fit","predict"))
    p.add_argument("arm",nargs="?",choices=TAGS)
    p.add_argument("--server",action="store_true")
    args=p.parse_args()
    if args.action=="reference":reference()
    elif args.action=="proof":proof(args.server)
    elif args.action=="fit":fit(args.arm)
    else:predict(args.arm)
