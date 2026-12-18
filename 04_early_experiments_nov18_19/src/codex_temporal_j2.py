"""Paired six-epoch scratch refits with an exclusive 2026-09-15 00:00 MSK cutoff."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from common import Split
from codex_temporal_refit_stand import CUTOFF, digest, make_plan, paired_report, selected_rows
import nn3_data as data
from nn3_data import Feeds, Table, make_batches
from codex_ndcgw_train import capture_args,idcg_weights,loss_factory

W=Path(data.W)
PACK=W/"codex_temporal_j2_cut15_v1"
ROOT=Path("E:/avito/cache_causal")
BLOCKS=("uk_c","oc_c","fs_c","tm_c")
KEY="codex_cut15_basev1"
TAGS={"cx_tref_ce21":"ce","cx_tref_w21":"weighted"}


def paths(split):
    return Path(data.CAUS)/"train_lag5" if split=="train" else ROOT/"gap14"/"val"


def masks(d):
    primary=np.load(d/f"{BLOCKS[0]}_feeds.npy")
    assert primary.dtype==bool
    for b in BLOCKS[1:]:
        assert np.array_equal(primary,np.load(d/f"{b}_feeds.npy"))
    return primary


def schema(d):
    return {b:json.loads((d/f"{b}_names.json").read_text()) for b in BLOCKS}


def fit_statistics(s,fit,mask,source):
    keep=data.caus_keep()
    lengths=np.where(mask,s.M,0);comp=np.r_[0,lengths.cumsum(dtype=np.int64)]
    # Sample whole feeds, not arbitrary compact offsets where dates interleave.
    idx=np.sort(np.random.default_rng(616).choice(fit,min(16384,len(fit)),replace=False))
    assert np.all(s.col("ts")[idx]<CUTOFF)
    result=[]
    for b in BLOCKS:
        a=np.load(source/f"{b}.npy",mmap_mode="r"); assert len(a)==comp[-1]
        width=len(keep[b]);num=np.zeros(width);den=num.copy();square=num.copy()
        for j in range(0,len(idx),512):
            rows,_=selected_rows(comp,idx[j:j+512])
            raw=a[rows[:,None],keep[b]].astype(np.float64)
            ok=np.isfinite(raw); x=np.where(ok,raw,0)
            x=np.sign(x)*np.log1p(np.abs(x))
            den+=ok.sum(0);num+=x.sum(0);square+=(x*x).sum(0)
        mu=num/np.maximum(den,1)
        sd=np.maximum(np.sqrt(np.maximum(square/np.maximum(den,1)-mu*mu,0)),.05)
        result.append(np.stack([mu,sd]))
    st=np.concatenate(result,axis=1).astype(np.float32)
    assert np.isfinite(st).all()
    return st,idx


def click_weight_mean(s,fit):
    vals=np.asarray(s.col("c_target"));hist=np.zeros(301,dtype=np.int64)
    for a in range(0,len(fit),4096):
        rows,off=selected_rows(s.c_off,fit[a:a+4096])
        y=vals[rows];k=np.add.reduceat(y,off[:-1],dtype=np.int64)
        assert (k>=1).all() and (k<=300).all()
        hist+=np.bincount(k,minlength=301)
    assert hist.sum()==len(fit)
    return float(hist@idcg_weights(300)[1]/len(fit))


def gap_source_check(tr):
    d=ROOT/"_idx_gap14";gf=np.load(d/"s_gf.npy",mmap_mode="r"); ts=np.load(d/"s_ts.npy",mmap_mode="r")
    ist=gf<tr.n
    assert np.array_equal(ts[ist],tr.col("ts")[gf[ist]]) and ts[ist].max()<CUTOFF
    assert np.array_equal(np.sort(gf[ist]),np.flatnonzero(tr.col("ts")<CUTOFF))
    return int(ts[ist].max())


def required_environment():
    if (data.CAUS_BLOCKS!=BLOCKS or os.environ.get("AVITO_TEACHER","") or
        os.environ.get("AVITO_LAG","5")!="5"):
        raise ValueError("Temporal refit needs the four base blocks, no teacher, lag five")


def prepare():
    required_environment()
    tr,val=Split("train"),Split("val");p=make_plan(tr,val)
    d=paths("train");mask=masks(d);fit=p["fit"][mask[p["fit"]]];query=p["train_diagnostic"]
    assert len(fit)==1095066 and int(tr.M[fit].sum())==85885899
    assert mask[query].all() and np.all(tr.col("ts")[query].astype(np.int64)-5*86400<CUTOFF)
    assert schema(d)==schema(paths("val")) and masks(paths("val")).all()
    for b in BLOCKS:
        mt=json.loads((d/f"{b}_meta.json").read_text())
        mv=json.loads((paths("val")/f"{b}_meta.json").read_text())
        assert mt["train_lag_days"]==5 and mt["idx"]=="full" and mv["idx"]=="gap14"
    latest=gap_source_check(tr)
    st,sampled=fit_statistics(tr,fit,mask,d);mu=click_weight_mean(tr,fit)
    steps=len(make_batches(tr.M,fit,10000,True,0,1024))*6
    assert steps==52380
    PACK.mkdir(exist_ok=True)
    np.save(PACK/"fit.npy",fit);np.save(PACK/"sample.npy",sampled);np.save(PACK/"query.npy",query)
    np.save(PACK/"stats.npy",st)
    # Both GPU trainings will read this finalized compact table index.
    used=data.used_emb(fit,KEY)
    info={"cutoff":CUTOFF,"latest_fit":int(tr.col("ts")[fit].max()),"latest_gap14_label_source":latest,
        "fit_feeds":len(fit),"rows":int(tr.M[fit].sum()),"diagnostic_feeds":len(query),"steps":steps,
        "mu":mu,"stats_shape":st.shape,"sample_feeds":len(sampled),"stats_sha":digest(st),
        "fit_sha":digest(fit),"sample_sha":digest(sampled),"query_sha":digest(query),"used_embeddings":len(used),
        "evaluation":"Entire official randomized val uses gap14 with pre-cutoff TRAIN labels and strictly earlier raw query facts. Historical diagnostic uses mixed natural exposure, lag5 columns and the stand's fixed 4096 feeds per date Sep17/18/19.",
        "recipe":"No f5 sensors, no learned random flag, no pretrained trunk. Both models receive constant rtok=1. Full fit-cohort label-weight mean; scaling over deterministic subsample of fit candidate rows only."}
    (PACK/"ready.json").write_text(json.dumps(info,indent=2));print(info,flush=True)


class TemporalFeeds(Feeds):
    def __init__(self,*args,query_only=False,**kwargs):
        super().__init__(*args,**kwargs);self.query_only=query_only

    def open(self):
        if self.S is not None:return self
        s=Split(self.split);self.S=s
        train=self.split=="train" and not self.query_only
        names=("c_emb","h_emb","c_cat","h_cat","h_et","h_es","user_emb","c_f")
        self.c={k:s.col(k) for k in names}
        self.c.update(tgt=s.col("c_target") if train else None,pos=s.col("c_pos") if train else None,
            rf=np.ones(s.n,bool),hour=(((s.col("ts").astype(np.int64)+10800)//3600)%24).astype(np.float32))
        if train:self.c["maxpos"]=np.load(data.ensure_maxpos(),mmap_mode="r")
        d=paths(self.split);keep=data.caus_keep()
        self.ca=[(np.load(d/f"{b}.npy",mmap_mode="r"),keep[b]) for b in BLOCKS];self.ca_sets=[self.ca]
        self.ca_ok=np.load(d/f"{BLOCKS[0]}_feeds.npy")
        self.ca_off=np.r_[0,np.where(self.ca_ok,s.M,0).cumsum(dtype=np.int64)[:-1]]
        return self

    def cpu_batch(self,fid,seed=0):
        self.open()
        if self.split=="train":
            t=self.S.col("ts")[fid]
            if self.query_only:
                if (t<CUTOFF).any() or (t.astype(np.int64)-5*86400>=CUTOFF).any(): raise ValueError("Query archive exceeds cutoff")
            elif (t>=CUTOFF).any() or not self.ca_ok[fid].all(): raise ValueError("Training rows exceed cutoff or archive")
        return super().cpu_batch(fid,seed)


def configure():
    required_environment()
    ready=json.loads((PACK/"ready.json").read_text())
    fit=np.load(PACK/"fit.npy")
    assert digest(fit)==ready["fit_sha"] and digest(np.load(PACK/"stats.npy"))==ready["stats_sha"]
    def select(name):
        if name!=KEY:raise ValueError("Unexpected temporal training selector "+name)
        return fit
    data.select_feeds=select;data.Feeds=TemporalFeeds;data.CAUS_STATS=str(PACK/"stats.npy")
    return ready


def recipe(tag):
    return f"--tag {tag} --feeds {KEY} --epochs 6 --bias 3 --aux 2 --arch v3 --simx 1 --ta 1 --caus 1 --rtok 1 --ta2 64 --ema .999 --eval_every 100000 --workers 5 --seed 21 --pred_test 0 --resume_auto 1".split()


def train(tag):
    import nn3_train,nn3_model
    ready=configure();args=recipe(tag);cfg=capture_args(args)
    assert not cfg["init"] and cfg["eval_every"]>ready["steps"] and cfg["seed"]==21
    mode=TAGS[tag]
    if mode=="weighted": nn3_model.rank_loss=loss_factory(ready["mu"],300)
    stamp={"objective":mode,"args":cfg,"cutoff":CUTOFF,"fit":ready["fit_sha"],"stats":ready["stats_sha"],"mu":ready["mu"]}
    path=PACK/f"{tag}.json"
    if path.exists() and json.loads(path.read_text())!=stamp:raise ValueError("Temporal config changed on restart")
    path.write_text(json.dumps(stamp,indent=2))
    sys.argv=[nn3_train.__file__,*args];nn3_train.main()


def diagnostic(tag):
    from nn3_train import predict
    from codex_embedding_repair import load_model
    r=configure();ids=np.load(PACK/"query.npy");assert digest(ids)==r["query_sha"]
    log=json.loads((W/f"nn_{tag}_log.json").read_text())
    assert log["final"]["step"]==r["steps"] and log["args"]==capture_args(recipe(tag))
    model,_=load_model(tag,W,"cuda");s=Split("train")
    used=[]
    for k,off in [("c_emb",s.c_off),("h_emb",s.h_off)]:
        row,_=selected_rows(off,ids);used.append(s.col(k)[row])
    used=np.unique(np.concatenate(used));table=Table("train",used=used[used>=0])
    pred=predict(model,TemporalFeeds("train",caus=1,query_only=True),table,ids,cells=18000,workers=3)
    assert np.isfinite(pred).all();np.save(PACK/f"{tag}_diagnostic.npy",pred)


def compare():
    r=json.loads((PACK/"ready.json").read_text())
    val,tr=Split("val"),Split("train");ids=np.load(PACK/"query.npy")
    report={"plan":r,"seed":21,"replication_limit":"One initialization in each arm, reused dates."}
    for label,ds,ix in [("official_gap14",val,np.arange(val.n)),("historical_mixed",tr,ids)]:
        scores=[]
        for tag in TAGS:
            log=json.loads((W/f"nn_{tag}_log.json").read_text())
            assert log["final"]["step"]==r["steps"] and log["args"]==capture_args(recipe(tag))
            p=np.load(W/f"nn_{tag}_val_last.npy" if ds is val else PACK/f"{tag}_diagnostic.npy")
            scores.append(p[:,0] if p.ndim==2 else p)
        report[label]=paired_report(ds,ix,*scores)
        print(label,report[label]["overall"],flush=True)
    (PACK/"comparison.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    action=sys.argv[1]
    if action=="prepare":prepare()
    elif action=="train":train(sys.argv[2])
    elif action=="predict":diagnostic(sys.argv[2])
    elif action=="compare":compare()
    else:raise ValueError(action)
