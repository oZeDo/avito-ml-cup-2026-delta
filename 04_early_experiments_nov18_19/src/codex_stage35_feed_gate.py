"""One Thursday-trained Ridge gate for the sealed cut15 pair and early staged CE ranker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from common import Split,ndcg_groups
from codex_quick_rank_screen import paired_delta

W=Path("C:/Users/xkito/avito_work")
WEIGHTS=np.array([0.,.25,.50])
RIDGE=.05
FEATURES=("log_m","log_h","log_sd_ce","log_sd_weighted","log_sd_staged","entropy_pair","entropy_staged",
          "pair_top_gap","staged_top_gap","pair_stage_correlation","distribution_tv","top5_overlap","base_disagreement")
QUERY="fe5a416a2e31fddde7815f86600df075d2ccaf8605e0526483b5a7d7e8b3ca29"
STAGED="774c482c7940b4f41ed73a97708793f0e77a883e5c42ff8e7ff6203799b3c06b"
BASE=("3b96f4b507b91adf3a025afa482a6cb8e4a70edf0f8ebd757562fdcd56890909",
      "544f769e33ba82712d018da625cd0733dd72cb063d99fba5b825e100ca3f1c5e")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def rows(starts,m):
    off=np.r_[0,m.cumsum(dtype=np.int64)]
    return np.repeat(starts-off[:-1],m)+np.arange(off[-1]),off


def z(x,off,m):
    x=x.astype(np.float64)
    v=x-np.repeat(np.add.reduceat(x,off[:-1])/m,m)
    sd=np.sqrt(np.add.reduceat(v*v,off[:-1])/m)
    return v/np.repeat(np.maximum(sd,1e-8),m),sd


@njit
def features(m,h,off,first,second,anchor,stage,sd):
    x=np.empty((len(m),13))
    for i,n in enumerate(m):
        a,b=off[i],off[i+1]
        u,v=anchor[a:b],stage[a:b]
        su,sv=np.sort(u),np.sort(v)
        p=np.exp(u-su[-1]);p/=p.sum()
        r=np.exp(v-sv[-1]);r/=r.sum()
        k=min(5,n)
        tu,tv=su[-k],sv[-k]
        # Divide the final top-k slot fractionally among tied scores.
        fu=(k-np.sum(u>tu))/np.sum(u==tu)
        fv=(k-np.sum(v>tv))/np.sum(v==tv)
        wu=(u>tu)*1.+(u==tu)*fu
        wv=(v>tv)*1.+(v==tv)*fv
        norm=np.log(max(n,2))
        x[i,0]=np.log1p(n);x[i,1]=np.log1p(h[i]);x[i,2:5]=np.log1p(sd[i])
        x[i,5]=-np.sum(p*np.log(p))/norm;x[i,6]=-np.sum(r*np.log(r))/norm
        x[i,7]=su[-1]-su[max(0,n-2)];x[i,8]=sv[-1]-sv[max(0,n-2)]
        den=np.sqrt(np.dot(u,u)*np.dot(v,v))
        x[i,9]=np.dot(u,v)/max(den,1e-8)
        x[i,10]=.5*np.abs(p-r).sum();x[i,11]=np.minimum(wu,wv).sum()/k
        x[i,12]=np.mean(np.abs(first[a:b]-second[a:b]))
    return x


def view(s,q,idx,packed,cols):
    f=q[idx];m=s.M[f].astype(np.int64)
    rr,off=rows(packed[idx],m)
    (a,sa),(b,sb),(c,sc)=[z(col[rr],off,m) for col in cols]
    anchor=(a+b)*.5
    x=features(m,s.H[f],off,a,b,anchor,c,np.column_stack((sa,sb,sc)))
    assert x.shape==(len(f),len(FEATURES)) and np.isfinite(x).all()
    yr,_=rows(s.c_off[f],m)
    y=s.col("c_target")[yr]
    def nd(w):
        return ndcg_groups(y,(1.-w)*anchor+w*c,off)
    return x,np.column_stack([nd(w) for w in WEIGHTS]),nd(.20)


def model(x,outcomes):
    mean=x.mean(0);scale=x.std(0).clip(1e-8)
    x=np.clip((x-mean)/scale,-4,4)
    origin=x.mean(0);x=x-origin
    gains=outcomes-outcomes[:,:1]
    prior=gains.mean(0)
    beta=np.linalg.solve(x.T@x+RIDGE*len(x)*np.eye(x.shape[1]),x.T@(gains-prior))
    def choose(test):
        t=np.clip((test-mean)/scale,-4,4)-origin
        return np.argmax(prior+t@beta,axis=1)
    return choose


def read(path):
    return json.loads(path.read_text())


def load(q):
    d=W/"codex_forward_stack_v1";sd=W/"codex_week13_early_stage_v1"
    md=read(d/"train.json");stage=read(sd/"staged_pred.json");parent=read(sd/"raw_done.json")
    ready=read(W/"codex_week13_training_v1"/"causal_ready.json")
    sp=read(sd/"staged_spec.json")
    assert parent["step"]==35000 and sp["init_sha"]==parent["checkpoint_sha"]
    assert sp["args"]["tag"]=="cx_week13_stage35k21" and ready["latest_fit_ts"]<sp["cutoff"]==1789246800
    assert stage["checkpoint_sha"]==read(sd/"staged_done.json")["checkpoint_sha"]=="59f01de227b718d18ec29a28eac2377f034e884ca0e96e97071f998f4c276099"
    assert md["source_models"]==["cx_tref_ce21","cx_tref_w21"] and md["source_fit_sha"]=="6a15728faf303b88fc7124c94bd9485c063cd6b1cda99cd191d3250183383258"
    assert md["ids_sha"]==stage["query_sha"]==digest(q)==QUERY
    assert np.array_equal(q,np.load(d/"supervised_feeds.npy")) and np.array_equal(q,np.load(sd/"staged_ids.npy"))
    table=np.load(d/"train.npy",mmap_mode="r")
    cols=[table[:,md["schema"].index(t+"_click")] for t in md["source_models"]]
    cols.append(np.load(sd/"staged_scores.npy",mmap_mode="r"))
    assert tuple(digest(a) for a in cols)==(*BASE,STAGED) and stage["score_sha"]==STAGED
    return cols


def cohorts(s):
    d=W/"codex_weekend_cut13_v1";plan=read(d/"plan.json")["selections"]
    q=np.load(d/"query_union.npy")
    assert digest(q)==QUERY and len(q)==76261 and int(s.M[q].sum())==7740291
    uid=s.col("user_id")[q].astype(np.int64);u=np.where(uid>0,uid,-1-s.col("feed_id")[q].astype(np.int64))
    ix=[]
    for day in ("thu","fri","sat"):
        ids=np.load(d/(day+"_rf.npy"))
        assert digest(ids)==plan[day+"_rf"]["index_sha256"]
        j=np.searchsorted(q,ids)
        assert np.array_equal(q[j],ids)
        ix.append(j)
    assert len(np.unique(np.concatenate(ix)))==sum(map(len,ix))==len(q)
    ix[0]=ix[0][~np.isin(u[ix[0]],u[np.r_[ix[1],ix[2]]])]
    assert not len(np.intersect1d(u[ix[0]],u[np.r_[ix[1],ix[2]]]))
    return q,u,ix


def passes(result):
    a,b=result["vs_thu_constant"],result["vs_20"]
    return a["delta"]>=.001 and a["ci95"][0]>0 and b["delta"]>0 and b["ci95"][0]>0


def test():
    m=np.array([1,3,6]);off=np.r_[0,m.cumsum()]
    a=np.array([1,2,2,1,0,1,1,1,2,3.]);b=-a.copy();c=b.copy();c[-1]=2
    def calc(p):
        (u,su),(v,sv),(w,sw)=[z(d[p],off,m) for d in (a,b,c)]
        return features(m,m,off,u,v,(u+v)/2,w,np.column_stack((su,sv,sw)))
    x=calc(np.arange(len(a)))
    np.testing.assert_allclose(x,calc(np.array([0,3,1,2,7,9,6,5,4,8])),atol=1e-12)
    assert np.isfinite(x).all() and x[0,11]==1
    t=np.linspace(-1,1,100)[:,None];y=np.column_stack([t[:,0]*0,t[:,0]*.1,t[:,0]*.2])
    assert list(model(t,y)(np.array([[-.8],[.8]])))==[0,2]
    m0=dict(delta=.001,ci95=[.0002,.002])
    assert passes(dict(vs_thu_constant=m0,vs_20=m0)) and not passes(dict(vs_thu_constant=m0,vs_20=dict(delta=.002,ci95=[-.001,.005])))
    q,_,ix=cohorts(Split("train"))
    print("PASS permutation, ties, singleton, Ridge direction, Friday gate, real three-day cohorts",len(q),list(map(len,ix)),flush=True)


def main():
    start=perf_counter()
    s=Split("train");q,u,(thu,fri,sat)=cohorts(s)
    cols=load(q);packed=np.r_[0,s.M[q].cumsum(dtype=np.int64)]
    x,nd,ref=view(s,q,thu,packed,cols)
    best=int(nd.mean(0).argmax())
    oracle=paired_delta(nd.max(1)-nd[:,best],u[thu])
    out=dict(features=FEATURES,ridge=RIDGE,weights=WEIGHTS.tolist(),thu_constant=float(WEIGHTS[best]),
             thu_means=nd.mean(0).tolist(),thu_fixed20=float(ref.mean()),thu_oracle=oracle,
             source_sha256=[*BASE,STAGED],query_sha=QUERY,script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             split_counts=[len(thu),len(fri),len(sat)],fri_sat_shared_users=len(np.intersect1d(u[fri],u[sat])),
             limits="Historical TRAIN; f3a-based exposure selection. All Thursday fit users excluded from Friday/Saturday. Friday and Saturday use their complete cohorts; only a few returning users overlap them. Earlier experiments inspected fixed-weight scores on these dates.")
    if oracle["delta"]<.001:
        out["decision"]="stop_thursday_oracle_below_requested_effect"
    else:
        choose=model(x,nd)
        def measure(idx):
            xx,d,f20=view(s,q,idx,packed,cols);choice=choose(xx);pred=d[np.arange(len(d)),choice]
            return dict(mean=float(pred.mean()),matched=float(d[:,best].mean()),fixed20=float(f20.mean()),
                        choice_counts=np.bincount(choice,minlength=len(WEIGHTS)).tolist(),
                        vs_thu_constant=paired_delta(pred-d[:,best],u[idx]),vs_20=paired_delta(pred-f20,u[idx]))
        out["friday"]=measure(fri)
        out["decision"]="stop_after_friday"
        if passes(out["friday"]):
            out["saturday"]=measure(sat)
            out["decision"]="replicated" if min(out["saturday"][k]["delta"] for k in ("vs_thu_constant","vs_20"))>0 else "unconfirmed_saturday"
    out["seconds"]=perf_counter()-start
    path=W/"codex_stage35_feed_gate.json";tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,indent=2));os.replace(tmp,path)
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--test",action="store_true")
    test() if p.parse_args().test else main()
