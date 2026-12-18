"""Prepare a Saturday calendar/age replay without accessing a query outcome."""
import argparse
import hashlib
import json
import os
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from common import Split
from codex_semantic_groups import offsets, row_indices

WORK=Path("C:/Users/xkito/avito_work")
ROOT=Path("E:/avito/cache_causal")
CUT=1789246800  # 13 September, 00:00 Moscow
BLOCKS=("uk_c","oc_c","fs_c","tm_c")
DROP={"lab_stale_d","tm_vt_n","tm_vt_n1d","tm_vt_n3d","tm_hvt_n","up_dt_any_h","up_it_dt_h",
      "emb_missing","u_norm","fd_M","u_H","oc_hlen","tm_c_last_h","tm_h_last_h"}
DAY=86400


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def day_hour(s):
    t=s.col("ts").astype(np.int64)+10800
    return t//DAY-20702, (t//3600)%24


def load_blocks(d,s,expected_idx,lag,compact=True):
    keep=[]; names=[]; arrays=[]; ms=None
    for bl in BLOCKS:
        meta=json.loads((d/f"{bl}_meta.json").read_text())
        assert meta["idx"]==expected_idx and meta["train_lag_days"]==lag
        if compact is not None:
            assert meta["compact"]==compact
        cols=json.loads((d/f"{bl}_names.json").read_text())
        ix=np.array([i for i,n in enumerate(cols) if n not in DROP])
        keep.append(ix);names.extend([cols[i] for i in ix])
        mm=np.load(d/f"{bl}_feeds.npy",mmap_mode="r")
        assert mm.dtype==bool and len(mm)==s.n
        if ms is not None:
            assert np.array_equal(ms,mm)
        ms=mm
        a=np.load(d/f"{bl}.npy",mmap_mode="r")
        stored_rows=int(s.M[mm].sum()) if meta["compact"] else int(s.c_off[-1])
        assert a.shape==(stored_rows,len(cols)) and a.dtype==np.float16
        arrays.append(a)
    assert list(map(len,keep))==[36,27,46,8]
    return arrays,keep,names,ms


def templates(s,d,empty,fit):
    blocks,keep,names,mask=load_blocks(d,s,"full",5)
    comp=offsets(np.where(mask,s.M,0))
    uid=s.col("user_id");day,_=day_hour(s);rng=np.random.default_rng(131919)
    rows=[]
    for di in np.unique(day[empty]):
        for known in (False,True):
            avail=np.flatnonzero(mask & empty & (day==di) & ((uid>0)==known))
            if len(avail):
                rows.extend(rng.choice(avail,min(256,len(avail)),replace=False))
    take=np.sort(rows)
    idx=row_indices(comp,take,s.M[take])
    key=np.repeat(uid[take]>0,s.M[take]).astype(np.int8)
    ways=[]
    for a,ix in zip(blocks,keep):
        v=a[idx[:,None],ix].copy()
        forms=np.stack([v[np.flatnonzero(key==i)[0]] for i in (0,1)])
        for i in (0,1):
            assert np.array_equal(v[key==i],np.broadcast_to(forms[i],v[key==i].shape),equal_nan=True)
        ways.append(forms)
    raw=np.concatenate(ways,axis=1)
    diff=~((raw[0]==raw[1]) | (np.isnan(raw[0]) & np.isnan(raw[1])))
    assert np.array(names)[diff].tolist()==["u_known"]
    cov={"sampled_feeds":len(take),"sampled_candidate_rows":len(idx),"archive_missing_fit":int((fit&~mask).sum()),
         "all_early_missing_fit_synthesizable":int((fit&~mask&empty).sum()),
         "nonempty_missing_fit_need_all5":int((fit&~mask&~empty).sum()),"keep_columns":names,
         "template":"raw float16 pre-transform. Choose row int(user_id>0), broadcast to candidates only if query timestamp minus five days <= min(TRAIN timestamp)."}
    return raw,cov,mask


def sample(s,ids):
    cats=np.zeros(64)
    count=np.zeros(64,dtype=np.int64)
    for k in range(0,len(ids),1024):
        q=ids[k:k+1024]
        m=s.M[q]
        v=s.col("c_cat")[row_indices(s.c_off,q,m)]
        count+=np.bincount(v,minlength=64)
        cats+=np.bincount(v,weights=np.repeat(1./m,m),minlength=64)
    cats/=len(ids)
    _,hr=day_hour(s);m=s.M[ids];h=s.H[ids]
    uid=s.col("user_id")[ids]
    return {"feeds":len(ids),"rows":int(m.sum()),"unique_known_users":len(np.unique(uid[uid>0])),
            "anon_feeds":int((uid==0).sum()),"night_00_06":int((hr[ids]<6).sum()),
            "M_q10_q50_q90":np.quantile(m,[.1,.5,.9]).tolist(),"H_q10_q50_q90":np.quantile(h,[.1,.5,.9]).tolist(),
            "M_ge100":float((m>=100).mean()),"H_eq256":float((h==256).mean()),"H_le64":float((h<=64).mean()),
            "M_hist":(np.bincount(m,minlength=301)/len(m)).tolist(),"H_hist":(np.bincount(h,minlength=257)/len(h)).tolist(),
            "cat_feed_fraction":cats.tolist(),"cat_row_fraction":(count/count.sum()).tolist()}


def compare_domain(a,b):
    def arr(k): return np.asarray(a[k]),np.asarray(b[k])
    def tv(k):
        l,r=arr(k);return float(np.abs(l-r).sum()*.5)
    def ks(k):
        l,r=arr(k);return float(np.max(np.abs(l.cumsum()-r.cumsum())))
    ca,cb=arr("cat_feed_fraction");top=np.argsort(-np.abs(ca-cb))[:3]
    return {"M_KS":ks("M_hist"),"H_KS":ks("H_hist"),"category_TV_feed_equal":tv("cat_feed_fraction"),
            "category_TV_row_equal":tv("cat_row_fraction"),"largest_category_delta_ids":top.tolist(),
            "largest_category_delta":np.round((ca-cb)[top],5).tolist()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=WORK/"codex_weekend_cut13_v1")
    ap.add_argument("--fit-cache",type=Path,default=ROOT/"train_lag5")
    ap.add_argument("--exact-query-cache",type=Path)
    ap.add_argument("--exact-val-cache",type=Path,help="Optional companion official VAL blocks from the identical truncated TRAIN index")
    ap.add_argument("--index",type=Path)
    ap.add_argument("--lag8-query-cache",type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    s=Split("train");d,hr=day_hour(s);t=s.col("ts").astype(np.int64)
    rnd=np.load(WORK/"train_rand_feeds.npy");s1=np.zeros(s.n,bool);s1[np.load(WORK/"train_s1_feeds.npy")]=True
    fit=t<CUT;empty=(t-5*DAY<=t.min()) & fit;has_past=(~empty)&fit
    all5=(d>=5)|s1
    arr={"fit_base":np.flatnonzero(fit),"fit_causal_historical":np.flatnonzero(fit&all5),
         "fit_exact_empty":np.flatnonzero(empty),"fit_nonempty":np.flatnonzero(has_past),
         "query_union":np.flatnonzero(rnd&np.isin(d,[11,12,13]))}
    q=arr["query_union"]; assert not np.any(fit[q])
    for dd,tag in [(11,"thu"),(12,"fri"),(13,"sat")]:
        for k,m in (("rf",rnd),("s1",rnd&s1),("nons1",rnd&~s1),("s1_night",rnd&s1&(hr<6))):
            arr[f"{tag}_{k}"]=np.flatnonzero((d==dd)&m)
    raw,cov,mask=templates(s,args.fit_cache,empty,fit)
    arr["empty117_by_user_known"]=raw
    arr["missing_nonempty_from_fit_cache"]=np.flatnonzero(has_past&~mask)
    for name,v in arr.items(): np.save(args.out/f"{name}.npy",v)
    stat={name:{"feeds":len(v),"candidate_rows":int(s.M[v].sum()),"index_sha256":digest(v)}
          for name,v in arr.items() if name!="empty117_by_user_known"}
    val,test=Split("val"),Split("test");vd,_=day_hour(val);td,_=day_hour(test)
    group={"train_sat_s1":(s,arr["sat_s1"]),"train_sat_rf":(s,arr["sat_rf"]),
           "train_thu_s1":(s,arr["thu_s1"]),"train_fri_s1":(s,arr["fri_s1"]),
           "train_sat12_s1":(s,np.flatnonzero((d==6)&rnd&s1)),
           "train_sun13_s1":(s,np.flatnonzero((d==7)&rnd&s1)),
           "val":(val,np.arange(val.n)),"test":(test,np.arange(test.n)),"test_sat":(test,np.flatnonzero(td==20))}
    dom={k:sample(ds,idx) for k,(ds,idx) in group.items()}
    rel={k+"_vs_"+target:compare_domain(dom[k],dom[target]) for k in ("train_sat_s1","train_sat_rf","val")
         for target in ("test_sat","test")}
    check={}
    if args.exact_query_cache or args.exact_val_cache or args.index:
        assert args.index
        meta=json.loads((args.index/"meta.json").read_text());assert set(meta["splits"])=={"train"} and meta["end_ts"]==CUT
        gf=np.load(args.index/"s_gf.npy",mmap_mode="r");ts=np.load(args.index/"s_ts.npy",mmap_mode="r")
        assert np.array_equal(np.sort(gf),arr["fit_base"]) and np.array_equal(ts,t[gf]) and ts.max()<CUT
        idx_name=args.index.name.removeprefix("_idx_")
        if args.exact_query_cache:
            _,_,qn,qm=load_blocks(args.exact_query_cache,s,idx_name,0)
            assert np.array_equal(np.flatnonzero(qm),q) and qn==cov["keep_columns"]
            check["exact"]={"max_source_ts":int(ts.max()),"query_rows":int(s.M[q].sum())}
        if args.exact_val_cache:
            _,_,vn,vm=load_blocks(args.exact_val_cache,val,idx_name,0,compact=None)
            assert vm.all() and vn==cov["keep_columns"]
            check["exact_val"]={"max_source_ts":int(ts.max()),"query_rows":int(val.c_off[-1])}
    if args.lag8_query_cache:
        _,_,_,qm=load_blocks(args.lag8_query_cache,s,"full",8)
        assert qm[q].all() and (t[q]-8*DAY<CUT).all()
        check["lag8_safe_secondary"]={"range_exclusive_source_before":[int((t[q]-8*DAY).min()),int((t[q]-8*DAY).max())]}
    audit={"cutoff_exclusive":CUT,"actual_first_train_ts":int(t.min()),"max_fit_ts":int(t[fit].max()),
           "min_primary_query_ts":int(t[arr['sat_s1']].min()),"max_primary_query_ts":int(t[arr['sat_s1']].max()),
           "raw_template_sha256":digest(raw),"selections":stat,"cached":cov,"verified_query_sources":check,
           "early_rows_nonempty_source_support":{"total_fit":int(fit.sum()),"positive_history_fit":int(has_past.sum()),
           "min_gt_zero_distinct_archive_days":float((t[has_past]-5*DAY-t.min()).min()/DAY),
           "max_archive_days_at_training":float((t[has_past]-5*DAY-t.min()).max()/DAY)},
           "calendar":{"train_feeds":{str(k):int((d==k).sum()) for k in np.unique(d)},
           "val_feeds":{str(k):int((vd==k).sum()) for k in np.unique(vd)},"test_feeds":{str(k):int((td==k).sum()) for k in np.unique(td)}},
           "domain":dom,"domain_comparison":rel,"note":"M/H are feed-level, category is candidate composition. Metadata only, no labels or public scores used."}
    (args.out/"plan.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps({"fit":cov|{"keep_columns":117},"sizes":{k:v["feeds"] for k,v in stat.items()},"domain":rel},indent=2),flush=True)


if __name__=="__main__": main()
