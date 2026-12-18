"""Read-only replay of the public submissions. No labels or uploads on TEST."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS","2")
import numpy as np
import polars as pl
from common import Split, ndcg_groups


ROOT = Path(__file__).resolve().parents[1]
W = Path(os.environ.get("W", "C:/Users/xkito/avito_work"))
SUB = ROOT / "submissions"
NAMES = {"v19b":"sub_v19b_ta2x8_stack40","v20a":"sub_v20a_two_families",
         "coverage":"sub_coverage_weighted_20261118","old8":"sub_v18b_ta2x8_nets"}
KEYS = ["feed_id","item_id"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def ranks(score, ds):
    # Lexsort is stable, hence within a true tie the native candidate order is retained.
    order = np.lexsort((-score, ds.feed_of_row()))
    answer = np.empty(len(score),np.int32)
    answer[order] = np.arange(len(score)) - np.repeat(ds.c_off[:-1],ds.M)
    return answer


def agreement(a,b,ds,mask=None):
    mask = np.ones(ds.n,bool) if mask is None else mask
    feed = ds.feed_of_row()
    rowmask = mask[feed]
    same = a==b
    same_feed = np.logical_and.reduceat(same,ds.c_off[:-1])
    recovered = np.add.reduceat(((a<10)&(b<10)).astype(np.int32),ds.c_off[:-1])
    diff2 = np.add.reduceat(np.square(a.astype(np.float64)-b),ds.c_off[:-1])
    m = ds.M.astype(np.float64)
    rho = np.ones(ds.n)
    np.divide(6*diff2,m*(m*m-1),out=rho,where=m>1)
    rho = np.where(m>1,1-rho,1.)
    return {"feeds":int(mask.sum()),"rows":int(rowmask.sum()),
            "different_rank_positions":int((~same & rowmask).sum()),
            "feeds_with_different_stable_order":int((~same_feed & mask).sum()),
            "same_first":int(np.count_nonzero((a==0)&(b==0)&rowmask)),
            "same_top10_set":int(np.count_nonzero((recovered==np.minimum(ds.M,10))&mask)),
            "mean_top10_overlap_fraction":float((recovered/np.minimum(ds.M,10))[mask].mean()),
            "mean_feed_spearman_with_native_tiebreak":float(rho[mask].mean())}


def difference(a,b,ds,mask=None):
    if mask is None: mask = np.ones(ds.n,bool)
    rowmask = mask[ds.feed_of_row()]
    out = agreement(ranks(a,ds),ranks(b,ds),ds,mask)
    delta=a.astype(np.float64)-b
    out.update(equal_float32_rows=int(np.count_nonzero((a==b)&rowmask)),
               max_abs_score_error=float(np.max(np.abs(delta)[rowmask])))
    return out


def tie_bound(score,ds,early):
    # For l equal scores, m positives: maximum DCG difference places all m at the
    # top versus the bottom of that run. Its maximum over m is at floor(l/2).
    # Sum over runs; IDCG>=1 makes the result a label-free upper bound on NDCG.
    f=ds.feed_of_row()
    order=np.lexsort((-score,f))
    s=score[order]; g=f[order]
    linked=(s[1:]==s[:-1]) & (g[1:]==g[:-1])
    beg=np.flatnonzero(linked & ~np.r_[False,linked[:-1]])
    end=np.flatnonzero(linked & ~np.r_[linked[1:],False])+2
    discount=1/np.log2(np.arange(ds.M.max())+2)
    upper=np.zeros(ds.n)
    for lo,hi in zip(beg,end):
        k=(hi-lo)//2
        group=g[lo]; pos=lo-ds.c_off[group]
        upper[group]+=discount[pos:pos+k].sum()-discount[pos+hi-lo-k:pos+hi-lo].sum()
    return {"first30_upper_bound_mean_ndcg":float(upper[early].mean()),
            "all_upper_bound_mean_ndcg":float(upper.mean()),"first30_tied_feeds":int(np.count_nonzero(upper[early])),
            "method":"Sum over tied runs of the DCG difference between the two extreme placements of floor(length/2) positives. IDCG is at least one."}


def key64(f,i):
    return (f.astype(np.uint32).astype(np.uint64)<<32) | i.astype(np.uint32).astype(np.uint64)


def setup():
    ds = Split("test")
    sample = pl.read_parquet(ROOT/"competition/competition/sample_submission.parquet")
    sf,si=(sample[k].to_numpy() for k in KEYS)
    f=ds.col("feed_id")[ds.feed_of_row()]
    native=key64(f,ds.col("c_item"))
    sk=key64(sf,si)
    ix=np.argsort(native,kind="stable")
    permutation=ix[np.searchsorted(native[ix],sk)]
    assert np.array_equal(native[permutation],sk) and np.unique(sk).size==len(sk)==len(native)
    return ds,sample,permutation


def load_file(name,sample,permutation):
    p=SUB/(NAMES[name]+".parquet")
    table=pl.read_parquet(p)
    assert table.schema==sample.schema and table.select(KEYS).equals(sample.select(KEYS))
    assert table.null_count().row(0)==(0,0,0)
    score=np.empty(len(permutation),np.float32)
    score[permutation]=table["score"].to_numpy()
    assert np.isfinite(score).all()
    return score,{"sha256":sha(p),"keys_identical_in_sample_order":True,"schema":str(table.schema)}


def manifest(name):
    return ast.literal_eval((SUB/(NAMES[name]+".txt")).read_text().splitlines()[0].removeprefix("members: "))


def pred_path(tag,split):
    return W/(f"nn_{tag[3:]}_{split}.npy" if tag.startswith("nn:") else f"pred_{tag}_{split}.npy")


def scaled(raw,ds):
    raw=np.asarray(raw,dtype=np.float64)
    f=ds.feed_of_row()
    mu=np.add.reduceat(raw,ds.c_off[:-1])/ds.M
    centered=raw-mu[f]
    sd=np.sqrt(np.add.reduceat(centered*centered,ds.c_off[:-1])/ds.M)
    return centered/(sd[f]+1e-9)


def original(name,ds):
    recipe=manifest(name)
    out=np.zeros(ds.c_off[-1],np.float64)
    for tag,weight in recipe:
        src=np.load(pred_path(tag,ds.name),mmap_mode="r")
        v=src[:,0] if src.ndim==2 else src
        assert len(v)==len(out) and np.isfinite(v).all()
        out+=weight*scaled(v,ds)
    return out/sum(w for _,w in recipe)


def rule(ds):
    names=json.loads((W/"x_fut_names.json").read_text())
    src=np.load(W/f"x_fut_{ds.name}.npy",mmap_mode="r")
    views=src[:,[names.index("fut_h"+str(i)) for i in range(7)]].sum(1)
    up=np.flatnonzero(views>0)
    down=np.flatnonzero((src[:,names.index("fut_cand")]>0)&(views<=0))
    return up,down,1+np.minimum(views[up],50)/50


def cast_post(score,ds,parsed):
    up,down,factor=parsed
    hi=np.maximum.reduceat(score,ds.c_off[:-1])
    lo=np.minimum.reduceat(score,ds.c_off[:-1])
    span=hi-lo+1e-6
    f=ds.feed_of_row()
    out=score.copy()
    out[up]=hi[f[up]]+span[f[up]]*factor
    out[down]=lo[f[down]]-span[f[down]]
    eps=np.random.default_rng(0).random(len(out))*1e-5
    return (out.astype(np.float32).astype(np.float64)+eps).astype(np.float32)


def raw_v19b():
    ds,sample,perm=setup()
    actual,info=load_file("v19b",sample,perm)
    direct=cast_post(original("v19b",ds),ds,rule(ds))
    result={"parquet":info,"direct_raw":difference(direct,actual,ds),
            "raw_sha256":{tag:sha(pred_path(tag,"test")) for tag,w in manifest("v19b")}}
    print(json.dumps(result,indent=2))


def raw_coverage():
    ds,sample,perm=setup()
    sources=W if (W/"codex_cohort_families_v1.npz").exists() else W/"baseline_exports_20261117"
    with np.load(sources/"codex_cohort_families_v1.npz") as base, np.load(sources/"codex_fullcoverage_pair_v1.npz") as ext:
        meta=json.loads(base["manifest_utf8"].tobytes()); weights={"recipe35":.20,"std22":.10,"weighted2":.15,"stack2":.40,"full2":.15}
        groups=dict(meta["groups"],full2=["cx_j2full21","cx_j2full22"])
        checksums={k:v["sha256"] for k,v in meta["sources"].items()}
        checksums.update(json.loads(str(ext["source_json"])))
        matrix=base["Ltest"]; score=np.zeros(len(perm),np.float64)
        report={"source_hashes_checked":[],"family_matches_archived":{}}
        for group,weight in weights.items():
            family=np.zeros(len(perm),np.float64)
            for tag in groups[group]:
                path=pred_path(tag if group=="stack2" else "nn:"+tag+"L","test")
                raw=np.load(path,mmap_mode="r")
                assert sha(path)==checksums[path.name],path.name
                report["source_hashes_checked"].append(path.name)
                family+=scaled(raw[:,0] if raw.ndim==2 else raw,ds)
            family/=len(groups[group])
            ref=ext["Ltest"] if group=="full2" else matrix[meta["order"].index(group)]
            if group!="full2": family=family.astype(np.float32)
            report["family_matches_archived"][group]=bool(np.array_equal(family,ref))
            score+=weight*family.astype(np.float64)
    actual,info=load_file("coverage",sample,perm)
    report["parquet"]=info
    report["direct_raw"]=difference(cast_post(score,ds,rule(ds)),actual,ds)
    print(json.dumps(report,indent=2))


def raw_split(ds):
    import pyarrow.parquet as pq
    files=sorted((ROOT/"competition/competition"/ds.name/"impressions").glob("*.parquet"))
    start=0
    cols={"item_id":"c_item","category_id":"c_cat","item_id__embedding_idx":"c_emb",
          "history__item_id":"h_item","history__category_id":"h_cat",
          "history__event_type":"h_et","history__event_source":"h_es",
          "history__item_id__embedding_idx":"h_emb","user_embedding":"user_emb"}
    for file in files:
        t=pq.read_table(file,use_threads=False)
        stop=start+len(t)
        for col,key in [("feed_id","feed_id"),("timestamp","ts"),("user_id","user_id")]:
            assert np.array_equal(t[col].to_numpy(),ds.col(key)[start:stop])
        for k,key in cols.items():
            vec=t[k].combine_chunks()
            if key=="user_emb":
                assert np.all(np.diff(vec.offsets)==128)
                a=ds.col(key)[start:stop].reshape(-1)
            else:
                off=ds.c_off if key.startswith("c_") else ds.h_off
                assert np.array_equal(np.diff(vec.offsets),np.diff(off[start:stop+1]))
                a=ds.col(key)[off[start]:off[stop]]
            assert np.array_equal(a,vec.flatten().to_numpy(zero_copy_only=False)),(k,file)
        for j in range(5):
            vec=t["f"+str(j+1)].combine_chunks()
            a=ds.col("c_f")[ds.c_off[start]:ds.c_off[stop],j]
            assert np.array_equal(np.diff(vec.offsets),ds.M[start:stop])
            assert np.array_equal(a,vec.flatten().to_numpy(zero_copy_only=False),equal_nan=True)
        start=stop
    assert start==ds.n
    return {"raw_parquet_parts":len(files),"all_input_columns_match_flat_cache":True}


def folds(ds):
    ids=ds.col("user_id"); known=ids>0
    out=[]
    for seed in range(4):
        assigned=np.random.default_rng(100+seed).integers(0,5,ds.n)
        shared=np.zeros(ds.n,bool)
        for k in range(5):
            ix=(assigned==k)&known
            shared[ix]=np.isin(ids[ix],ids[(assigned!=k)&known])
        out.append({"seed":seed,"known_feeds":int(known.sum()),"held_feeds_also_having_user_in_fit":int(shared.sum()),
                    "distinct_shared_users":int(np.unique(ids[shared]).size)})
    return {"validation_fold_assignment":"Random feed for each of 4 seeds; each validation row receives 4 held-fold predictions. TEST averages 20 models across 4x5. Both components use a global 2-parameter calibration on VAL and choose a common tree count per seed using VAL folds.",
            "test_available_local_sbl6_model_files":len(list(W.glob("gpm_sbl6_*.cbm"))),
            "test_available_local_rjl4_model_files":len(list(W.glob("gjm_rjl4_*.cbm"))),
            "val_known_feed_overlap":out}


def checkpoint_probe():
    import torch
    os.environ["AVITO_CAUS"]=str(ROOT/"cache_causal")
    os.environ["CAUS_EXTRA"]="f5r"
    from nn3_data import Feeds,Table
    from codex_embedding_repair import load_model
    torch.set_num_threads(2)
    report={}
    for split in ("val","test"):
        reader=Feeds(split,256,caus=1).open()
        ds=reader.S
        feeds=np.sort(np.argsort(ds.col("ts"),kind="stable")[np.linspace(0,ds.n-1,32,dtype=int)])
        rows=np.concatenate([np.arange(ds.c_off[i],ds.c_off[i+1]) for i in feeds])
        inputs=[]
        for subset in np.array_split(feeds,8):
            batch=reader.cpu_batch(subset)
            assert np.array_equal(batch["rows"].numpy(),np.concatenate([np.arange(ds.c_off[i],ds.c_off[i+1]) for i in subset]))
            indices=np.unique(np.r_[batch["ce"].numpy().ravel(),batch["he"].numpy().ravel()])
            indices=indices[indices>=0]
            table=Table.__new__(Table); table.remap=None
            table.E=torch.from_numpy(np.array(ds.emb()[indices]))
            for name in ("ce","he"):
                ix=batch[name].numpy()
                batch[name]=torch.from_numpy(np.where(ix>=0,np.searchsorted(indices,ix),-1))
            inputs.append(table.to_gpu(batch,"cpu"))
        for tag in ("s5_g2e","s5_g8d"):
            model,_=load_model(tag,W,"cpu")
            with torch.inference_mode():
                score=np.concatenate([model(g)[0][g["cm"]].numpy() for g in inputs])
            ref=np.load(pred_path("nn:"+tag+"L",split),mmap_mode="r")[rows,0]
            lens=ds.M[feeds]
            off=np.r_[0,np.cumsum(lens)]
            rho=[]
            for lo,hi in zip(off[:-1],off[1:]):
                if hi-lo>1: rho.append(np.corrcoef(score[lo:hi],ref[lo:hi])[0,1])
            report[split+"/"+tag]={"n_feeds":len(feeds),"n_rows":len(ref),"pearson_click_logit":float(np.corrcoef(ref,score)[0,1]),
                                  "mean_within_feed_pearson":float(np.mean(rho)),
                                  "rmse_difference_cpu_fp32_vs_archived_cuda_bfloat16":float(np.mean((ref-score)**2)**.5)}
    out=W/"codex_three_parquet_forensics_v1"
    out.mkdir(exist_ok=True)
    (out/"checkpoint_probe.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report),flush=True)


def full():
    ds,sample,perm=setup()
    parsed=rule(ds)
    fr=ds.feed_of_row()
    tss=np.asarray(ds.col("ts"))
    time_order=np.argsort(tss,kind="stable")
    early=np.zeros(ds.n,bool)
    early[time_order[:int(.3*ds.n)]]=True
    touched=np.zeros(ds.n,bool)
    touched[fr[np.r_[parsed[0],parsed[1]]]]=True
    report={"native_test_raw_check":raw_split(ds),
            "public_scores_supplied_by_owner":{"v19b":.394879650926463,"v20a":.39456233291396325,"coverage":.3945531176},
            "mapping":{"sample_native_rows_different":int(np.count_nonzero(perm!=np.arange(len(perm)))),
                       "sample_sha256":sha(ROOT/"competition/competition/sample_submission.parquet")},
            "era":{"split":"documented approximate first 30% of feeds by timestamp; exact leaderboard membership unavailable",
                   "early":int(early.sum()),"late":int((~early).sum()),"last_early_timestamp":int(tss[early].max()),
                   "first_late_timestamp":int(tss[~early].min()),"boundary_tied_across":bool(tss[early].max()==tss[~early].min()),
                   "native_first30_membership_differs":int(np.count_nonzero(early!=(np.arange(ds.n)<early.sum())))},
            "postprocess":{"rows_up":len(parsed[0]),"rows_down":len(parsed[1]),"feeds":int(touched.sum()),
                           "early_feeds":int((touched&early).sum()),"late_feeds":int((touched&~early).sum())},
            "files":{},"golden":{},"pairwise":{}}
    rows={}; rs={}
    for name in ("v19b","v20a","coverage"):
        s,meta=load_file(name,sample,perm)
        rows[name]=s
        rs[name]=ranks(s,ds)
        ordered=np.lexsort((-s,fr)); ssorted,gsort=s[ordered],fr[ordered]
        ties=(ssorted[:-1]==ssorted[1:])&(gsort[:-1]==gsort[1:])
        meta["tied_rows_beyond_first"]=int(ties.sum())
        meta["tied_feeds"]=int(np.unique(gsort[:-1][ties]).size)
        meta["tie_sensitivity"]=tie_bound(s,ds,early)
        report["files"][name]=meta
    for a,b in [("coverage","v19b"),("coverage","v20a"),("v20a","v19b")]:
        out={"equal_float32_rows":int(np.count_nonzero(rows[a]==rows[b]))}
        for name,mask in [("all",np.ones(ds.n,bool)),("chronological_first30",early),("chronological_last70",~early),
                          ("postprocessed",touched),("no_postprocess",~touched)]:
            out[name]=agreement(rs[a],rs[b],ds,mask)
        report["pairwise"][a+"_vs_"+b]=out
    directory=W/"baseline_exports_20261117"
    manifest_cov=json.loads((SUB/(NAMES["coverage"]+".manifest.json")).read_text())
    archive_names=list(manifest_cov["archives"])
    assert all(sha(directory/k)==v for k,v in manifest_cov["archives"].items())
    assert report["files"]["coverage"]["sha256"]==manifest_cov["sha256"]
    with np.load(directory/"codex_cohort_families_v1.npz") as base, np.load(directory/"codex_fullcoverage_pair_v1.npz") as extra:
        am=json.loads(base["manifest_utf8"].tobytes())
        assert np.array_equal(perm,base["test_native_index_for_sample_row"])
        assert np.array_equal(base["test_rule_up_rows"],parsed[0]) and np.array_equal(base["test_rule_down_rows"],parsed[1])
        assert np.array_equal(base["test_rule_up_factor"],parsed[2])
        assert np.array_equal(base["test_item_ids"],ds.col("c_item")) and np.array_equal(base["test_feed_ids"],ds.col("feed_id"))
        assert np.array_equal(base["test_offsets"],ds.c_off)
        assert str(extra["test_keys_sha"])==am["row_keys"]["test"]
        matrix=base["Ltest"]
        names=am["order"]
        score=np.zeros(len(perm),np.float64)
        for tag,w in manifest_cov["weights"].items():
            if tag!="full2": score+=w*matrix[names.index(tag)].astype(np.float64)
        score+=manifest_cov["weights"]["full2"]*extra["Ltest"].astype(np.float64)
        report["golden"]["coverage"]=difference(cast_post(score,ds,parsed),rows["coverage"],ds)
        raw_hashes={k:sha(W/k) for k in am["sources"] if k.endswith("_test.npy") and (W/k).is_file()}
        assert all(v==am["sources"][k]["sha256"] for k,v in raw_hashes.items())
        report["coverage_sources"]={"archive_sha256":manifest_cov["archives"],
            "local_raw_test_files_with_matching_source_sha256":sorted(raw_hashes),"groups":am["groups"],
            "extra_raw_source_hashes":json.loads(str(extra["source_json"]))}
        for tag,srcs in [("stack2",["sbl6","rjl4"]),("j2abc",["nn:j2aL","nn:j2bL","nn:j2cL"])]:
            family=np.zeros(len(perm),np.float64)
            for member in srcs:
                raw=np.load(pred_path(member,"test"),mmap_mode="r")
                family+=scaled(raw[:,0] if raw.ndim==2 else raw,ds)
            family=(family/len(srcs)).astype(np.float32)
            assert np.array_equal(matrix[names.index(tag)],family)
            report["coverage_sources"][tag+"_direct_raw_matches_archive"]=True
    direct=original("v20a",ds)
    report["golden"]["v20a"]=difference(cast_post(direct,ds,parsed),rows["v20a"],ds)
    report["v20a_total_declared_weight"]=sum(w for _,w in manifest("v20a"))
    report["manifests"]={name:manifest(name) for name in ("v19b","v20a")}
    server=ROOT/"server_results/codex_three_v19b_direct_20261118.json"
    if server.exists():
        obj=json.loads(server.read_text(encoding="utf-8-sig"))
        assert obj["parquet"]["sha256"]==report["files"]["v19b"]["sha256"]
        assert all(sha(pred_path(tag,"test"))==h for tag,h in obj["raw_sha256"].items() if pred_path(tag,"test").exists())
        report["golden"]["v19b"]=obj["direct_raw"]
        report["golden"]["v19b_source_json_sha256"]=sha(server)
    else:
        report["golden"]["v19b"]={"status":"server confirmed 2,904,806/2,904,806 exact; raw receipt pending"}
    complete=ROOT/"server_results/codex_three_coverage_direct_20261118.json"
    if complete.exists():
        obj=json.loads(complete.read_text(encoding="utf-8-sig"))
        assert obj["parquet"]["sha256"]==report["files"]["coverage"]["sha256"]
        assert all(obj["family_matches_archived"].values()) and len(set(obj["source_hashes_checked"]))==63
        report["golden"]["coverage_direct_from_all_63"]=obj["direct_raw"]
        report["golden"]["coverage_source_json_sha256"]=sha(complete)
    old,oldmeta=load_file("old8",sample,perm)
    eps=np.random.default_rng(0).random(len(old))*1e-5
    old8=old.astype(np.float64)-eps
    raw_stack=sum(scaled(np.load(pred_path(k,"test"),mmap_mode="r"),ds) for k in ("sbl6","rjl4"))
    reconstructed=( (.6*old8+.2*raw_stack).astype(np.float32).astype(np.float64)+eps ).astype(np.float32)
    report["golden"]["v19b_via_old8_parquet_on_non_rule_feeds"]=difference(reconstructed,rows["v19b"],ds,~touched)
    v=Split("val")
    clean=np.load(W/"x_fut_val.npy",mmap_mode="r")[v.c_off[:-1],0]<=0
    report["validation_replay"]={}
    for name in ("v19b","v20a"):
        p=original(name,v)
        nd=ndcg_groups(v.col("c_target"),p,v.c_off)
        report["validation_replay"][name]={"raw":float(nd.mean()),"clean":float(nd[clean].mean())}
    report["stack_validation_test_difference"]=folds(v)
    boundary=tss[early].max()
    report["era"].update(total_at_boundary=int(np.count_nonzero(tss==boundary)),
                         allocated_early_at_boundary=int(np.count_nonzero((tss==boundary)&early)))
    out=W/"codex_three_parquet_forensics_v1"
    out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(out/"report.json",flush=True)
    print({k:(v.get("max_abs_score_error"),v.get("different_rank_positions")) for k,v in report["golden"].items() if isinstance(v,dict)},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw-v19b",action="store_true")
    cli.add_argument("--raw-coverage",action="store_true")
    cli.add_argument("--checkpoint-probe",action="store_true")
    options=cli.parse_args()
    if options.raw_v19b: raw_v19b()
    elif options.raw_coverage: raw_coverage()
    elif options.checkpoint_probe: checkpoint_probe()
    else: full()
