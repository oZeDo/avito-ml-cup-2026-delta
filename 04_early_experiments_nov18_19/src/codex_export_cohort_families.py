"""Export six already-normalized member families; verify or build candidates offline.

  python server/codex_export_cohort_families.py export --out FILE.npz
  python server/codex_export_cohort_families.py verify FILE.npz
  python server/codex_export_cohort_families.py submission FILE.npz OUT.parquet --recipe complete
  python server/codex_export_cohort_families.py submission FILE.npz OUT.parquet --weights .3,0,.15,.075,.075,.4
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import codex_complete_cohort_blend as cohort
from common import Split,ndcg_groups
from codex_evaluate_frozen import zs,boot

ORDER=("recipe35","j2abc","std22","weighted2","largebatch2","stack2")
WEIGHTS={"incumbent":[.3,.3,0,0,0,.4],"complete":[.3,0,.15,.075,.075,.4]}
DEFAULT=cohort.WORK/"codex_cohort_families_v1.npz"
FORMAT="avito-six-cohort-families-v1"


def sha_array(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def pair_sha(feed,item):
    a=np.empty((len(item),2),dtype="<i4");a[:,0]=feed;a[:,1]=item
    return sha_array(a)


def sample_permutation(native_f,native_i,sample_f,sample_i):
    """Return native indices such that score_native[indices] is in sample order."""
    def key(f,i):
        return (f.astype(np.uint32).astype(np.uint64)<<32)|i.astype(np.uint32).astype(np.uint64)
    a,b=key(native_f,native_i),key(sample_f,sample_i)
    if len(a)!=len(b):raise ValueError("Different number of sample keys")
    ix=np.argsort(a,kind="stable");sorted_a=a[ix]
    if np.any(sorted_a[1:]==sorted_a[:-1]):raise ValueError("Duplicate native keys")
    pos=np.searchsorted(sorted_a,b)
    if np.any(pos==len(a)) or not np.array_equal(sorted_a[pos],b):raise ValueError("Sample key is missing")
    result=ix[pos].astype("<i4")
    if not np.array_equal(np.sort(result),np.arange(len(a),dtype=np.int32)):raise ValueError("Sample map is not one-to-one")
    return result


def mix(matrix,weights):
    w=np.asarray(weights,np.float64)
    if w.shape!=(len(ORDER),) or not np.isfinite(w).all() or np.any(w<0) or not np.isclose(w.sum(),1.,rtol=0,atol=1e-10):
        raise ValueError("Supply six nonnegative weights that sum to one, in manifest order")
    out=np.zeros(matrix.shape[1],np.float64)
    for j,v in enumerate(w):
        if v:out+=float(v)*matrix[j].astype(np.float64)
    return out


def encode_rule(work):
    names=json.loads((work/"x_fut_names.json").read_text())
    a=np.load(work/"x_fut_test.npy",mmap_mode="r")
    views=a[:,[names.index(f"fut_h{x}") for x in range(7)]].sum(1)
    up=np.flatnonzero(views>0).astype("<i4")
    dn=np.flatnonzero((a[:,names.index("fut_cand")]>0)&(views<=0)).astype("<i4")
    factor=(1+np.minimum(views[up],50)/50).astype("<f4")
    return {"test_rule_up_rows":up,"test_rule_up_factor":factor,"test_rule_down_rows":dn}


def postprocess(score,a):
    off=a["test_offsets"];u=a["test_rule_up_rows"];d=a["test_rule_down_rows"]
    low=np.minimum.reduceat(score,off[:-1]);high=np.maximum.reduceat(score,off[:-1]);span=high-low+1e-6
    f=np.searchsorted(off[1:],u,side="right");g=np.searchsorted(off[1:],d,side="right")
    out=score.copy()
    out[u]=high[f]+span[f]*a["test_rule_up_factor"];out[d]=low[g]-span[g]
    return (out.astype(np.float32)+1e-5*np.random.default_rng(0).random(len(out))).astype("<f4")


def compare_scores(direct,decoded,off):
    changed=positions=0
    for lo,hi in zip(off[:-1],off[1:]):
        x=np.argsort(-direct[lo:hi],kind="stable");y=np.argsort(-decoded[lo:hi],kind="stable")
        count=int(np.count_nonzero(x!=y));changed+=bool(count);positions+=count
    return {"changed_float_values":int(np.count_nonzero(direct!=decoded)),
        "max_abs_score_error":float(np.max(np.abs(direct.astype(np.float64)-decoded))),
        "changed_feeds_by_stable_order":changed,"changed_rank_positions":positions}


def sources(m):
    actual={"recipe35":m["recipe"],"j2abc":m["j2"],"std22":cohort.STANDARD,
            "weighted2":cohort.ALTERNATIVES["idcg"],"largebatch2":cohort.ALTERNATIVES["large_batch"],
            "stack2":list(m["stackers"])}
    assert [len(actual[n]) for n in ORDER]==[35,3,22,2,2,2]
    assert np.allclose(list(m["stackers"].values()),[.2,.2])
    return actual


def collect(ds,split,sfx,groups,meta):
    n=int(ds.c_off[-1]);mean=np.zeros((6,n),np.float64)
    independent={k:np.zeros(n,np.float64) for k in WEIGHTS}
    tags=list(dict.fromkeys(t for family in ORDER for t in groups[family]))
    sources=meta["sources"]
    for tag in tags:
        stack=tag in groups["stack2"]
        fn=f"pred_{tag}_{split}.npy" if stack else f"nn_{tag}{sfx}_{split}.npy"
        obj=np.load(cohort.WORK/fn,mmap_mode="r",allow_pickle=False)
        inp=obj[:,0] if obj.ndim==2 else obj
        if inp.shape!=(n,) or not np.isfinite(inp).all():raise ValueError(fn)
        if fn not in sources: sources[fn]={"sha256":cohort.file_sha(cohort.WORK/fn),"shape":obj.shape}
        scaled=zs(inp.astype(np.float64),ds)
        for j,family in enumerate(ORDER):
            if tag in groups[family]:mean[j]+=scaled
        for recipe,weights in WEIGHTS.items():
            weight=sum(weights[j]/len(groups[k]) for j,k in enumerate(ORDER) if tag in groups[k])
            if weight:independent[recipe]+=weight*scaled
    for j,k in enumerate(ORDER):mean[j]/=len(groups[k])
    return mean.astype("<f4"),independent


def native_arrays(ds,split,a):
    a[split+"_offsets"]=np.asarray(ds.c_off,dtype="<i8")
    a[split+"_feed_ids"]=np.asarray(ds.col("feed_id"),dtype="<i4")
    a[split+"_item_ids"]=np.asarray(ds.col("c_item"),dtype="<i4")
    return np.repeat(a[split+"_feed_ids"],np.diff(ds.c_off))


def read_keys_and_rule(a,meta):
    import polars as pl
    v,t=Split("val"),Split("test")
    for ds,split in [(v,"val"),(t,"test")]:
        fr=native_arrays(ds,split,a)
        meta["row_keys"][split]=pair_sha(fr,a[split+"_item_ids"])
    sample_path=cohort.ROOT/"competition/competition/sample_submission.parquet"
    sample=pl.read_parquet(sample_path)
    assert sample.schema=={"feed_id":pl.Int32,"item_id":pl.Int32,"score":pl.Float32}
    sf,si=sample["feed_id"].to_numpy(),sample["item_id"].to_numpy()
    a["test_native_index_for_sample_row"]=sample_permutation(fr,a["test_item_ids"],sf,si)
    meta["sample"]={"file_sha256":cohort.file_sha(sample_path),"pair_sha256":pair_sha(sf,si),
        "schema":{"feed_id":"int32","item_id":"int32","score":"float32"}}
    a["val_target"]=np.asarray(v.col("c_target"),dtype="i1")
    a["val_user"]=np.asarray(v.col("user_id"),dtype="<i4")
    a["val_timestamp"]=np.asarray(v.col("ts"),dtype="<i4")
    a["val_clean"]=(np.load(cohort.WORK/"x_fut_val.npy",mmap_mode="r")[v.c_off[:-1],0]<=0)
    a.update(encode_rule(cohort.WORK))
    return v,t


def val_check(a,domain):
    off=a["val_offsets"];clean=a["val_clean"];uid=a["val_user"].astype(np.int64)
    ids=a["val_feed_ids"].astype(np.int64);keys=np.where(uid!=0,uid,-ids-1)
    late=clean & (a["val_timestamp"]>np.median(a["val_timestamp"]))
    m=a[domain+"val"];nd={k:ndcg_groups(a["val_target"],mix(m,w),off) for k,w in WEIGHTS.items()}
    anchor=a["v19b_ndcg_"+domain]
    r={"incumbent":float(nd["incumbent"][clean].mean()),"clean":float(nd["complete"][clean].mean()),
       "anchor":float(anchor[clean].mean()),"comparisons":{}}
    for name,mask in [("clean",clean),("late_half",late)]:
        r["comparisons"][name]=dict(zip(("vs_incumbent","vs_v19b"),boot(
            [nd["complete"]-nd["incumbent"],nd["complete"]-anchor],mask,keys,3000,20261117)))
    return r,nd


def save_zip(path,a,meta):
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    meta["array_manifest"]={k:{"dtype":v.dtype.str,"shape":v.shape,"sha256":sha_array(v)} for k,v in a.items()}
    payload=json.dumps(meta,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    a=dict(a,manifest_utf8=np.frombuffer(payload,dtype=np.uint8))
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+".",suffix=".tmp")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED) as z:
            for k in sorted(a):
                entry=zipfile.ZipInfo(k+".npy",date_time=(1980,1,1,0,0,0))
                entry.compress_type=zipfile.ZIP_STORED;entry.create_system=3;entry.external_attr=0o600<<16
                with z.open(entry,"w",force_zip64=True) as dst:
                    np.lib.format.write_array(dst,np.asarray(a[k]),allow_pickle=False)
        if os.path.getsize(tmp)>=350_000_000:raise ValueError("Archive is over 350 MB")
        verify(Path(tmp))
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def export(path):
    if path.exists():raise FileExistsError(path)
    manifest=cohort.ROOT/"server/codex_all35_manifest.json";m=json.loads(manifest.read_text())
    groups=sources(m)
    expanded=json.loads((cohort.WORK/"codex_j2_full_cohort/expanded_manifest.json").read_text())
    assert expanded["j2"]==groups["std22"]
    orig=cohort.OUT/"comparison.json"
    reference=json.loads(orig.read_text()) if orig.exists() else None
    meta={"format":FORMAT,"order":ORDER,"groups":groups,"weights":WEIGHTS,"sources":{},"row_keys":{},
        "matrix_axes":"family, candidate row in native flattened split order",
        "normalization":"For each individual raw click column in float64, center per feed and divide by population SD+1e-9. Average individually standardized members equally in float64, cast the completed family to float32. Mix family means in float64, without restandardizing them. L/G share unmodified ordinary stackers.",
        "key_hash_format":"SHA256 of interleaved little-endian int32 feed_id,item_id in row order. sample scores equal native_scores[test_native_index_for_sample_row].",
        "submission_recipe":"Native family mix -> prior later-feed rule -> float32 -> add 1e-5*numpy.default_rng(0).random(native_n) -> float32 -> reorder to sample.",
        "manifest_sha256":cohort.file_sha(manifest),"reference_report_sha256":cohort.file_sha(orig) if reference else None,
        "validation":{},"test":{}}
    a={};v,t=read_keys_and_rule(a,meta)
    for group,step in [("weighted2",88398),("largebatch2",45180)]:
        for tag in groups[group]:
            log=json.loads((cohort.WORK/f"nn_{tag}_log.json").read_text())
            assert log["args"]["tag"]==tag and log["final"]["step"]==step
    for split,sfx,ds in [("val","L",v),("val","G",v),("test","L",t)]:
        a[sfx+split],direct=collect(ds,split,sfx,groups,meta)
        if split=="val":
            a["v19b_ndcg_"+sfx]=ndcg_groups(a["val_target"],cohort.public_reference(v,sfx),v.c_off)
            result,nd=val_check(a,sfx)
            original_diffs={}
            for k in WEIGHTS:
                d=ndcg_groups(a["val_target"],direct[k],v.c_off)
                original_diffs[k]={"max_abs_score_error_float32":float(np.max(np.abs(mix(a[sfx+split],WEIGHTS[k])-direct[k]))),
                    "feeds_with_changed_ndcg":int(np.count_nonzero(d!=nd[k])),
                    "mean_clean_ndcg_delta":float((nd[k]-d)[a["val_clean"]].mean())}
            origfeed=cohort.OUT/f"feed_ndcg_{sfx}.npy"
            if origfeed.exists():
                orignd=np.load(origfeed);original_diffs["saved_complete"]={"source_sha256":cohort.file_sha(origfeed),
                    "feeds_with_changed_ndcg":int(np.count_nonzero(orignd!=nd["complete"])),
                    "mean_clean_ndcg_delta":float((nd["complete"]-orignd)[a["val_clean"]].mean())}
            baseline_expected=m["expected_ordinary_clean" if sfx=="L" else "expected_gap_clean"]
            assert abs(ndcg_groups(a["val_target"],direct["incumbent"],v.c_off)[a["val_clean"]].mean()-baseline_expected)<1e-8
            if reference:
                old=reference["results"][sfx]
                original_diffs["published_comparison"]={k:result[k]-old[k] for k in ("clean","incumbent","anchor")}
                original_diffs["bootstrap_delta_vs_published"]={n:{k:{
                    stat:(np.asarray(result["comparisons"][n][k][stat])-old["comparisons"][n][k][stat]).tolist()
                    for stat in ("delta","se","ci95")} for k in ("vs_incumbent","vs_v19b")} for n in ("clean","late_half")}
            meta["validation"][sfx]={"from_decoded_arrays":result,"difference_from_original":original_diffs}
        else:
            from fk_rule import apply_fut
            import polars as pl
            for k,w in WEIGHTS.items():
                legacy=(apply_fut(direct[k],"test")+1e-5*np.random.default_rng(0).random(len(direct[k]))).astype("<f4")
                assert np.array_equal(postprocess(direct[k],a),legacy),"Sparse rule or float conversion mismatch"
                pred=postprocess(mix(a["Ltest"],w),a)
                meta["test"][k]={"vs_native_full_precision":compare_scores(legacy,pred,t.c_off)}
                name=cohort.NAME if k=="complete" else "sub_cx_all35r3j_stack40"
                p=cohort.ROOT/"submissions"/(name+".parquet")
                if p.exists():
                    submit=pl.read_parquet(p);idx=a["test_native_index_for_sample_row"]
                    assert pair_sha(submit["feed_id"].to_numpy(),submit["item_id"].to_numpy())==meta["sample"]["pair_sha256"]
                    saved=np.empty_like(pred);saved[idx]=submit["score"].to_numpy()
                    meta["test"][k]["saved_parquet"]={"name":p.name,"sha256":cohort.file_sha(p),
                        **compare_scores(saved,pred,t.c_off)}
        print("COLLECTED",sfx,split,flush=True)
    save_zip(path,a,meta);print("EXPORTED",path,path.stat().st_size,cohort.file_sha(path),flush=True)


def verify(path):
    with zipfile.ZipFile(path) as z:assert all(x.compress_type==zipfile.ZIP_STORED for x in z.infolist())
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(z["manifest_utf8"].tobytes());assert meta["format"]==FORMAT and meta["order"]==list(ORDER)
        assert set(z.files)==set(meta["array_manifest"])|{"manifest_utf8"}
        for k,info in meta["array_manifest"].items():
            x=z[k];assert list(x.shape)==info["shape"] and x.dtype.str==info["dtype"] and sha_array(x)==info["sha256"],k
        for split in ("val","test"):
            off=z[split+"_offsets"];feed=np.repeat(z[split+"_feed_ids"],np.diff(off));item=z[split+"_item_ids"]
            assert pair_sha(feed,item)==meta["row_keys"][split]
        ii=z["test_native_index_for_sample_row"]
        assert np.array_equal(np.sort(ii),np.arange(len(item),dtype=np.int32))
        assert pair_sha(feed[ii],item[ii])==meta["sample"]["pair_sha256"]
        for sfx in ("L","G"):
            r,_=val_check(z,sfx)
            expected=meta["validation"][sfx]["from_decoded_arrays"]
            for key in ("clean","anchor","incumbent"):
                np.testing.assert_allclose(r[key],expected[key],rtol=0,atol=2e-13)
            for mask in ("clean","late_half"):
                for comp in ("vs_incumbent","vs_v19b"):
                    for stat in ("delta","ci95","se","n_feeds","n_users"):
                        np.testing.assert_allclose(r["comparisons"][mask][comp][stat],
                            expected["comparisons"][mask][comp][stat],rtol=0,atol=2e-13)
        print("VERIFIED",json.dumps({k:{"complete":meta["validation"][k]["from_decoded_arrays"]["clean"],
            "incumbent":meta["validation"][k]["from_decoded_arrays"]["incumbent"]} for k in ("L","G")}),flush=True)


def submission(path,out,weights):
    import polars as pl
    if out.exists():raise FileExistsError(out)
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(z["manifest_utf8"].tobytes())
        assert meta["format"]==FORMAT and meta["order"]==list(ORDER)
        keys=["Ltest","test_offsets","test_feed_ids","test_item_ids","test_native_index_for_sample_row",
              "test_rule_up_rows","test_rule_up_factor","test_rule_down_rows"]
        a={k:z[k] for k in keys}
        for k,v in a.items():assert sha_array(v)==meta["array_manifest"][k]["sha256"],k
    pred=postprocess(mix(a["Ltest"],weights),a);ii=a["test_native_index_for_sample_row"]
    feed=np.repeat(a["test_feed_ids"],np.diff(a["test_offsets"]))[ii];item=a["test_item_ids"][ii]
    assert pair_sha(feed,item)==meta["sample"]["pair_sha256"] and np.isfinite(pred).all()
    frame=pl.DataFrame({"feed_id":feed,"item_id":item,"score":pred[ii]})
    assert frame.schema=={"feed_id":pl.Int32,"item_id":pl.Int32,"score":pl.Float32}
    out.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=out.parent,prefix=out.name+".",suffix=".parquet");os.close(fd)
    try:
        frame.write_parquet(tmp,compression="zstd");assert pl.read_parquet(tmp).equals(frame)
        os.replace(tmp,out)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    print("WROTE",out,len(frame),cohort.file_sha(out),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);action=ap.add_subparsers(dest="cmd",required=True)
    ex=action.add_parser("export");ex.add_argument("--out",type=Path,default=DEFAULT)
    ve=action.add_parser("verify");ve.add_argument("archive",type=Path)
    sub=action.add_parser("submission");sub.add_argument("archive",type=Path);sub.add_argument("out",type=Path)
    weights=sub.add_mutually_exclusive_group();weights.add_argument("--recipe",choices=WEIGHTS,default="complete");weights.add_argument("--weights")
    p=ap.parse_args()
    if p.cmd=="export":export(p.out)
    elif p.cmd=="verify":verify(p.archive)
    else:submission(p.archive,p.out,[float(x) for x in p.weights.split(",")] if p.weights else WEIGHTS[p.recipe])
