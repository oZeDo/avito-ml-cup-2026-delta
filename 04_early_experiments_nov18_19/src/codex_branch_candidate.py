"""Replay the fixed Thursday branch program at two validation horizons and build its ODS parquet."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import polars as pl

import codex_v19_fp32_head as replay
from codex_branch_weight_program import BRANCHES,ScaledRanker
from codex_evaluate_frozen import zs
from codex_modern_stack_inputs import digest
from codex_quick_rank_screen import paired_delta
from codex_recent_embedding_residual import population
from codex_tie_metrics import tie_metrics
from common import Split
import codex_three_parquet_forensics as files

OUT=replay.W/"codex_branch_candidate_v1"
FIT=replay.W/"codex_cut15_branch_program_v1"
PUBLIC=replay.W/"codex_public_f5_horizon_v1"
PRIVATE=replay.W/"codex_f5_ensemble_horizon_v1"
PRIVATE_SENSOR=replay.W/"codex_f5_missing_weight_steer_v1"
NAME="sub_v19b_wsp_branch5_20261118.parquet"


def read(p):
    return json.loads(p.read_text())


def save(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False))


def score(tag,ordinary_only=False):
    start=perf_counter()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.3)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    plan=read(FIT/"fit.json")
    assert tuple(read(FIT/"plan.json")["spec"]["branches"])==BRANCHES
    profile=np.vstack([np.zeros(5),plan["coefficients"],plan["placebo"]])
    assert np.array_equal(profile[2],np.roll(profile[1],1))
    dst=OUT/tag
    dst.mkdir(exist_ok=True,parents=True)
    net,_,parent,_=replay.load(tag)
    wrap=ScaledRanker(net,profile).cuda().eval()
    private_evidence=read(PRIVATE/"result.json")["members"][tag]
    assert parent==private_evidence["checkpoint_sha"]
    record={}
    for split in (("val",) if ordinary_only else ("val","test")):
        ds=Split(split)
        table=replay.data.Table(split)
        domains=("ordinary",) if ordinary_only else (("public","private") if split=="val" else ("test",))
        for env in domains:
            reader=replay.BlindVal(split,256,caus=1).open()
            assert reader.c["pos"] is None and reader.c["tgt"] is None
            if env=="ordinary":
                ref=replay.reference(tag,ds)
            elif env=="test":
                ref=np.load(replay.W/("nn_"+tag+"L_test.npy"),mmap_mode="r")[:,0]
                wrap.profiles=profile[:2].astype("f4")
            else:
                sensor=PUBLIC if env=="public" else PRIVATE_SENSOR
                meta=read(sensor/"prepare.json")
                reduced=np.load(sensor/"stress.npy",mmap_mode="r")
                slot=replay.data.CAUS_BLOCKS.index("f5r")
                stock,keep=reader.ca[slot]
                assert digest(stock)==meta["regular_sha"] and digest(reduced)==meta["stress_sha"]
                reader.ca[slot]=reduced,keep
                ref=np.load(PUBLIC/(tag+"_cut.npy"),mmap_mode="r") if env=="public" else None
            pred=replay.nn3_train.predict(wrap,reader,table,cells=30000,aux=True,workers=0)
            actual=np.ascontiguousarray(pred[:,0])
            assert np.isfinite(pred).all()
            if ref is None:
                if digest(actual)!=private_evidence["stressed_sha"]:
                    ref=replay.nn3_train.predict(net,reader,table,cells=30000,workers=0)
                    assert digest(ref)==private_evidence["stressed_sha"]
                else:
                    ref=actual
            match=replay.parity(actual,ref,ds.c_off)
            norm=zs(ref.astype("f8"),ds)
            corrections=[]
            for j in range(1,pred.shape[1]):
                merged=ref.astype("f8")+(pred[:,j].astype("f8")-actual)
                corrections.append(.075*(zs(merged,ds)-norm))
            delta=np.column_stack(corrections)
            assert np.isfinite(delta).all() and np.max(np.abs(delta))>0
            np.save(dst/(env+".npy"),delta)
            record[env]=dict(parity=match,native_ref=digest(ref),delta_sha=digest(delta),
                             keys=[digest(ds.col("feed_id")),digest(ds.col("c_item")),digest(ds.c_off)])
        del table
    receipt_name="receipt_ordinary.json" if ordinary_only else "receipt.json"
    save(dst/receipt_name,dict(tag=tag,parent=parent,program_sha=replay.sha(FIT/"fit.json"),domains=record,
                                 source=replay.sha(Path(__file__)),seconds=perf_counter()-start))
    print("DONE",tag,round(perf_counter()-start,2),{k:r["parity"]["exact"] for k,r in record.items()},flush=True)


def corrections(ds,env):
    result=np.zeros((ds.c_off[-1],1 if env=="test" else 2),np.float64)
    keys=[digest(ds.col("feed_id")),digest(ds.col("c_item")),digest(ds.c_off)]
    for tag in replay.TAGS:
        folder=OUT/tag
        receipt=read(folder/("receipt_ordinary.json" if env=="ordinary" else "receipt.json"))
        record=receipt["domains"][env]
        x=np.load(folder/(env+".npy"),mmap_mode="r")
        assert record["keys"]==keys and record["delta_sha"]==digest(x) and x.shape==result.shape
        assert receipt["program_sha"]==replay.sha(FIT/"fit.json") and receipt["tag"]==tag
        result+=x
    return result


def validation(ordinary_only=False):
    val=Split("val")
    clean=np.load(replay.W/"x_fut_val.npy",mmap_mode="r")[val.c_off[:-1],0]<=0
    first,late,_=population(val)
    cohorts=dict(clean=np.flatnonzero(clean),sep22=first[clean[first]],sep24=late[clean[late]])
    users=np.where(val.col("user_id")>0,val.col("user_id"),-1-val.col("feed_id").astype(np.int64))
    stress={}
    domains=(("ordinary",None,.4004169172297338),) if ordinary_only else (
             ("public",PUBLIC,.4003152924961704),("private",PRIVATE,.3981349))
    for env,folder,expected in domains:
        base=files.original("v19b",val) if folder is None else np.load(folder/"ensemble_cut.npy",mmap_mode="r")
        d=corrections(val,env)
        scores={"native":base,"fitted":base+d[:,0],"permuted":base+d[:,1]}
        nd={k:tie_metrics(val.col("c_target"),p,val.c_off).pessimistic for k,p in scores.items()}
        assert abs(nd["native"][clean].mean()-expected)<5e-8
        stress[env]={}
        for name,ids in cohorts.items():
            stress[env][name]=dict(ndcg={k:float(x[ids].mean()) for k,x in nd.items()},
                fitted_minus_native=paired_delta((nd["fitted"]-nd["native"])[ids],users[ids]),
                fitted_minus_permuted=paired_delta((nd["fitted"]-nd["permuted"])[ids],users[ids]))
    save(OUT/("ordinary.json" if ordinary_only else "stress.json"),stress)
    print("VALIDATION",{k:v["clean"]["fitted_minus_native"] for k,v in stress.items()},flush=True)


def build():
    validation()
    ds,sample,perm=files.setup()
    assert sample.height==2904806 and ds.n==28595
    incumbent,proof=files.load_file("v19b",sample,perm)
    assert proof["sha256"]=="86976a4b2f18d5e3b6c1d7e836b2f64427c143956cf408372f2ed555108b6c7f"
    delta=corrections(ds,"test")[:,0]
    original=files.original("v19b",ds)
    parsed=files.rule(ds)
    zero=files.cast_post(original,ds,parsed)
    changed=files.cast_post(original+delta,ds,parsed)
    parity=files.difference(zero,incumbent,ds)
    assert parity["same_first"]>=ds.n*.999 and parity["max_abs_score_error"]<1e-4,parity
    final=(incumbent.astype("f8")+(changed.astype("f8")-zero)).astype("f4")
    assert np.isfinite(final).all()
    table=sample.with_columns(pl.Series("score",final[perm],dtype=pl.Float32))
    path=OUT/NAME
    fresh=not path.exists()
    check_path=path.with_suffix(".partial.parquet") if fresh else path
    if fresh:
        table.write_parquet(check_path,compression="zstd")
    reread=pl.read_parquet(check_path)
    assert reread.equals(table) and reread.schema==sample.schema and not reread.select(files.KEYS).is_duplicated().any()
    assert reread.null_count().row(0)==(0,0,0) and reread.select(files.KEYS).equals(sample.select(files.KEYS))
    if fresh:
        check_path.replace(path)
    from codex_public_f5_horizon import PUBLIC_END_MSK
    public=ds.col("ts").astype(np.int64)+10800<=PUBLIC_END_MSK
    assert public.sum()==8580 and ds.M[public].sum()==888896
    check={name:files.difference(final,incumbent,ds,mask) for name,mask in (("public",public),("private",~public))}
    save(OUT/"submission.json",dict(file=NAME,sha256=files.sha(path),parent=proof,rows=table.height,feeds=ds.n,
             bytes=path.stat().st_size,zero_reconstruction=parity,data_keys_verified=True,change=check,
             program_sha=replay.sha(FIT/"fit.json"),test_split="Timestamp boundary 2026-09-27 11:32:00 MSK inclusive, same proxy as f5 stress measurements",
             interpretation="The candidate was built locally on competition TEST inputs. Its ODS result is unknown."))
    print("PARQUET",path,files.sha(path),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("score","build","ordinary-score","ordinary-evaluate"))
    p.add_argument("--tag",choices=replay.TAGS)
    args=p.parse_args()
    if args.action in ("score","ordinary-score"):
        if not args.tag: p.error("score needs --tag")
        score(args.tag,args.action=="ordinary-score")
    elif args.action=="ordinary-evaluate":
        validation(True)
    else:
        build()
