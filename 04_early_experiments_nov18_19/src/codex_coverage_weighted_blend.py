"""Fixed combination of full-coverage training and metric-weighted training.

The two full-coverage seeds and their weight were chosen before their joint
validation. The first pair trained with K/IDCG had already been evaluated.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import codex_export_cohort_families as archive
from codex_complete_cohort_blend import WORK, file_sha
from codex_evaluate_frozen import boot, zs
from common import Split, ndcg_groups


TAGS = ("cx_j2full21", "cx_j2full22")
WEIGHTS = {"recipe35": .20, "std22": .10, "weighted2": .15, "stack2": .40, "full2": .15}
BASE_SHA = "9d4344d4484e1661cc106b2c0564af255db7329532061db31c71fe1a980b29ed"


def bundle(out):
    scores = {}
    inputs = {}
    config = json.loads(Path("server/codex_j2_data_batch_evaluation.json").read_text())["specs"]["full"]
    for seed, tag in zip((21,22),TAGS):
        log = json.loads((WORK/f"nn_{tag}_log.json").read_text())
        assert log["args"] == config["args"][str(seed)] and log["final"]["step"] == config["steps"]
    for split, version in (("val","L"),("val","G"),("test","L")):
        ds = Split(split)
        score = np.zeros(ds.c_off[-1],np.float64)
        for tag in TAGS:
            p = WORK/f"nn_{tag}{version}_{split}.npy"
            pred = np.load(p,mmap_mode="r",allow_pickle=False)
            assert pred.shape == (len(score),3) and np.isfinite(pred).all()
            inputs[p.name] = file_sha(p)
            score += zs(pred[:,0].astype(np.float64),ds)/len(TAGS)
        scores[version+split] = score
        scores[split+"_keys_sha"] = archive.pair_sha(np.repeat(ds.col("feed_id"),ds.M),ds.col("c_item"))
    scores["source_json"] = json.dumps(inputs,sort_keys=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp,**scores)
    os.replace(tmp,out)


def combine(matrix, full):
    w = np.array([WEIGHTS.get(tag,0.) for tag in archive.ORDER],dtype=np.float64)
    assert np.isclose(w.sum()+WEIGHTS["full2"],1.)
    base = sum(weight * matrix[i].astype(np.float64) for i,weight in enumerate(w) if weight)
    assert base.shape == full.shape and np.isfinite(full).all()
    return base + WEIGHTS["full2"]*full


def evaluate(base, extra, out):
    clean = base["val_clean"]
    ts = base["val_timestamp"]
    uid = base["val_user"].astype(np.int64)
    keys = np.where(uid,uid,-base["val_feed_ids"].astype(np.int64)-1)
    report = {"weights":WEIGHTS,"full_tags":TAGS,"public_score":None,"metrics":{}}
    for version in ("L","G"):
        x = base[version+"val"]
        score = combine(x,extra[version+"val"])
        off, y = base["val_offsets"],base["val_target"]
        measured = ndcg_groups(y,score,off)
        frozen = ndcg_groups(y,archive.mix(x,archive.WEIGHTS["incumbent"]),off)
        standard = ndcg_groups(y,archive.mix(x,[.20,0.,.25,.15,0.,.40]),off)
        old = base["v19b_ndcg_"+version]
        report["metrics"][version] = {"clean":float(measured[clean].mean()), "contrasts":{}}
        for name,mask in (("clean",clean),("early",clean & (ts<=np.median(ts))),("late",clean & (ts>np.median(ts)))):
            comparisons = boot([measured-frozen,measured-old,measured-standard],mask,keys,3000,20261118)
            report["metrics"][version]["contrasts"][name] = dict(zip(("vs_main","vs_v19b","vs_standard_replacement"),comparisons))
    out.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report["metrics"]),flush=True)


def parquet(base, extra, path, meta):
    import polars as pl
    if path.exists():
        raise FileExistsError(path)
    score = archive.postprocess(combine(base["Ltest"],extra["Ltest"]),base)
    perm = base["test_native_index_for_sample_row"]
    ids = np.repeat(base["test_feed_ids"],np.diff(base["test_offsets"]))[perm]
    item = base["test_item_ids"][perm]
    assert archive.pair_sha(ids,item) == meta["sample"]["pair_sha256"] and np.isfinite(score).all()
    frame = pl.DataFrame({"feed_id":ids,"item_id":item,"score":score[perm]})
    assert frame.schema == {"feed_id":pl.Int32,"item_id":pl.Int32,"score":pl.Float32}
    tmp = path.with_suffix(".tmp.parquet")
    frame.write_parquet(tmp,compression="zstd")
    assert pl.read_parquet(tmp).equals(frame)
    os.replace(tmp,path)
    print("WROTE",path,len(frame),file_sha(path),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",type=Path,default=WORK/"codex_cohort_families_v1.npz")
    cli.add_argument("--extra",type=Path,default=WORK/"codex_fullcoverage_pair_v1.npz")
    cli.add_argument("--report",type=Path,default=WORK/"codex_coverage_weighted_blend_v1.json")
    cli.add_argument("--parquet",type=Path)
    opt = cli.parse_args()
    assert file_sha(opt.archive) == BASE_SHA
    if not opt.extra.exists():
        bundle(opt.extra)
    with np.load(opt.archive,allow_pickle=False) as base, np.load(opt.extra,allow_pickle=False) as extra:
        meta = json.loads(base["manifest_utf8"].tobytes())
        assert all(str(extra[s+"_keys_sha"])==meta["row_keys"][s] for s in ("val","test"))
        evaluate(base,extra,opt.report)
        if opt.parquet:
            parquet(base,extra,opt.parquet,meta)
