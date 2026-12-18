"""Recover both horizon counterfactuals of the exact submitted coverage_weighted recipe."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import codex_v20a_horizons as shared
from codex_modern_stack_inputs import digest
from codex_quick_rank_screen import paired_delta
from codex_v19_fp32_eval import TAGS as V19
from common import Split,ndcg_groups

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"server"))
import codex_coverage_weighted_blend as coverage
from codex_evaluate_frozen import zs

OUT=shared.W/"codex_coverage_horizons_v1"
PRIVATE=shared.W/"codex_f5_ensemble_horizon_v1"
PUBLIC=shared.SENS["public"]
WEIGHTS=coverage.WEIGHTS
OBSERVED=.3945531176-.394879650926463


def cohorts():
    cfg=json.loads((ROOT/"server"/"codex_all35_manifest.json").read_text())
    groups=coverage.archive.sources(cfg)
    groups["full2"]=list(coverage.TAGS)
    return {k:groups[k] for k in WEIGHTS}


def neural():
    return [tag for k,tags in cohorts().items() if k!="stack2" for tag in tags]


def score(shard, public):
    group=neural()
    assert len(group)==len(set(group))==61
    exclude=set(shared.recipe()) | (set(V19) if public else set())
    wanted=[t for t in group if t not in exclude]
    assert len(wanted)==(42 if public else 48)
    names=wanted[shard::4]
    # All other components have exactly one owner, with immutable mode seals.
    shared.score(0,public,names,{t:"f5r" if t.startswith("s5_") else "f5q" for t in names})


def original_path(name):
    p=shared.W/name
    return p if p.exists() else shared.W/"baseline_exports_20261117"/name


def ordinary():
    ds=Split("val")
    with np.load(original_path("codex_cohort_families_v1.npz")) as a, np.load(original_path("codex_fullcoverage_pair_v1.npz")) as extra:
        assert np.array_equal(ds.c_off,a["val_offsets"]) and np.array_equal(ds.col("feed_id"),a["val_feed_ids"])
        assert np.array_equal(ds.col("c_item"),a["val_item_ids"])
        assert coverage.file_sha(original_path("codex_cohort_families_v1.npz"))==coverage.BASE_SHA
        meta=json.loads(a["manifest_utf8"].tobytes())
        assert all(cohorts()[k]==meta["groups"][k] for k in WEIGHTS if k!="full2")
        fam={k:a["Lval"][coverage.archive.ORDER.index(k)] for k in WEIGHTS if k!="full2"}
        fam["full2"]=extra["Lval"]
        native=coverage.combine(a["Lval"],extra["Lval"])
        v19=a["v19b_ndcg_L"];clean=a["val_clean"]
        y=ds.col("c_target"); per=ndcg_groups(y,native,ds.c_off)
        assert abs(per[clean].mean()-.40216848343208006)<1e-12
        assert abs(v19[clean].mean()-.4004169172297338)<1e-12
        sums={name:v["sha256"] for name,v in meta["sources"].items()}
        sums.update(json.loads(str(extra["source_json"])))
    return ds,fam,native,per,v19,clean,sums


def verified(tag,mode,v,receipt):
    folder=shared.OUT/tag
    n=shared.read(folder/"native.json")
    ref=shared.source(tag); r=np.load(folder/"native.npy",mmap_mode="r")
    assert n["reference_sha"]==digest(ref) and n["score_sha"]==digest(r)
    assert n["checkpoint_sha"]==shared.replay.sha(shared.W/f"nn_{tag}_last.pt")
    assert n["feed_sha"]==digest(v.col("feed_id")) and n["item_sha"]==digest(v.col("c_item"))
    if mode=="public" and tag in V19:
        raw=np.load(PUBLIC/f"{tag}_cut.npy",mmap_mode="r")
        receipt0=shared.read(PUBLIC/f"neural_{V19.index(tag)%2}.json")
        p=receipt0["tags"][tag]
        assert p["checkpoint_sha"]==n["checkpoint_sha"] and p["native_sha"]==digest(ref)
        assert receipt0["stress_sha"]==receipt["stress_sha"] and p["stressed_sha"]==digest(raw)
        return raw,r,ref,dict(native_exact=n["parity"]["exact"],native_sha=n["score_sha"],cut_sha=digest(raw),
                              public_v19_reference=True,parent_sha=n["checkpoint_sha"])
    cut=np.load(folder/(mode+".npy"),mmap_mode="r");md=shared.read(folder/(mode+".json"))
    assert md["score_sha"]==digest(cut) and md["sensor_sha"]==receipt["stress_sha"] and md["cutoff"]==receipt["cutoff"]
    assert all(md[k]==n[k] for k in ("reference_sha","item_sha","feed_sha","checkpoint_sha","scale_sha","sensor"))
    return cut,r,ref,dict(native_exact=n["parity"]["exact"],native_sha=n["score_sha"],cut_sha=md["score_sha"],parent_sha=n["checkpoint_sha"])


def recover_family(v,mode,key,tags,receipt,sums,native_family):
    baseline=np.zeros(v.c_off[-1],np.float64)
    changed=np.zeros_like(baseline)
    drift=np.zeros_like(baseline)
    provenance={}
    for tag in tags:
        if key=="stack2":
            dest=PUBLIC if mode=="public" else PRIVATE
            path=dest/f"{tag}_cut.npy"
            a=np.load(path,mmap_mode="r")
            source_name=f"pred_{tag}_val.npy"
            ref=np.load(shared.W/source_name,mmap_mode="r")
            info=dict(cut_sha=digest(a),file=path.name)
            if mode=="public":
                receipt0=shared.read(PUBLIC/"stacks.json")
                assert receipt0["stress_sha"]==receipt["stress_sha"] and receipt0["trees"][tag]["stressed_sha"]==info["cut_sha"]
        else:
            raw,n,ref,info=verified(tag,mode,v,receipt)
            a=raw if info["native_exact"] else ref.astype("float64")+(raw.astype("float64")-n)
            if not info["native_exact"]:
                drift+=zs(raw.astype("float64"),v)-zs(a.astype("float64"),v)
            source_name=f"nn_{tag}L_val.npy"
        assert coverage.file_sha(shared.W/source_name)==sums[source_name]
        assert a.shape==ref.shape==baseline.shape and np.isfinite(a).all()
        baseline+=zs(ref.astype("float64"),v)
        changed+=zs(a.astype("float64"),v)
        provenance[tag]=info
    for arr in (baseline,changed):arr/=len(tags)
    direct=changed+drift/len(tags)
    if key!="full2":baseline=baseline.astype("float32"); changed=changed.astype("float32"); direct=direct.astype("float32")
    np.testing.assert_array_equal(baseline,native_family)
    return changed,direct,provenance


def evaluate():
    v,families,_,ordinary_nd,base_nd,clean,sums=ordinary()
    OUT.mkdir(exist_ok=True)
    y=v.col("c_target");day=(v.col("ts").astype("int64")+10800)//86400
    user=v.col("user_id").astype("int64");user=np.where(user>0,user,-1-v.col("feed_id").astype("int64"))
    masks={"clean":clean,"sep22":clean&(day==day.min()),"sep24":clean&(day==day.min()+2)}
    per={"ordinary_coverage":ordinary_nd,"ordinary_v19b":base_nd}
    proofs={};sensors={};family_sha={}
    for mode in ("public","private"):
        receipt=shared.read(shared.SENS[mode]/"prepare.json")
        assert abs(receipt["coverage"]-shared.TARGET[mode])<.0002
        sensors[mode]={k:receipt[k] for k in ("stress_sha","coverage","cutoff","cutoff_msk")}
        score=np.zeros(v.c_off[-1],np.float64);raw_score=np.zeros_like(score);proven={};family_sha[mode]={}
        for k,tags in cohorts().items():
            val,direct,proven[k]=recover_family(v,mode,k,tags,receipt,sums,families[k])
            score+=WEIGHTS[k]*val.astype("float64")
            raw_score+=WEIGHTS[k]*direct.astype("float64")
            family_sha[mode][k]=digest(val)
        anchor=np.load(shared.ANCHORS[mode],mmap_mode="r")
        # The previous anchor scorer separately archived the eight-network mean.
        dest=PUBLIC if mode=="public" else PRIVATE
        nn=np.load(dest/"neural_cut.npy",mmap_mode="r")
        tabular=sum(.2*zs(np.load(dest/f"{t}_cut.npy").astype("float64"),v) for t in cohorts()["stack2"])
        standalone_anchor=.6*nn+tabular
        np.testing.assert_allclose(standalone_anchor,anchor,rtol=0,atol=2e-10)
        per[mode+"_coverage"]=ndcg_groups(y,score,v.c_off)
        per[mode+"_coverage_direct_hardware"]=ndcg_groups(y,raw_score,v.c_off)
        per[mode+"_v19b"]=ndcg_groups(y,anchor,v.c_off)
        proofs[mode]=proven
    report={}
    for name,mask in masks.items():
        report[name]={}
        for mode in ("ordinary","public","private"):
            a,b=per[mode+"_coverage"],per[mode+"_v19b"]
            report[name][mode]=dict(coverage=float(a[mask].mean()),v19b=float(b[mask].mean()),
                                    coverage_minus_v19b=paired_delta((a-b)[mask],user[mask]),
                                    change_in_contrast=paired_delta((a-b-ordinary_nd+base_nd)[mask],user[mask]))
            if mode!="ordinary":
                replay=per[mode+"_coverage_direct_hardware"]
                report[name][mode]["direct_hardware_minus_v19b"]=paired_delta((replay-b)[mask],user[mask])
    forensics=ROOT/"server_results"/"codex_three_coverage_direct_20261118.json"
    if forensics.exists():
        direct=json.loads(forensics.read_text())
        assert direct["direct_raw"]["equal_float32_rows"]==2904806 and direct["direct_raw"]["different_rank_positions"]==0
    else:
        direct=dict(parquet={"sha256":"510049155d0f6b5d68bc7b2b46e07fbf8e2ac5d123cf7e99f07f76bdde686ef3"},
                    prior_receipt="server_results/codex_three_coverage_direct_20261118.json")
    np.savez_compressed(OUT/"per_feed.npz",feed_ids=v.col("feed_id"),**masks,**per)
    result=dict(panels=report,public_actual_delta=OBSERVED,recipe=cohorts(),weights=WEIGHTS,sensor=sensors,
                published_parquet=direct["parquet"],members=proofs,group_sha=family_sha,per_feed_sha=shared.replay.sha(OUT/"per_feed.npz"),
                scope="61 individual neural EMA checkpoints and the two original OOF stackers. Family means were serialized in float32 except full2 in float64, matching submission. Only released VAL rows are evaluated. Each counterfactual changes archive closing time for both candidates; reported private-like value is a labeled VAL diagnostic, not a Private leaderboard estimate.")
    shared.write(OUT/"result.json",result)
    print(json.dumps(report["clean"]),flush=True)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("action",choices=("ordinary","score","evaluate"));args.add_argument("--shard",type=int,choices=range(4))
    args.add_argument("--public",action="store_true");a=args.parse_args()
    if a.action=="score":score(a.shard,a.public)
    elif a.action=="evaluate":evaluate()
    else:
        _,_,_,v,b,mask,_=ordinary()
        print(mask.sum(),v[mask].mean(),b[mask].mean())
