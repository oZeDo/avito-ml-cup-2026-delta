"""Paired official-VAL evaluation of eight fixed v19b final-head precision changes."""
import argparse
import json
from pathlib import Path

import numpy as np
from common import Split,ndcg_groups
from codex_exact18_family_eval import std
from codex_exact_tie_audit import view,fixture
from codex_modern_stack_inputs import digest,W
from codex_ndcgw_train import sha
from codex_quick_rank_screen import paired_delta

TAGS=tuple("s5_g2"+c for c in "efdxnhor")
STACK=("sbl6","rjl4")
TOT=sum([.075]*8+[.2,.2])
OUT=W/"codex_v19_fp32_head_eval_v1"
COHORT_SHA="0cb7dbd1a4e0e76f663b965e57557e602fd295c7bad3df740b545257fe6e56d4"
NDCG_SHA="479914fff37b9cc1b902b9f7a7d4343cdf7eceb5f3bb7c07f2e66478257cb3bd"


def score(name):
    a=np.load(W/name,mmap_mode="r")
    v=a[:,0] if a.ndim==2 else a
    assert v.shape==(1389971,) and np.isfinite(v).all()
    return v


def write(name,report):
    OUT.mkdir(exist_ok=True)
    path=OUT/name;tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(path)


def sources():
    s=Split("val");f=s.feed_of_row()
    raw={tag:score(f"nn_{tag}L_val.npy") for tag in TAGS}
    stack=[.2*std(score(f"pred_{k}_val.npy"),s,f) for k in STACK]
    build=lambda nets:(sum(.075*std(nets[t],s,f) for t in TAGS)+stack[0]+stack[1])/TOT
    base=build(raw)
    clean=np.load(W/"x_fut_val.npy",mmap_mode="r")[s.c_off[:-1],0]<=0
    day=(s.col("ts").astype(np.int64)+10800)//86400
    masks={"clean":clean,"early_clean":clean&(day==day.min()),"late_clean":clean&(day==day.min()+2),
           "all":np.ones(s.n,bool)}
    users=s.col("user_id").astype(np.int64);users=np.where(users>0,users,-1-s.col("feed_id").astype(np.int64))
    assert digest(clean)==COHORT_SHA and s.n==14423 and clean.sum()==14306
    return s,f,raw,build,base,masks,users


def baseline_check(s,y,base,masks):
    per=ndcg_groups(y,base,s.c_off)
    assert digest(per)==NDCG_SHA and abs(per.mean()-.4002520543799419)<1.e-12
    assert abs(per[masks["clean"]].mean()-.4004169172297338)<1.e-12
    return per


def historical_test():
    # The previous forensic audit read the actual submitted bytes and verified
    # all sample keys, all TEST scores and all 28,595 ranked lists.
    path=W/"codex_three_parquet_forensics_v1"/"report.json"
    report=json.loads(path.read_text())
    member=report["files"]["v19b"];golden=report["golden"]["v19b"]
    assert member["sha256"]=="86976a4b2f18d5e3b6c1d7e836b2f64427c143956cf408372f2ed555108b6c7f"
    assert member["keys_identical_in_sample_order"] and golden["equal_float32_rows"]==2904806
    assert member["tied_rows_beyond_first"]==53 and member["tied_feeds"]==25
    return dict(archive_sha=sha(path),file=member,era=report["era"],rows=golden["rows"],feeds=golden["feeds"])


def historical():
    fixture();s,f,raw,_,base,masks,users=sources()
    y=s.col("c_target");baseline_check(s,y,base,masks)
    out={}
    for k,p in {**raw,"v19b":base}.items():
        v,stats=view(y,p,None,f,s.c_off)
        np.testing.assert_allclose(v[:,0],ndcg_groups(y,p,s.c_off),rtol=0,atol=2e-13)
        out[k]={name:dict(official=float(v[ix,0].mean()),uniform=float(v[ix,1].mean()),
                          uniform_minus_official=paired_delta((v[:,1]-v[:,0])[ix],users[ix]),
                          tied_feeds=int(np.count_nonzero(stats[ix,0])),tied_rows=int(stats[ix,0].sum()),
                          tied_rows_beyond_first=int((stats[ix,0]-stats[ix,1]).sum()),
                          mixed_feeds=int(np.count_nonzero(stats[ix,2]))) for name,ix in masks.items()}
    write("historical.json",dict(val=out,test=historical_test(),clean_sha=COHORT_SHA,ndcg_sha=NDCG_SHA,
         method="Exact expected discount over all permutations of each equal-value group. Official metric assigns positives last in each equal-score group. TEST bounds use the already audited submitted parquet."))
    print({k:v["clean"]["uniform_minus_official"]["delta"] for k,v in out.items()},flush=True)


def verified(tag,s,published):
    import codex_v19_fp32_head as head
    assert head.TAGS==TAGS
    folder=head.OUT/tag
    meta=json.loads((folder/"sealed.json").read_text())
    a=np.load(folder/"scores.npy",mmap_mode="r")
    assert a.shape==(len(published),2) and a.dtype==np.float32 and np.isfinite(a).all()
    assert meta["tag"]==tag and meta["columns"]==head.COLUMNS==["native","fp32_head"]
    assert meta["shape"]==list(a.shape) and meta["source"]==head.sources()
    assert meta["checkpoint_sha"]==sha(W/f"nn_{tag}_last.pt") and meta["scaler_sha"]==sha(head.data.CAUS_STATS)
    assert meta["reference_sha"]==digest(published) and meta["score_sha"]==digest(a)
    assert meta["feed_sha"]==digest(s.col("feed_id")) and meta["item_sha"]==digest(s.col("c_item"))
    assert meta["offsets_sha"]==digest(s.c_off) and meta["native_sha"]==digest(a[:,0]) and meta["fp32_sha"]==digest(a[:,1])
    parity=head.parity(a[:,0],published,s.c_off)
    assert parity["exact"]==meta["parity"]["exact"]
    for k,v in parity.items():np.testing.assert_allclose(v,meta["parity"][k],rtol=1.e-10,atol=1.e-14)
    assert parity["pearson"]>=.9998 and parity["rmse"]<=.035 and parity["top1_or_tie"]>=.985
    correction=a[:,1].astype(np.float64)-a[:,0].astype(np.float64)
    err=float(np.sqrt(np.mean(correction**2)))
    np.testing.assert_allclose(err,meta["head_correction_rmse"],rtol=1.e-12)
    anchored=published.astype(np.float64)+correction
    if parity["exact"]:np.testing.assert_array_equal(anchored,a[:,1])
    return anchored,a[:,0],a[:,1],dict(seal_sha=sha(folder/"sealed.json"),checkpoint=meta["checkpoint_sha"],
        scores=meta["score_sha"],parity=parity,head_correction_rmse=err,replay_drift_over_correction=parity["rmse"]/err)


def compare(y,before,after,s,ff,masks,users):
    # Hybrid order preserves every original strict ordering, and lets the
    # FP32 correction resolve only exact ties in the original score.
    old,stats=view(y,before,None,ff,s.c_off)
    new,_=view(y,after,None,ff,s.c_off)
    hybrid,_=view(y,before,after,ff,s.c_off,descending=True)
    components={"official_gain":new[:,0]-old[:,0],"mechanical_old_tie_penalty":old[:,1]-old[:,0],
                "ordering_within_old_ties":hybrid[:,1]-old[:,1],"true_ordering_between_old_groups":new[:,1]-hybrid[:,1],
                "remaining_new_tie_penalty":new[:,0]-new[:,1],"uniform_gain":new[:,1]-old[:,1],
                "official_minus_tie_only":new[:,0]-hybrid[:,0]}
    np.testing.assert_allclose(sum(components[k] for k in ("mechanical_old_tie_penalty","ordering_within_old_ties",
                               "true_ordering_between_old_groups","remaining_new_tie_penalty")),components["official_gain"],atol=2e-14,rtol=0.)
    order=np.lexsort((-before,-after,ff));orig=before[order];sorted_feed=ff[order]
    # On a refined tie prefer the original score: any ascent now proves a strict inversion.
    inversion=(sorted_feed[1:]==sorted_feed[:-1])&(orig[1:]>orig[:-1])
    crossed=np.bincount(sorted_feed[1:][inversion],minlength=s.n)>0
    top=orig[s.c_off[:-1]]<np.maximum.reduceat(before,s.c_off[:-1])
    return {name:dict(original=float(old[ix,0].mean()),corrected=float(new[ix,0].mean()),
                      original_tied_feeds=int(np.count_nonzero(stats[ix,0])),strict_inversion_feeds=int(crossed[ix].sum()),
                      top_moved_to_lower_original_score=int(top[ix].sum()),
                      paired={k:paired_delta(v[ix],users[ix]) for k,v in components.items()}) for name,ix in masks.items()}


def passes(report):
    delta=lambda k:report[k]["paired"]["official_gain"]
    return bool(delta("clean")["delta"]>=.001 and delta("clean")["ci95"][0]>0
                and all(delta(k)["delta"]>0 for k in ("early_clean","late_clean")))


def evaluate():
    s,ff,raw,build,base,masks,users=sources()
    anchored={};native={};fp={};meta={}
    # Verify every score and its origin before opening any official labels.
    for tag in TAGS:
        anchored[tag],native[tag],fp[tag],meta[tag]=verified(tag,s,raw[tag])
    y=s.col("c_target");baseline_check(s,y,base,masks)
    singles={"anchored":{},"matched_replay":{}}
    for tag in TAGS:
        replay=compare(y,native[tag],fp[tag],s,ff,masks,users)
        anchored_v=replay if meta[tag]["parity"]["exact"] else compare(y,raw[tag],anchored[tag],s,ff,masks,users)
        singles["matched_replay"][tag]=replay;singles["anchored"][tag]=anchored_v
    old_hw=build(native);new_hw=build(fp);alt=build(anchored)
    ensemble=compare(y,base,alt,s,ff,masks,users)
    matched=compare(y,old_hw,new_hw,s,ff,masks,users)
    original=ndcg_groups(y,base,s.c_off);replayed=ndcg_groups(y,old_hw,s.c_off)
    result=dict(primary=ensemble,matched_replay=matched,members=singles,source=meta,
                transfer_pass=passes(ensemble),matched_replay_pass=passes(matched),
                replay_drift={k:paired_delta((replayed-original)[ix],users[ix]) for k,ix in masks.items()},
                design="Historic raw member + (same-hidden FP32 click head minus native BF16 click head), computed in float64, then normalize each of eight members at .075. Original two stackers frozen at .20 each. Also recompute both complete same-hardware native/FP32 ensembles to expose transport differences.",
                gate="Historical anchored clean official mean delta >= .001, paired user-cluster 95% lower bound > 0, and both early and late clean deltas > 0. The matched replay and members are diagnostics on the same reused official VAL.",
                precision_scope="Only final head arithmetic changes. Hidden activations retain their native precision.",
                clean_sha=COHORT_SHA,control_per_feed_ndcg_sha=NDCG_SHA,script_sha=sha(__file__))
    write("result.json",result)
    print(result["transfer_pass"],ensemble["clean"]["paired"]["official_gain"],matched["clean"]["paired"]["official_gain"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("historical","evaluate"))
    historical() if p.parse_args().action=="historical" else evaluate()
