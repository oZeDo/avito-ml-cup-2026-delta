"""Fixed 10% of a pure TRAIN LightGBM inside v19b, plus a label-forward native check."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

from common import Split, ndcg_groups
from codex_quick_rank_screen import paired_delta
from codex_evaluate_frozen import zs
from codex_v19_fp32_eval import NDCG_SHA, sources
from codex_recent_embedding_residual import population


W=Path("C:/Users/xkito/avito_work")
ARCHIVE=W/"baseline_exports_20261117"
OUT=Path("E:/avito/server_results")
SHARE=.10
TAGS=("f3a","f3b","f3c")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def file_sha(p):
    with p.open("rb") as fp:return hashlib.file_digest(fp,"sha256").hexdigest()


def candidate_features(s):
    names=["f1","f2","f3","f4","f5","cat"]+json.loads((Path(s.d)/"fh_names.json").read_text())
    h=np.load(Path(s.d)/"fh.npy",mmap_mode="r")
    assert len(names)==73 and h.shape==(s.c_off[-1],67)
    x=np.empty((len(h),len(names)),np.float32)
    x[:,:5]=s.col("c_f")
    x[:,5]=s.col("c_cat")
    x[:,6:]=h
    return names,x


def run():
    t0=perf_counter()
    s=Split("val")
    tr=Split("train")
    fit=np.load(W/"train_s1_feeds.npy")
    assert len(fit)==len(np.unique(fit))==300000 and tr.M[fit].sum()==23553008
    assert tr.col("ts")[fit].max()<s.col("ts").min()
    model_path=W/"lgb_s1_nobias.txt"
    booster=lgb.Booster(model_file=str(model_path))
    names,x=candidate_features(s)
    assert booster.num_trees()==800 and booster.feature_name()==names
    # Original exp_train2val.py applies the native binary probability.
    tab=booster.predict(x,num_iteration=800,num_threads=4,raw_score=False)
    del x
    assert (tab>0).all() and (tab<1).all()
    tree=zs(tab,s)
    _,_,_,_,base,baseline_masks,_=sources()
    rawnet=np.zeros_like(base)
    members={}
    for tag in TAGS:
        p=W/f"nn_{tag}_val_last.npy"
        pred=np.load(p,mmap_mode="r")
        meta=json.loads((W/f"nn_{tag}_log.json").read_text())["args"]
        assert meta["feeds"]=="full" and not any(meta.get(k) for k in ("init","caus","val_mix","distill"))
        assert pred.shape[0]==s.c_off[-1] and np.isfinite(pred[:,0]).all()
        rawnet+=zs(pred[:,0].astype(np.float64),s)/len(TAGS)
        members[tag]=file_sha(p)
    scores=dict(v19b=base,v19b_tree10=(1-SHARE)*base+SHARE*tree,v19b_neural10=(1-SHARE)*base+SHARE*rawnet,
                neural=rawnet,neural_tree10=(1-SHARE)*rawnet+SHARE*tree,tree=tree)
    source,held,meta=population(s)
    clean=np.load(W/"x_fut_val.npy",mmap_mode="r")[s.c_off[:-1],0]<=0
    source=source[clean[source]]
    u=s.col("user_id")
    users=np.where(u>0,u,-1-s.col("feed_id").astype(np.int64))
    assert not np.intersect1d(users[source],users[held]).size
    seals={k:digest(v) for k,v in scores.items()}
    # No model or weight selection on official labels. All predictions are now frozen.
    y=s.col("c_target")
    nd={k:ndcg_groups(y,v,s.c_off) for k,v in scores.items()}
    with np.load(ARCHIVE/"codex_cohort_families_v1.npz") as ref:
        assert np.array_equal(ref["val_offsets"],s.c_off) and np.array_equal(ref["val_clean"],clean)
        assert np.array_equal(ref["v19b_ndcg_L"],nd["v19b"])
        assert np.array_equal(ref["val_item_ids"],s.col("c_item"))
    assert np.array_equal(clean,baseline_masks["clean"]) and digest(nd["v19b"])==NDCG_SHA
    assert abs(nd["v19b"][clean].mean()-.4004169172297338)<1e-12
    pairs=[("v19b_tree10","v19b"),("v19b_tree10","v19b_neural10"),("neural_tree10","neural"),("v19b_neural10","v19b")]
    measure={}
    for k,ix in (("september24_clean_disjoint",held),("september22_clean_disjoint",source),("all_clean",np.flatnonzero(clean))):
        measure[k]=dict(feeds=len(ix),users=len(np.unique(users[ix])),rows=int(s.M[ix].sum()),
            ndcg={tag:float(z[ix].mean()) for tag,z in nd.items()},
            paired={a+"_minus_"+b:paired_delta((nd[a]-nd[b])[ix],users[ix]) for a,b in pairs})
    f=OUT/"independent_tree_v19b_feeds_20261118.npz"
    np.savez_compressed(f,feed_index=np.arange(s.n),feed_id=s.col("feed_id"),user_key=users,
                        sep22=source,sep24=held,clean=clean,**nd)
    report=dict(design="Fixed, predeclared 10% on feed-standardized native LightGBM binary probabilities; same-share native comparator is the unretuned mean of F3a/b/c standardized logits. Main effect is Sep24 clean; drop shared known Sep22 users; user cluster sandwich 95% CIs conditional on fixed models and this day. No validation weight fit.",
        provenance=dict(tree=file_sha(model_path),fit_feeds_sha=digest(fit),fit_feeds=len(fit),fit_rows=int(tr.M[fit].sum()),
            fit_latest=int(tr.col("ts")[fit].max()),earliest_val=int(s.col("ts").min()),features=names,
            fit_script_sha=file_sha(Path("src/exp_train2val.py")),features_script_sha=file_sha(Path("src/feats_hist.py")),
            local_fh_sha=file_sha(Path(s.d)/"fh.npy"),tree_rounds=booster.num_trees(),matched_sha=members,
            tree_probability_sha=digest(tab),score_sha=seals),population=meta,metrics=measure,
        limitation="Exact v19b contains 40% frozen OOF stackers exposed to different Sep24 validation folds. The complementary F3a/b/c versus F3a/b/c+tree contrast and the tree itself have no official validation label fitting or future-history features. Feature archive contains only current feed candidates and its released past history. The legacy clean mask is evaluator-only.",
        previous="g_lr_pos and g_fs use transductive fs columns from VAL/TEST exposures and histories. exp2 selects its iteration on all VAL. The stronger b1/b2/b3 and legacy rjl4/sbl6 consume neural scores. The independent lgb_s1_nobias was saved after all 800 TRAIN-only updates.",
        feed_metrics_file=str(f),feed_metrics_sha=file_sha(f),seconds=perf_counter()-t0)
    path=OUT/"independent_tree_v19b_20261118.json"
    path.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(measure["september24_clean_disjoint"]),flush=True)


if __name__=="__main__":
    run()
