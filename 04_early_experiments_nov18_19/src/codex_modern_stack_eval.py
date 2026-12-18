"""Fixed replacement of rjl4 on two incumbents; ordinary, stale, per-day and strict forward diagnostics."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from common import Split, ndcg_groups
from codex_evaluate_frozen import boot,zs
from codex_modern_stack_inputs import PACK,TAGS,W,off,row_ids,forward_mask

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"server"))
from codex_coverage_weighted_blend import combine


def archive(name):
    for d in (W,W/"baseline_exports_20261117"):
        if (d/name).exists():return d/name
    raise FileNotFoundError(name)


def estimates(diffs, masks, keys):
    return {name:dict(zip(diffs,boot(list(diffs.values()),mask,keys,3000,20261118)))
            for name,mask in masks.items() if mask.any()}


def normalize(raw,lengths):
    limits=off(lengths);fr=np.repeat(np.arange(len(lengths)),lengths)
    center=raw.astype(np.float64)-(np.add.reduceat(raw.astype(np.float64),limits[:-1])/lengths)[fr]
    return center/(np.sqrt(np.add.reduceat(center*center,limits[:-1])/lengths)[fr]+1e-9)


def main():
    v=Split("val"); y=v.col("c_target")
    clean=np.load(W/"x_fut_val.npy",mmap_mode="r")[v.c_off[:-1],0]<=0
    u=v.col("user_id").astype(np.int64); keys=np.where(u>0,u,-v.col("feed_id").astype(np.int64)-1)
    day=(v.col("ts").astype(np.int64)+10800)//86400
    masks={"clean":clean,"late_half":clean & (v.col("ts")>np.median(v.col("ts")))}
    masks.update({datetime.fromtimestamp(int(d)*86400,timezone.utc).date().isoformat():clean & (day==d) for d in np.unique(day)})
    masks={k:mask for k,mask in masks.items() if mask.any()}
    def previous(tag):
        a=np.load(W/f"pred_{tag}_val.npy")
        return zs((a[:,0] if a.ndim==2 else a).astype(np.float64),v)
    rjl=previous("rjl4"); sbl=previous("sbl6")
    external=previous("cx_joint_normal") if (W/"pred_cx_joint_normal_val.npy").exists() else None
    report=dict(replacement_share=.20,old_new_share=.10,
                counts={k:int(mask.sum()) for k,mask in masks.items()},
                forward_boundary="Midnight MSK of last date with >=1000 feeds, through end of validation. Chosen from timestamps/counts before reading outcomes.",
                primary="Replace the ordinary rjl4 component in frozen and coverage. G_mixed keeps the ordinary new stack, G_native uses predictions from the same OOF models with gap network inputs.",
                public={"v19b":.394879650926463,"coverage_weighted":.3945531176},
                limitations="S1 exposure flags are inferred. Neural and tree f5q/f5r sensors include label-free appearances after each impression. Old rjl4 used fold-global calibration and iteration selection. Source VAL is reused. Only final-day stack and neural-only blends have strictly prior labels.",
                panels={})
    store=dict(clean=clean,user_key=keys,day=day)
    with np.load(archive("codex_cohort_families_v1.npz")) as pack,np.load(archive("codex_fullcoverage_pair_v1.npz")) as full:
        md=json.loads(pack["manifest_utf8"].tobytes())
        assert np.array_equal(pack["val_offsets"],v.c_off) and np.array_equal(pack["val_feed_ids"],v.col("feed_id"))
        assert np.array_equal(pack["val_target"],y) and str(full["val_keys_sha"])==md["row_keys"]["val"]
        for panel,version,stack_version in (("L","L","L"),("G_mixed","G","L"),("G_native","G","G")):
            historical=np.load(W/"baseline_exports_20261117"/f"frozen_{version}.npy")
            coverage=combine(pack[version+"val"],full[version+"val"])
            v19=pack["v19b_ndcg_"+version]
            tree={f:zs(np.load(PACK/f/f"oof_{stack_version}.npy").astype(np.float64),v) for f in TAGS}
            measure=lambda score:ndcg_groups(y,score,v.c_off)
            baseline={"frozen":historical,"coverage":coverage}
            metrics={"v19b":v19,"rjl4":measure(rjl),**{k:measure(x) for k,x in tree.items()}}
            if external is not None:metrics["existing_joint_normal"]=measure(external)
            diff={"new_stack_minus_matched":metrics["modern"]-metrics["legacy"]}
            for name,b in baseline.items():
                metrics[name]=measure(b)
                for f,weight in (("modern",.2),("modern",.1),("legacy",.2)):
                    label=f"{name}_{f}_{int(weight*100)}"
                    metrics[label]=measure(b+weight*(tree[f]-rjl))
                    diff[label+"_minus_base"]=metrics[label]-metrics[name]
                    if f=="modern":
                        diff[label+"_minus_v19b"]=metrics[label]-v19
                diff[name+"_modern_minus_matched"]=metrics[name+"_modern_20"]-metrics[name+"_legacy_20"]
            if panel=="L":
                assert abs(metrics["coverage"][clean].mean()-.40216848343208006)<1e-8
            late=np.flatnonzero(forward_mask(v)); rr=row_ids(v.c_off[late],v.M[late])
            ylate=y[rr]; last_off=off(v.M[late]); sub=lambda score:ndcg_groups(ylate,score,last_off)
            # Remove both legacy trees to make the blend free of late VAL supervision.
            net=(historical-.2*(rjl+sbl))/.6
            fw={"neural_only":sub(net[rr]),"v19b_context":v19[late]}
            for f in TAGS:
                with np.load(PACK/f/"last_day.npz") as a:
                    assert np.array_equal(a["feeds"],late)
                    z=normalize(a["scores"][0 if stack_version=="L" else 1],v.M[late])
                fw[f]=sub(z);fw[f+"_neural20"]=sub(.8*net[rr]+.2*z)
                fw[f+"_frozen20_context"]=sub(historical[rr]+.2*(z-rjl[rr]))
                fw[f+"_coverage20_context"]=sub(coverage[rr]+.2*(z-rjl[rr]))
            fd={"modern_minus_matched":fw["modern"]-fw["legacy"],
                "neural20_modern_minus_matched":fw["modern_neural20"]-fw["legacy_neural20"],
                "neural20_modern_minus_neural":fw["modern_neural20"]-fw["neural_only"],
                "coverage20_modern_minus_v19b_context":fw["modern_coverage20_context"]-fw["v19b_context"]}
            report["panels"][panel]={"ndcg":{k:{key:float(x[mask].mean()) for key,x in metrics.items()} for k,mask in masks.items()},
                                     "comparisons":estimates(diff,masks,keys),
                                     "forward_last_day":{"ndcg":{k:float(x[clean[late]].mean()) for k,x in fw.items()},
                                                         "comparisons":estimates(fd,{"clean":clean[late]},keys[late])}}
            store.update({panel+"_"+k:x for k,x in metrics.items()})
            print(panel,"modern full replacement",report["panels"][panel]["ndcg"]["clean"]["coverage_modern_20"],
                  "forward standalone delta",fd["modern_minus_matched"][clean[late]].mean(),flush=True)
    np.savez_compressed(PACK/"metrics.npz",**store)
    (PACK/"comparison.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":main()
