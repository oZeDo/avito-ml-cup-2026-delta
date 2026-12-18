"""Replace rjl4 directly inside the published v19b eight-network blend."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

from common import Split,ndcg_groups
from codex_evaluate_frozen import zs
from codex_modern_stack_eval import archive,estimates,normalize
from codex_modern_stack_inputs import PACK,W,forward_mask,off,row_ids

NETS=("g2e","g2f","g2d","g2x","g2n","g2h","g2o","g2r")
EXPECTED={"L":.4004169172297338,"G":.4005376364018204}


def ingredients(s,version):
    def z(path):
        p=np.load(W/path,mmap_mode="r")
        x=p[:,0] if p.ndim==2 else p
        assert x.shape==(s.c_off[-1],) and np.isfinite(x).all(),path
        return zs(x.astype(np.float64),s)
    neural=np.zeros(s.c_off[-1],np.float64)
    for tag in NETS:neural+=.075*z(f"nn_s5_{tag}{version}_{s.name}.npy")
    old=z(f"pred_rjl4_{s.name}.npy")
    anchor=neural+.20*z(f"pred_sbl6_{s.name}.npy")+.20*old
    return anchor,neural/.60,old


def evaluate(check_only=False):
    s=Split("val");y=s.col("c_target")
    clean=np.load(W/"x_fut_val.npy",mmap_mode="r")[s.c_off[:-1],0]<=0
    t=s.col("ts").astype(np.int64);day=(t+10800)//86400
    user=s.col("user_id").astype(np.int64);key=np.where(user>0,user,-s.col("feed_id").astype(np.int64)-1)
    masks={"all":np.ones(s.n,bool),"clean":clean,"late_half":clean&(t>np.median(t))}
    masks.update({datetime.fromtimestamp(int(d)*86400,timezone.utc).date().isoformat():clean&(day==d) for d in np.unique(day)})
    masks={k:v for k,v in masks.items() if v.any()}
    late=np.flatnonzero(forward_mask(s));rows=row_ids(s.c_off[late],s.M[late]);limits=off(s.M[late])
    def sub(x):return ndcg_groups(y[rows],x,limits)
    result={"anchor_public":.394879650926463,"raw_clean_expected":EXPECTED,"weights":{"primary":.20,"secondary":.10},
            "baseline":"8 x .075 standardized s5 networks, .20 standardized sbl6, .20 standardized rjl4.",
            "forward_limit":"Only the standalone and neural-plus-new/legacy forward models exclude all future VAL supervision. The v19b and replacement comparisons retain old VAL-tuned sbl6; the .10 comparison retains some rjl4. The user bootstrap is conditional on the fitted models.",
            "slices":{k:int(mask.sum()) for k,mask in masks.items()},"panels":{}}
    with np.load(archive("codex_cohort_families_v1.npz")) as ref:
        assert np.array_equal(s.c_off,ref["val_offsets"]) and np.array_equal(ref["val_feed_ids"],s.col("feed_id"))
        for domain in ("L","G"):
            base,neural,old=ingredients(s,domain)
            a=ndcg_groups(y,base,s.c_off)
            np.testing.assert_array_equal(a,ref["v19b_ndcg_"+domain])
            assert abs(a[clean].mean()-EXPECTED[domain])<1e-12
            print("anchor verified",domain,len(a),a[clean].mean(),flush=True)
            if check_only:continue
            for sd in (("L",) if domain=="L" else ("L","G")):
                panel="L" if domain=="L" else ("G_mixed" if sd=="L" else "G_native")
                m={"v19b":a};fwd={"v19b_context":a[late],"eight_nets":sub(neural[rows])}
                for family in ("modern","legacy"):
                    raw=np.load(PACK/family/f"oof_{sd}.npy")
                    assert raw.shape==base.shape and np.isfinite(raw).all()
                    score=zs(raw.astype(np.float64),s)
                    with np.load(PACK/family/"last_day.npz") as p:
                        assert np.array_equal(p["feeds"],late)
                        h=normalize(p["scores"][int(sd=="G")],s.M[late])
                    fwd[family]=sub(h)
                    fwd[family+"_neural20"]=sub(.8*neural[rows]+.2*h)
                    for weight in (.20,.10):
                        tag=f"{family}_{int(100*weight)}"
                        m[tag]=ndcg_groups(y,base+weight*(score-old),s.c_off)
                        fwd[tag+"_context"]=sub(base[rows]+weight*(h-old[rows]))
                diffs={k+"_minus_v19b":v-a for k,v in m.items() if k!="v19b"}
                for w in ("20","10"):diffs["modern_minus_matched_"+w]=m["modern_"+w]-m["legacy_"+w]
                fd={"standalone_modern_minus_matched":fwd["modern"]-fwd["legacy"],
                    "neural20_modern_minus_matched":fwd["modern_neural20"]-fwd["legacy_neural20"],
                    "neural20_modern_minus_eight_nets":fwd["modern_neural20"]-fwd["eight_nets"],
                    **{w+"_minus_v19b_context":fwd[w+"_context"]-a[late] for w in ("modern_20","modern_10","legacy_20","legacy_10")}}
                result["panels"][panel]={"ndcg":{k:{n:float(v[mask].mean()) for n,v in m.items()} for k,mask in masks.items()},
                                         "paired":estimates(diffs,masks,key),
                                         "forward_last_day":{"ndcg":{k:float(x[clean[late]].mean()) for k,x in fwd.items()},
                                                             "paired":estimates(fd,{"clean":clean[late]},key[late])}}
                print(panel,"clean",result["panels"][panel]["paired"]["clean"]["modern_20_minus_v19b"],flush=True)
    if not check_only:
        (PACK/"v19b_direct.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--check-anchor",action="store_true")
    evaluate(p.parse_args().check_anchor)
