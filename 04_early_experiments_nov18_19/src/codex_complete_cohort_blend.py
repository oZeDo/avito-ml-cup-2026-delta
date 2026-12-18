"""Build the first completed long-run cohort blend from 17 November, 23:30 MSK.

The two alternative pairs were already evaluated when this recipe was fixed.
Comparison on the same validation set is a development result. The component
weights and seeds are fixed before evaluating their joint prediction.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from common import Split, ndcg_groups
from codex_evaluate_frozen import boot,zs

WORK = Path("C:/Users/xkito/avito_work")
OUT = WORK/"codex_complete_cohort_blend_v1"
STANDARD = ["j2a","j2b","j2c","j2d","j2e","j2n","j2o","j2p"] + [f"j2k{i}" for i in range(11,25)]
ALTERNATIVES = {"idcg": ["cx_j2nd21","cx_j2nd22"], "large_batch":["cx_j2cells20_e","cx_j2cells20_f"]}
NAME = "sub_complete_cohorts_20261117"


def members(manifest):
    families = [(manifest["recipe"],.30),(STANDARD,.15),(ALTERNATIVES["idcg"],.075),
                (ALTERNATIVES["large_batch"],.075)]
    return [(tag,w/len(tags)) for tags,w in families for tag in tags]


def file_sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as source:
        for block in iter(lambda:source.read(8<<20),b""):
            h.update(block)
    return h.hexdigest()


def get_score(tag, split, suffix, neural=True):
    name=f"nn_{tag}{suffix}_{split}.npy" if neural else f"pred_{tag}_{split}.npy"
    p=np.load(WORK/name,mmap_mode="r")
    return p[:,0] if p.ndim==2 else p


def blend(dataset, split, version, manifest, record):
    total=np.zeros(dataset.c_off[-1],np.float64)
    for tag,weight in members(manifest)+list(manifest["stackers"].items()):
        neural=tag not in manifest["stackers"]
        p=get_score(tag,split,version,neural)
        if neural and tag in sum(ALTERNATIVES.values(),[]):
            training=json.loads((WORK/f"nn_{tag}_log.json").read_text())
            expected=45180 if tag.startswith("cx_j2cells20") else 88398
            assert training["final"]["step"]==expected and training["args"]["tag"]==tag
        assert p.shape==total.shape and np.isfinite(p).all(),tag
        total+=weight*zs(p.astype(np.float64),dataset)
        file=f"nn_{tag}{version}_{split}.npy" if neural else f"pred_{tag}_{split}.npy"
        record[file]=file_sha(WORK/file)
    return total


def public_reference(v,domain):
    # v19b is the confirmed Public anchor. Its networks and the same two
    # stackers carry exactly the documented original weights.
    value=np.zeros(v.c_off[-1],np.float64)
    for tag in ["g2e","g2f","g2d","g2x","g2n","g2h","g2o","g2r"]:
        value+=.075*zs(get_score("s5_"+tag,"val",domain).astype(np.float64),v)
    for tag in ("sbl6","rjl4"):
        value+=.2*zs(get_score(tag,"val",domain,False).astype(np.float64),v)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    build=parser.parse_args().build
    manifest=json.loads((ROOT/"server/codex_all35_manifest.json").read_text())
    assert len(manifest["recipe"])==35 and manifest["stackers"]=={"sbl6":.2,"rjl4":.2}
    expected=json.loads((WORK/"codex_j2_full_cohort/expanded_manifest.json").read_text())
    assert expected["j2"]==STANDARD
    v=Split("val")
    y=v.col("c_target")
    clean=np.load(WORK/"x_fut_val.npy",mmap_mode="r")[v.c_off[:-1],0]<=0
    uid=v.col("user_id").astype(np.int64)
    keys=np.where(uid,uid,-v.col("feed_id").astype(np.int64)-1)
    masks={"clean":clean,"late_half":clean & (v.col("ts")>np.median(v.col("ts")))}
    OUT.mkdir(exist_ok=True)
    report={"name":NAME,"neural_members":members(manifest),"stackers":manifest["stackers"],
            "sources":{},"results":{},"public_ndcg":None,
            "protocol":"Uses both previously evaluated complete alternative pairs (count weighting and batch size); joint weights fixed before combined evaluation."}
    for domain, metric in [("L","expected_ordinary_clean"),("G","expected_gap_clean")]:
        score=blend(v,"val",domain,manifest,report["sources"])
        result=ndcg_groups(y,score,v.c_off)
        incumbent=ndcg_groups(y,np.load(WORK/"baseline_exports_20261117"/f"frozen_{domain}.npy"),v.c_off)
        assert abs(incumbent[clean].mean()-manifest[metric])<1e-8
        anchor=ndcg_groups(y,public_reference(v,domain),v.c_off)
        comparisons={}
        for name,mask in masks.items():
            comparisons[name] = dict(zip(("vs_incumbent","vs_v19b"),boot(
                [result-incumbent,result-anchor],mask,keys,3000,20261117)))
        report["results"][domain]={"clean":result[clean].mean(),"anchor":anchor[clean].mean(),
                                   "incumbent":incumbent[clean].mean(),"comparisons":comparisons}
        np.save(OUT/f"feed_ndcg_{domain}.npy",result)
    print(json.dumps(report["results"],indent=2),flush=True)
    if build:
        import polars as pl
        from fk_rule import apply_fut
        path=ROOT/"submissions"/(NAME+".parquet")
        assert not path.exists()
        t=Split("test")
        scores=blend(t,"test","L",manifest,report["sources"])
        scores=apply_fut(scores,"test",verbose=True)
        scores=(scores+1e-5*np.random.default_rng(0).random(len(scores))).astype(np.float32)
        sub=pl.DataFrame({"feed_id":t.col("feed_id")[t.feed_of_row()],"item_id":t.col("c_item"),"score":scores})
        sample=pl.read_parquet(ROOT/"competition/competition/sample_submission.parquet")
        pairs=["feed_id","item_id"]
        assert sub.schema==sample.schema and len(sub)==len(sample) and np.isfinite(scores).all()
        sub=sample.select(pairs).join(sub,on=pairs,how="left",validate="1:1",maintain_order="left")
        assert sub["score"].null_count()==0
        temp=path.with_suffix(".partial.parquet")
        sub.write_parquet(temp,compression="zstd")
        check=pl.read_parquet(temp)
        assert check.schema==sample.schema and check.select(pairs).equals(sample.select(pairs))
        assert check["score"].is_finite().all() and check["score"].null_count()==0
        temp.replace(path)
        report["file"]={"path":str(path),"sha256":file_sha(path),"rows":len(sub),"feeds":t.n}
    (OUT/"comparison.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
