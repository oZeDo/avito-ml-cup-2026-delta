"""Replay the 13 physical v20a members under two label-blind common archive cutoffs."""
import argparse
import ast
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import codex_v19_fp32_head as replay
from codex_exact18_family_eval import std
from codex_modern_stack_inputs import digest
from codex_quick_rank_screen import paired_delta
from codex_v19_fp32_eval import sources,baseline_check
from common import Split,ndcg_groups

W=replay.W
C=Path("E:/avito/cache_causal")
SUB=Path("E:/avito/submissions")
OUT=W/"codex_v20a_horizons_v1"
SENS={"public":W/"codex_public_f5_horizon_v1","private":W/"codex_f5_missing_weight_steer_v1"}
TARGET={"public":225941/888896,"private":296683/2015910}
ANCHORS={"public":SENS["public"]/"ensemble_cut.npy","private":W/"codex_f5_ensemble_horizon_v1"/"ensemble_cut.npy"}
BASE=("uk_c","oc_c","fs_c","tm_c")
NAMES=("f5n_d","f5n_dt","f5n_rel","f5p_d","f5p_dt","f5p_rel","f5l_d","f5l_dt","f5max_d",
       "f5min_d","f5_nlater","f5_nearlier","f5n_up_s","f4n_d","f5n_slope","f5_atmin","f5n_frommin",
       "f5n2_d","fa_6h","fa_24h","fa_48h","fa_total")


def read(path):
    return json.loads(path.read_text())


def write(path,x):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(path)


def recipe():
    receipt=SUB/"sub_v20a_two_families.txt"
    m=ast.literal_eval(receipt.read_text().splitlines()[0].removeprefix("members: "))
    members={t.removeprefix("nn:").removesuffix("L"):w for t,w in m}
    assert len(members)==13 and sorted(members.values())==[.05]*10+[.1667]*3
    assert all(("nn:"+t+"L",w) in m for t,w in members.items())
    return members


def source(tag):
    a=np.load(W/f"nn_{tag}L_val.npy",mmap_mode="r")
    return np.ascontiguousarray(a[:,0] if a.ndim==2 else a)


def score(shard,public,tags=None,sensor_for=None):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.31)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    v=Split("val")
    table=replay.data.Table("val")
    phases=("public",) if public else ("native","private")
    packs={m:read(SENS[m]/"prepare.json") for m in phases if m!="native"}
    changes={m:np.load(SENS[m]/"stress.npy",mmap_mode="r") for m in packs}
    for m,b in packs.items():
        assert digest(changes[m])==b["stress_sha"] and abs(b["coverage"]-TARGET[m])<.0002
    owned=tags is None
    tags=list(recipe())[shard::8] if owned else tags
    assert tags
    for tag in tags:
        sensor=sensor_for[tag] if sensor_for is not None else ("f5q" if tag.startswith("j2") else "f5r")
        assert sensor in ("f5q","f5r")
        root=C/"all5" if sensor=="f5q" else C
        with patch.multiple(replay.data,CAUS=str(root),CAUS_EXTRA=[sensor], CAUS_BLOCKS=(*BASE,sensor),
                            CAUS_STATS=str(W/f"caus_stats_{sensor}.npy")):
            f=W/f"nn_{tag}_last.pt"
            ck=torch.load(f,map_location="cpu",weights_only=True)
            cfg=ck["args"];log=read(W/f"nn_{tag}_log.json")
            assert cfg==log["args"] and cfg["tag"]==tag and cfg["caus"] and cfg["arch"]=="v3"
            assert ck["step"]==log["final"]["step"] and cfg["ema"]>0 and cfg["hist_max"]==256
            if owned:assert cfg["feeds"]==("d5s1" if sensor=="f5q" else "devs1")
            assert not cfg.get("val_mix")
            names=read(root/"val"/(sensor+"_names.json"))
            assert tuple(names)==NAMES and replay.data.caus_dim()==139
            net,_=replay.construct_exact_cpu(replay.capture_args(["--tag",tag])|cfg)
            net.load_state_dict(ck["model"],strict=True)
            scale=np.stack([ck["model"][k].numpy() for k in ("c_mu","c_sd")])
            assert scale.shape==(2,139)
            net.cuda().eval()
            reader=replay.BlindVal("val",hist_max=cfg["hist_max"],caus=1).open()
            old,keep=reader.ca[4]
            assert reader.ca is reader.ca_sets[0] and np.array_equal(keep,np.arange(22))
            original=digest(old)
            assert original==digest(np.load(C/"val/f5r.npy",mmap_mode="r"))
            dest=OUT/tag;dest.mkdir(exist_ok=True,parents=True)
            ref=source(tag)
            common=dict(checkpoint_sha=replay.sha(f),reference_sha=digest(ref),sensor=sensor,
                        step=ck["step"],scale_sha=digest(scale),ordinary_sensor_sha=original,
                        feed_sha=digest(v.col("feed_id")),item_sha=digest(v.col("c_item")))
            for mode in phases:
                if mode!="native":
                    assert packs[mode]["regular_sha"]==original
                    reader.ca[4]=(changes[mode],keep)
                a=replay.nn3_train.predict(net,reader,table,cells=30000,workers=0)
                assert a.shape==ref.shape and a.dtype==np.float32 and np.isfinite(a).all()
                if mode=="native":
                    meta=dict(parity=replay.parity(a,ref,v.c_off))
                else:
                    meta=dict(sensor_sha=packs[mode]["stress_sha"],cutoff=packs[mode]["cutoff"],
                              coverage=packs[mode]["coverage"])
                np.save(dest/(mode+".npy"),a)
                write(dest/(mode+".json"),dict(**common,**meta,score_sha=digest(a)))
                print(tag,mode,meta,flush=True)
            del net,reader,ck


def combine(mode):
    members=recipe()
    val=Split("val");rows=val.feed_of_row()
    out=np.zeros(len(rows),np.float64)
    proof={}
    for t,w in members.items():
        p=OUT/t/f"{mode}.npy"
        m=read(p.with_suffix(".json"))
        pred=np.load(p,mmap_mode="r")
        assert digest(pred)==m["score_sha"] and m["item_sha"]==digest(val.col("c_item"))
        out+=w*std(pred,val,rows);proof[t]=m
    out/=sum(members.values())
    np.save(OUT/f"{mode}.npy",out)
    write(OUT/f"{mode}.json",dict(members=proof,weights=members,denominator=sum(members.values()),
                                  score_sha=digest(out),item_sha=digest(val.col("c_item"))))


def evaluate():
    from codex_three_parquet_forensics import original
    v,rows,_,_,base,masks,users=sources()
    native=original("v20a",v)
    scores={m:np.load(OUT/f"{m}.npy",mmap_mode="r") for m in ("native","public","private")}
    for m,a in scores.items():assert digest(a)==read(OUT/f"{m}.json")["score_sha"]
    replay_native=scores.pop("native")
    anchor={m:np.load(p,mmap_mode="r") for m,p in ANCHORS.items()}
    assert all(a.shape==native.shape and np.isfinite(a).all() for a in anchor.values())
    y=v.col("c_target"); nd0=baseline_check(v,y,base,masks)
    vectors=dict(native_v19b=nd0,native_v20a=ndcg_groups(y,native,v.c_off),
                 replay_v20a=ndcg_groups(y,replay_native,v.c_off))
    for m in scores:
        vectors[m+"_v20a"]=ndcg_groups(y,scores[m],v.c_off)
        vectors[m+"_v19b"]=ndcg_groups(y,anchor[m],v.c_off)
    domains={}
    for name in ("clean","early_clean","late_clean"):
        z=masks[name]
        panels={}
        for m in ("native","public","private"):
            a,b=vectors[m+"_v20a"],vectors[m+"_v19b"]
            panels[m]=dict(v20a=float(a[z].mean()),v19b=float(b[z].mean()),
                           contrast=paired_delta((a-b)[z],users[z]),
                           change_in_contrast=paired_delta((a-b-vectors["native_v20a"]+nd0)[z],users[z]))
        domains[name]=panels
    gold=OUT/"physical_replay.json"
    receipt=read(gold)
    assert receipt["golden"]["v20a"]["equal_float32_rows"]==2904806
    assert receipt["golden"]["v20a"]["different_rank_positions"]==0
    f=OUT/"feed_metrics.npz"
    np.savez_compressed(f,**vectors,**{k:masks[k] for k in domains},user=users,feed_id=v.col("feed_id"))
    write(OUT/"result.json",dict(domains=domains,physical_test_replay=receipt["golden"]["v20a"],
          parquet=receipt["files"]["v20a"],weights=recipe(),receipt_sha=replay.sha(SUB/"sub_v20a_two_families.txt"),
          native_worst_score_diff=float(np.abs(replay_native-native).max()),
          native_changed_feed_ndcg=int((vectors["replay_v20a"]!=vectors["native_v20a"]).sum()),
          actual_public_delta=.39456233291396325-.394879650926463,feed_metrics_sha=replay.sha(f),
          sensor_audit={m:read(OUT/f"audit_{m}.json") for m in SENS},
          anchor_sha={m:digest(a) for m,a in anchor.items()},cause="Two fixed availability levels on official VAL, using all 13 unchanged weighted networks. This diagnostic conditions on cutoff and does not estimate hidden TEST outcomes."))
    print("RESULT",domains["clean"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("score","combine","evaluate","audit"))
    ap.add_argument("arg",nargs="?");ap.add_argument("--public",action="store_true")
    a=ap.parse_args()
    if a.action=="score":score(int(a.arg),a.public)
    elif a.action=="combine":combine(a.arg)
    elif a.action=="evaluate":evaluate()
    else:
        from codex_v20a_sensor_audit import audit
        audit(a.arg)
