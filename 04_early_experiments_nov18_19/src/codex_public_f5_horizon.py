"""Match published Public next-item observation coverage on VAL, replay all ten v19b members."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import codex_f5_missing_weight_steer as sensors
import codex_v19_fp32_eval as audited
from codex_modern_stack_inputs import digest
from codex_quick_rank_screen import paired_delta
from common import Split,ndcg_groups


OUT=audited.W/"codex_public_f5_horizon_v1"
PUBLIC_END_MSK=np.datetime64("2026-09-27T11:32:00","s").astype(np.int64)


def write(name,data):
    path=OUT/name
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)


def array(name,a):
    path=OUT/(name+".npy")
    tmp=OUT/f"{name}.{os.getpid()}.tmp"
    with tmp.open("wb") as f:np.save(f,a)
    tmp.replace(path)
    return digest(a)


def read(name):
    return json.loads((OUT/name).read_text())


def coverage(block,level,rows):
    b=block[rows];f=level[rows]
    next_=np.isfinite(b[:,0]);dt=b[:,1].astype(np.float32)
    assert np.array_equal(next_,np.isfinite(dt))
    def rate(mask):
        return dict(rows=int(mask.sum()),next=float(next_[mask].mean()))
    info=dict(all=rate(np.ones(len(f),bool)),floor=rate(f<=1e-6),low=rate(f<.025),
              next_hours_quantiles=np.quantile(dt[next_],[.1,.5,.9]).tolist(),
              at_most_24h=float(np.mean(dt<=24)),finite_remaining_feed_count=bool(np.isfinite(b[:,-1]).all()))
    assert info["finite_remaining_feed_count"]
    return info


def prepare():
    t=Split("test");v=Split("val");OUT.mkdir(exist_ok=True)
    test_ts=t.col("ts").astype(np.int64)
    pub=test_ts+10800<=PUBLIC_END_MSK
    rr=np.repeat(pub,t.M)
    assert pub.sum()==8580 and rr.sum()==888896
    target_source=np.load(sensors.CACHE/"test"/"f5r.npy",mmap_mode="r")
    stats=coverage(target_source,t.col("c_f")[:,4],rr)
    target=stats["all"]["next"]
    assert abs(target-.2541815915472676)<1e-15
    # The underlying builder is unaltered and writes exclusively inside this
    # new experiment directory, including its full-horizon reconstruction check.
    with patch.object(sensors,"OUT",OUT),patch.object(sensors,"TARGET",target):
        sensors.prepare()
    r=read("prepare.json");b=np.load(OUT/"stress.npy",mmap_mode="r")
    assert r["target"]==target and digest(b)==r["stress_sha"] and abs(r["coverage"]-target)<.0002
    rs=np.ones(b.shape[0],bool);level=v.col("c_f")[:,4]
    r.update(public_test=stats,ordinary_val=coverage(np.load(sensors.CACHE/"val"/"f5r.npy",mmap_mode="r"),level,rs),
             cut_val=coverage(b,level,rs),public_boundary_msk="2026-09-27T11:32:00+03:00",
             source_sha=audited.sha(Path(__file__)),physical_builder_sha=audited.sha(Path(sensors.__file__)))
    write("prepare.json",r);write(".sensors_ready",dict(sha=r["stress_sha"],cutoff=r["cutoff"]))
    print("PUBLIC ARCHIVE",r["coverage"],r["cutoff_msk"],r["stress_sha"],flush=True)


def neural(part):
    r=read("prepare.json");stress=np.load(OUT/"stress.npy",mmap_mode="r")
    assert r["stress_sha"]==digest(stress)==read(".sensors_ready")["sha"]
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.23)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    rep=sensors.replay
    native=rep.BlindVal("val",hist_max=256,caus=1).open()
    limited=rep.BlindVal("val",hist_max=256,caus=1).open()
    slot=rep.data.CAUS_BLOCKS.index("f5r")
    initial,keep=limited.ca[slot]
    assert digest(initial)==r["regular_sha"] and limited.ca is limited.ca_sets[0]
    limited.ca[slot]=(stress,keep)
    table=rep.data.Table("val");v=Split("val");start=perf_counter();proof={}
    for tag in audited.TAGS[part::2]:
        model,_,sha,_=rep.load(tag);model.cuda().eval()
        reg=rep.nn3_train.predict(model,native,table,cells=30000,workers=0)
        np.testing.assert_array_equal(reg,rep.reference(tag,v))
        cut=rep.nn3_train.predict(model,limited,table,cells=30000,workers=0)
        assert reg.shape==cut.shape and np.isfinite(cut).all()
        proof[tag]=dict(checkpoint_sha=sha,native_sha=digest(reg),stressed_sha=array(tag+"_cut",cut),
                        changed_rows=int(np.count_nonzero(reg!=cut)))
        del model
        print("neural",tag,proof[tag]["changed_rows"],flush=True)
    write(f"neural_{part}.json",dict(tags=proof,seconds=perf_counter()-start,device=torch.cuda.get_device_name(),stress_sha=r["stress_sha"]))


def stacks():
    import codex_stack_f5_horizon as st
    r=read("prepare.json");v=Split("val");feed=v.feed_of_row();y=v.col("c_target")
    stress=np.load(OUT/"stress.npy",mmap_mode="r")
    assert digest(stress)==r["stress_sha"]==read(".sensors_ready")["sha"]
    original=np.load(sensors.CACHE/"val"/"f5r.npy",mmap_mode="r")
    archived=np.load(audited.W/"stale"/"x_f5r_val.npy",mmap_mode="r")
    np.testing.assert_array_equal(archived,original)
    start=perf_counter();old,old_proof=st.old_stack_sensor(v,r["cutoff"]);proof={}
    for name,block in (("sbl6",old),("rjl4",stress)):
        cut,info=st.trees(v,name,block,y,feed)
        assert np.isfinite(cut).all() and cut.shape==(len(feed),)
        proof[name]={**info,"stressed_sha":array(name+"_cut",cut)}
        print("trees",name,proof[name],flush=True)
    write("stacks.json",dict(trees=proof,stacks_source_sha=audited.sha(Path(st.__file__)),old_sensor_replay=old_proof,
                             stress_sha=r["stress_sha"],seconds=perf_counter()-start))


def evaluate():
    v,feed,original,_,incumbent,masks,u=audited.sources();y=v.col("c_target")
    native19=audited.baseline_check(v,y,incumbent,masks)
    r=read("prepare.json");parts=[read("neural_0.json"),read("neural_1.json")];trees=read("stacks.json")
    assert all(x["stress_sha"]==r["stress_sha"] for x in [*parts,trees])
    models={k:rec for part in parts for k,rec in part["tags"].items()}
    assert set(models)==set(audited.TAGS)
    members={}
    for name,proof in {**models,**trees["trees"]}.items():
        cut=np.load(OUT/(name+"_cut.npy"),mmap_mode="r")
        assert digest(cut)==proof["stressed_sha"]
        members[name]=audited.std(cut,v,feed)
    old_nn=sum(audited.std(original[t],v,feed) for t in audited.TAGS)/8
    new_nn=sum(members[t] for t in audited.TAGS)/8
    cut19=(sum(.075*members[t] for t in audited.TAGS)+.2*members["sbl6"]+.2*members["rjl4"])/audited.TOT
    raw19=sum(.075*audited.std(original[t],v,feed) for t in audited.TAGS)
    for k in audited.STACK:raw19+=.2*audited.std(audited.score("pred_"+k+"_val.npy"),v,feed)
    assert np.array_equal(raw19/audited.TOT,incumbent)
    scores={"v19b":native19,"v18b":ndcg_groups(y,old_nn,v.c_off),"v19b_cut":ndcg_groups(y,cut19,v.c_off),
            "v18b_cut":ndcg_groups(y,new_nn,v.c_off)}
    assert abs(scores["v18b"][masks["clean"]].mean()-.40094910142539997)<1e-12
    z={}
    contrasts={"v19b_cost":scores["v19b_cut"]-native19,"v18b_cost":scores["v18b_cut"]-scores["v18b"],
               "v19b_minus_v18b_native":native19-scores["v18b"],"v19b_minus_v18b_cut":scores["v19b_cut"]-scores["v18b_cut"]}
    contrasts["change_in_v19b_minus_v18b"]=contrasts["v19b_minus_v18b_cut"]-contrasts["v19b_minus_v18b_native"]
    for name in ("clean","early_clean","late_clean"):
        ix=masks[name]
        z[name]=dict(feeds=int(ix.sum()),means={k:float(x[ix].mean()) for k,x in scores.items()},
                     paired={k:paired_delta(x[ix],u[ix]) for k,x in contrasts.items()})
    ns=array("neural_cut",new_nn);cs=array("ensemble_cut",cut19)
    result=dict(results=z,prepare=r,network_replay=models,stack_replay=trees,neural_cut_sha=ns,
                ensemble_cut_sha=cs,network_part_seconds=[p["seconds"] for p in parts],
                scope="Public-like coverage target, same closing date on the published future VAL+TEST sensor source for all ten members. Raw history, TRAIN causal statistics, weights, folds unchanged. OOF historical offsets are reproduced from original VAL labels; contrast is diagnostic.")
    write("result.json",result);write(".ensemble_ready",dict(ensemble_cut_sha=cs,neural_cut_sha=ns,stress_sha=r["stress_sha"]))
    print("clean",z["clean"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("prepare","neural0","neural1","stacks","evaluate"))
    {"prepare":prepare,"neural0":lambda:neural(0),"neural1":lambda:neural(1),"stacks":stacks,"evaluate":evaluate}[p.parse_args().mode]()
