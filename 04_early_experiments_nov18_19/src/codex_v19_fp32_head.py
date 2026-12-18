"""Score the eight original v19b EMA networks with native and FP32 click heads on identical hidden tensors."""
import argparse
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

os.environ.update(AVITO_CAUS="E:/avito/cache_causal",CAUS_EXTRA="f5r",AVITO_TEACHER="",AVITO_LAG="5")
import numpy as np
import torch
import nn3_data as data
import nn3_train
from common import Split
from codex_ndcgw_train import capture_args,sha
from codex_ndcgw_full_train import construct_exact_cpu
from codex_modern_stack_inputs import digest
from codex_weekend_cut13_prepare import WORK
import json

W=WORK
OUT=W/"codex_v19_fp32_head_v1"
TAGS=tuple("s5_g2"+i for i in "efdxnhor")
COLUMNS=["native","fp32_head"]


class BlindVal(data.Feeds):
    def open(self):
        if self.S is not None:return self
        # Retain the original row order and VAL sensor reader. Its trainer normally
        # opens c_target for metrics; scoring here supplies only a placeholder.
        col=Split.col
        def fields(ds,key):
            if key=="c_target":return np.empty(0,np.int8)
            if key=="c_pos":raise RuntimeError("Official scoring attempted to read display positions")
            return col(ds,key)
        with patch.object(Split,"col",fields):
            super().open()
        self.c["tgt"]=self.c["pos"]=None
        return self

    def cpu_batch(self,ids,seed=0):
        b=super().cpu_batch(ids,seed)
        if {"pos","y","last","tz"}&b.keys():raise RuntimeError("Label field in official scorer")
        return b


class PrecisionHead(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
        self.pair=None
        self.calls=0
        self.hidden_dtype=None

    def capture(self,module,inputs,native):
        assert self.pair is None and len(inputs)==1 and native.dtype==torch.bfloat16
        hidden=inputs[0]
        self.hidden_dtype=str(hidden.dtype)
        # Iterate the children to avoid invoking the enclosing Sequential's hook
        # recursively. The hidden tensor and weights are from this native forward.
        allow=torch.backends.cuda.matmul.allow_tf32
        try:
            if allow:torch.backends.cuda.matmul.allow_tf32=False
            with torch.autocast("cuda",enabled=False):
                v=hidden.float()
                for layer in module:v=layer(v)
        finally:
            if allow:torch.backends.cuda.matmul.allow_tf32=True
        assert v.dtype==torch.float32 and v.shape==native.shape
        self.pair=(native,v);self.calls+=1

    def forward(self,b):
        s,_=self.model(b)
        original,precise=self.pair
        self.pair=None
        assert s.data_ptr()==original.data_ptr() and original.shape==(*s.shape,1)
        return s,precise


def parity(native,ref,offsets):
    if np.array_equal(native,ref):
        return dict(exact=True,pearson=1.,rmse=0.,max_abs=0.,top1_or_tie=1.,row_equal_fraction=1.)
    err=native.astype(np.float64)-ref
    best=np.maximum.reduceat(ref,offsets[:-1])
    pick=np.fromiter((lo+native[lo:hi].argmax() for lo,hi in zip(offsets,offsets[1:])),np.int64)
    r=dict(exact=False,pearson=float(np.corrcoef(native,ref)[0,1]),rmse=float(np.sqrt(np.mean(err*err))),
           max_abs=float(np.abs(err).max()),top1_or_tie=float(np.mean(ref[pick]==best)),row_equal_fraction=float(np.mean(native==ref)))
    assert r["pearson"]>=.9998 and r["rmse"]<=.035 and r["top1_or_tie"]>=.985,r
    return r


def reference(tag,v):
    p=W/f"nn_{tag}L_val.npy"
    raw=np.load(p,mmap_mode="r")
    assert raw.shape==(v.c_off[-1],3) and raw.dtype==np.float32
    x=np.ascontiguousarray(raw[:,0])
    assert np.isfinite(x).all() and ((x.view(np.uint32)&65535)==0).all()
    return x


def load(tag):
    f=W/f"nn_{tag}_last.pt"
    ck=torch.load(f,map_location="cpu",weights_only=True)
    log=json.loads((W/f"nn_{tag}_log.json").read_text())
    cfg=ck["args"];assert cfg==log["args"] and cfg["tag"]==tag and cfg["arch"]=="v3" and cfg["feeds"]=="devs1"
    assert ck["step"]==log["final"]["step"]==11733 and cfg["ema"]==.9995 and cfg["rtok"]==1 and not any(cfg.get(k) for k in ("chead","dcn","auxp"))
    assert data.CAUS_EXTRA==["f5r"] and cfg["caus"]==1 and cfg["init"]==tag.removeprefix("s5_")
    assert cfg["hist_max"]==256 and cfg["d"]==160 and data.caus_dim()==139
    scale=np.load(data.CAUS_STATS)
    saved_scale=np.stack([ck["model"][k].numpy() for k in ("c_mu","c_sd")])
    assert saved_scale.shape==scale.shape==(2,139) and np.isfinite(saved_scale).all() and (saved_scale[1]>0).all()
    model,_=construct_exact_cpu(capture_args(["--tag",tag])|cfg)
    model.load_state_dict(ck["model"],strict=True)
    layers=list(model.out)
    assert tuple(type(layer) for layer in layers)==(torch.nn.Linear,torch.nn.GELU,torch.nn.Linear)
    assert layers[-1].out_features==1 and all(p.dtype==torch.float32 for p in model.out.parameters())
    return model.eval(),cfg,sha(f),dict(checkpoint_scale_sha=digest(saved_scale),
                                       external_scale_max_abs_difference=float(np.max(np.abs(saved_scale-scale))))


def sources():
    return {f:sha(Path(__file__).with_name(f)) for f in ("codex_v19_fp32_head.py","nn3_data.py","nn3_train.py",
            "nn3_model.py","nn3_arch.py","nn_model.py","codex_ndcgw_full_train.py")}


def run(tag,smoke=False):
    start=time.perf_counter();torch.set_num_threads(2)
    # Original official L files were copied from nn3_train final evaluation, which
    # set TF32 on. Only the FP32 head callback temporarily disables it.
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    v=Split("val");r=reference(tag,v)
    assert v.n==14423 and v.c_off[-1]==1389971
    model,cfg,cksha,scale_info=load(tag)
    base=dict(tag=tag,columns=COLUMNS,checkpoint_sha=cksha,reference_sha=digest(r),
              feed_sha=digest(v.col("feed_id")),item_sha=digest(v.col("c_item")),offsets_sha=digest(v.c_off),
              scaler_sha=sha(data.CAUS_STATS),seed=cfg["seed"],source=sources(),**scale_info)
    dest=OUT/tag
    if not smoke and dest.exists():
        old=json.loads((dest/"sealed.json").read_text())
        assert all(old[k]==x for k,x in base.items()) and old["score_sha"]==digest(np.load(dest/"scores.npy",mmap_mode="r"))
        print("Reused verified",tag,flush=True);return
    m=PrecisionHead(model.cuda()).eval();hook=m.model.out.register_forward_hook(m.capture)
    try:
        reader=BlindVal("val",hist_max=256,caus=1)
        table=data.Table("val")
        query=None
        if smoke:
            # Use exactly one original batch without reselection or arbitrary shape changes.
            query=data.make_batches(v.M,np.arange(v.n),30000,False,0,384)[0]
        p=nn3_train.predict(m,reader,table,query,cells=30000,aux=True,workers=0)
    finally:hook.remove()
    assert m.pair is None and np.isfinite(p).all() and p.dtype==np.float32
    if smoke:
        from codex_modern_stack_inputs import row_ids,off
        q=np.sort(query);rr=row_ids(v.c_off[q],v.M[q]);r=r[rr];offsets=off(v.M[q])
    else:offsets=v.c_off
    assert p.shape==(len(r),2) and p[:,0].shape==r.shape and m.calls>=1
    native=np.ascontiguousarray(p[:,0]);fp=np.ascontiguousarray(p[:,1])
    assert ((native.view(np.uint32)&65535)==0).all() and np.mean((fp.view(np.uint32)&65535)!=0)>.95
    audit=parity(native,r,offsets)
    d=fp.astype(np.float64)-native;c_rmse=float(np.sqrt(np.mean(d*d)))
    assert 0<c_rmse<.1
    md=dict(base,shape=list(p.shape),score_sha=digest(p),native_sha=digest(native),fp32_sha=digest(fp),parity=audit,
            hidden_dtype=m.hidden_dtype,batches=m.calls,head_correction_rmse=c_rmse,
            replay_drift_over_head_correction=audit["rmse"]/c_rmse,
            native_unique=int(len(np.unique(native))),precise_unique=int(len(np.unique(fp))),
            seconds=round(time.perf_counter()-start,2),peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30,
            device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    if not smoke:
        OUT.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUT,prefix=tag+"_writing_") as tmp:
            stage=Path(tmp)/"ready";stage.mkdir()
            np.save(stage/"scores.npy",p)
            (stage/"sealed.json").write_text(json.dumps(md,indent=2,allow_nan=False))
            os.rename(stage,dest)
    print(json.dumps({k:md[k] for k in ("tag","shape","parity","head_correction_rmse","hidden_dtype","seconds","peak_cuda_gib","device")},indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("score","smoke"));p.add_argument("--tag",choices=TAGS,required=True)
    a=p.parse_args();run(a.tag,a.action=="smoke")
