"""Matched random-feed refinement of two networks from the published v19b blend."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
import nn3_data as data
from nn3_arch import RankerV3
from nn3_model import rank_loss
from common import Split
from codex_ndcgw_train import capture_args, sha, source_hashes

W=Path(data.W)
CACHE=Path("E:/avito/cache_causal")
TAU=.35
SD_FLOOR=.25
WEIGHT=2.
STEPS=1500
PROTOCOL="v19b_rd5s1_approx_ndcg_tau035_sd025_w2_v1"
BASE={21:"s5_g2e",22:"s5_g2f"}


def approx_loss(s,y,cm):
    """One minus smooth binary NDCG, one value per slate. Rank starts at 1."""
    score=s.double() if s.dtype==torch.float64 else s.float()
    score=score.masked_fill(~cm,0.)
    n=cm.sum(1)
    pos=cm & (y>0)
    k=pos.sum(1)
    centered=(score-score.sum(1,keepdim=True)/n.clamp_min(1)[:,None]).masked_fill(~cm,0.)
    variance=centered.square().sum(1)/n.clamp_min(1)
    normalized=centered/variance.clamp_min(SD_FLOOR**2).sqrt()[:,None]
    active=(k>0)&(k<n)
    positive_rows,positive_cols=torch.where(pos & active[:,None])
    dcg=score.sum(1)*0.
    # One row per observed positive, never allocate a B x M x M pair tensor.
    for ix,col in zip(positive_rows.split(128),positive_cols.split(128)):
        candidate=normalized.index_select(0,ix)
        pair=torch.sigmoid((candidate-normalized[ix,col,None])/TAU).masked_fill(~cm.index_select(0,ix),0.)
        # The sum contains the self-pair (0.5). Add 1 and remove that 0.5.
        rank=.5+pair.sum(1)
        dcg=dcg.index_add(0,ix,1./torch.log2(1.+rank))
    disc=1./torch.log2(torch.arange(score.shape[1],device=s.device,dtype=score.dtype)+2.)
    idcg=torch.cat([disc.new_zeros(1),disc.cumsum(0)])[k]
    return torch.where(active,1.-dcg/idcg.clamp_min(1.),dcg*0.)


def augmented(s,z,y,cm,wneg,mode="ce",lam=0.):
    if mode!="ce" or lam!=0: raise ValueError("Matched protocol requires plain listwise CE")
    ordinary,zero=rank_loss(s,z,y,cm,wneg,mode,lam)
    return ordinary+WEIGHT*approx_loss(s,y,cm),zero


class RoutedFeeds(data.Feeds):
    """TRAIN uses the broad lag-5 grid. VAL and TEST use the original s5 data path."""
    def open(self):
        if self.S is not None or self.split!="train": return super().open()
        with patch.multiple(data,CAUS=str(CACHE/"all5"),CAUS_EXTRA=["f5q"],
                            CAUS_BLOCKS=("uk_c","oc_c","fs_c","tm_c","f5q")):
            return super().open()

    def cpu_batch(self,fid,seed=0):
        b=super().cpu_batch(fid,seed)
        if self.split=="train" and not bool(b["rf"].all()): raise ValueError("Nonrandom feed in training")
        return b


class ExactInit(RankerV3):
    def load_state_dict(self,state_dict,strict=True,**kwargs):
        return super().load_state_dict(state_dict,strict=True,**kwargs)


def tag(seed,objective):
    return f"cx_v19{objective}{seed}"


def arguments(seed,objective):
    assert seed in BASE and objective in ("ce","apx")
    return (f"--tag {tag(seed,objective)} --init {BASE[seed]} --feeds rd5s1 --epochs 1 --stop_step {STEPS} "
            f"--bias 3 --aux 2 --aux_mask 1 --arch v3 --simx 1 --ta 1 --ta2 64 --rtok 1 --caus 1 "
            f"--lr 1e-4 --warm 100 --ema .999 --cells 10000 --eval_every 1500 --workers 4 --seed {seed} "
            "--pred_test 1 --resume_auto 0").split()


def schedule(seed):
    selected=data.select_feeds("rd5s1")
    ds=Split("train")
    flags=np.load(W/"train_rand_feeds.npy",mmap_mode="r")
    assert flags[selected].all()
    batches=data.make_batches(ds.M,selected,10000,True,seed*100)
    assert len(batches)>=STEPS
    h=hashlib.sha256()
    for b in batches[:STEPS]:
        h.update(np.array([len(b)],dtype="<i4").tobytes())
        h.update(np.sort(b).astype("<i4").tobytes())
    return {"available":len(selected),"available_rows":int(ds.M[selected].sum()),
            "used_feeds":sum(map(len,batches[:STEPS])),"epoch_batches":len(batches),"first1500_batch_sha256":h.hexdigest()}


def stamp(seed,objective):
    return {"protocol":PROTOCOL,"objective":objective,"sha256":sha(__file__),"shared_code":source_hashes(),
            "parent":BASE[seed],"parent_sha256":sha(W/f"nn_{BASE[seed]}_last.pt"),
            "schedule":schedule(seed),"args":capture_args(arguments(seed,objective))}


def train(seed,objective):
    import nn3_model,nn3_arch,nn3_train
    assert data.CAUS_EXTRA==["f5r"] and Path(data.CAUS).resolve()==CACHE.resolve()
    assert os.environ.get("AVITO_LAG","5")=="5" and not os.environ.get("AVITO_TEACHER")
    # Sensor column names are the same with different compact TRAIN grids.
    source=json.loads((CACHE/"val/f5r_names.json").read_text())
    assert source==json.loads((CACHE/"all5/train_lag5/f5q_names.json").read_text())
    metadata=stamp(seed,objective)
    path=W/f"nn_{tag(seed,objective)}_v19apx.json"
    if path.is_file(): assert json.loads(path.read_text())==metadata
    else:
        with path.open("x") as out: json.dump(metadata,out,indent=2)
    print(json.dumps(metadata),flush=True)
    with patch.object(data,"Feeds",RoutedFeeds),patch.object(nn3_arch,"RankerV3",ExactInit),patch.object(nn3_model,"rank_loss",augmented if objective=="apx" else rank_loss):
        sys.argv=[nn3_train.__file__,*arguments(seed,objective)]
        nn3_train.main()
    p=W/f"nn_{tag(seed,objective)}_log.json"
    finished=json.loads(p.read_text())
    assert finished["args"]==metadata["args"] and finished["final"]["step"]==STEPS


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=[21,22],required=True)
    parser.add_argument("--objective",choices=["ce","apx"],required=True)
    cli=parser.parse_args()
    train(cli.seed,cli.objective)
