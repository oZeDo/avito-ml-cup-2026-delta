"""Apply fixed amplitude changes to native residual-branch output matrices and biases."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


BRANCHES = ("raw_history","learned_history","causal","candidate_self","history_cross")


def derivative_profiles():
    directions = np.eye(len(BRANCHES), dtype=np.float32) * .20
    return np.vstack([np.zeros(len(BRANCHES), dtype=np.float32),
                      np.stack([-directions, directions],axis=1).reshape(-1,len(BRANCHES))])


class ScaledRanker(torch.nn.Module):
    def __init__(self, net, profiles):
        super().__init__()
        self.net = net
        scales = np.asarray(profiles, dtype=np.float32)
        assert scales.ndim == 2 and scales.shape[1] == len(BRANCHES) and len(scales) >= 2
        assert np.isfinite(scales).all() and np.abs(scales).max() <= .20001 and (scales[0] == 0).all()
        self.profiles = scales.copy()
        modules = ((net.tattn.out[-1],), (net.tattn2.out[-1],), (net.cnum[-1],),
                   tuple(layer.self_.out_proj for layer in net.layers),
                   tuple(layer.cross.out_proj for layer in net.layers))
        ids = {id(p):name for name,p in net.named_parameters()}
        self.params = []
        self.groups = []
        for group,layers in enumerate(modules):
            for layer in layers:
                for p in (layer.weight,layer.bias):
                    assert p is not None and p.dtype == torch.float32 and float(p.detach().norm())>0
                    self.params.append(ids[id(p)])
                    self.groups.append(group)
                    self.register_buffer("base_"+str(len(self.params)-1),p.detach().clone())
        assert len(set(self.params)) == len(self.params)

    @torch.no_grad()
    def forward(self,batch):
        scores=[]
        # Edits share parameter storage. A cached cast from the previous arm
        # would otherwise silently return stale BF16 weights.
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            for profile in self.profiles:
                for i,(name,group) in enumerate(zip(self.params,self.groups)):
                    base=getattr(self,"base_"+str(i))
                    weight=self.net.get_parameter(name)
                    amplitude=float(profile[group])
                    weight.copy_(base if amplitude==0 else base*(1.+amplitude))
                scores.append(self.net(batch)[0])
            for i,name in enumerate(self.params):
                self.net.get_parameter(name).copy_(getattr(self,"base_"+str(i)))
        return scores[0],torch.stack(scores[1:],dim=-1)


def score(tag, profile_path=None):
    import codex_v19_fp32_head as replay
    from codex_modern_stack_inputs import digest
    from common import Split
    begin=perf_counter()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    net,_,parent,_=replay.load(tag)
    if profile_path:
        plan=json.loads(profile_path.read_text())
        stage=json.loads((profile_path.parent/"plan.json").read_text())
        assert tuple(stage["spec"]["branches"])==BRANCHES
        trial=np.asarray(plan["coefficients"],dtype=np.float64)
        placebo=np.asarray(plan["placebo"],dtype=np.float64)
        assert np.array_equal(np.roll(trial,1),placebo)
        profiles=np.vstack([np.zeros(len(BRANCHES)),trial,placebo])
        folder="joint"
    else:
        profiles=derivative_profiles()
        folder="differences"
    wrapped=ScaledRanker(net,profiles).cuda().eval()
    val=Split("val")
    scores=replay.nn3_train.predict(wrapped,replay.BlindVal("val",256,caus=1),replay.data.Table("val"),
                                    cells=14000,aux=True,workers=0)
    assert scores.shape==(val.c_off[-1],len(profiles)) and np.isfinite(scores).all()
    archive=replay.reference(tag,val)
    parity=replay.parity(scores[:,0],archive,val.c_off)
    dst=replay.W/"codex_branch_weight_program_v1"/folder/tag
    dst.mkdir(exist_ok=True,parents=True)
    np.save(dst/"scores.npy",scores)
    rms=np.sqrt(((scores[:,1:]-scores[:,:1]).astype("f8")**2).mean(0))
    if profile_path is None: assert (rms>1e-4).all()
    receipt=dict(tag=tag,parent=parent,code_sha=replay.sha(Path(__file__)),pred_sha=digest(scores),parity=parity,
                 keys=[digest(val.col("feed_id")),digest(val.col("c_item")),digest(val.c_off)],branches=BRANCHES,
                 parameters=wrapped.params,profiles=wrapped.profiles.tolist(),rms_logit_change=rms.tolist(),
                 seconds=perf_counter()-begin)
    if profile_path:
        program=dict(branches=BRANCHES,coefficients=plan["coefficients"],placebo=plan["placebo"],
                     source_sha=replay.sha(profile_path),plan_sha=replay.sha(profile_path.parent/"plan.json"))
        (dst/"program.json").write_text(json.dumps(program,indent=2))
        receipt.update(arms=("native","fitted","permuted"),program_sha=replay.sha(dst/"program.json"))
    (dst/"receipt.json").write_text(json.dumps(receipt,indent=2))
    print("DONE",tag,"seconds",round(receipt["seconds"],2),"rms",rms.round(5).tolist(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--evaluate",action="store_true")
    ap.add_argument("--profile",type=Path)
    args=ap.parse_args()
    if args.evaluate:
        import codex_metric_common_direction as study
        study.evaluate(None,study.replay.W/"codex_branch_weight_program_v1"/"joint",
                       ("native","fitted","permuted"),"Five branch gains fitted on historical Thu. Each follows its actual native residual pathway, with a cyclic coefficient reassignment as the control.")
    elif args.tag:
        score(args.tag, args.profile)
    else:
        ap.error("--tag or --evaluate is required")
