"""Learn from higher-displayed skipped items with matched listwise and pairwise losses."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.update(AVITO_CAUS="E:/avito/cache_causal/all5",CAUS_EXTRA="",AVITO_LAG="5",AVITO_TEACHER="",AVITO_NP_BATCH="1")
import numpy as np
import torch
from torch.nn import functional as F
from common import Split
import codex_temporal_j2 as pre
from codex_modern_stack_inputs import used,off,row_ids,digest
from codex_ndcgw_train import sha
from codex_ndcgw_full_train import construct_exact_cpu
from codex_quick_rank_screen import paired_delta
from codex_stage35_feed_gate import z as slate_z
from codex_tie_metrics import tie_metrics
from nn3_train import predict

OUT=pre.W/"codex_prefix_preferences_v1"
STRONG=pre.W/"codex_dense_f5_teacher_v1"
WEEKEND=pre.W/"codex_sparse_weekend_reference_v1"
LATE=pre.W/"codex_weekend_cut13_v1"
FORWARD=pre.W/"codex_forward_stack_v1"
TAGS=("cx_tref_ce21","cx_tref_w21")
ARMS=("ce","prefix_list","prefix_pair","random_pair")
STEPS=768;BATCH=64;SEED=246071
SPEC=dict(steps=STEPS,batch=BATCH,seed=SEED,fit="Unique Sep17 TRAIN feeds; known users of all Sep18/19 RF relations excluded",
          objective="Ordered positive sees higher absolute-position unclicked candidates only. Fallback to native CE on RF feeds and any positive with no preceding negative. Pairwise logistic scales each positive to the same total negative gradient as its matched restricted softmax. Placebo compares the same per-positive count of negative rows in a random nested order.",
          primary="Replace the two .4 members of the sealed sparse anchor on Friday. Two-parent prefix_pair gain >=.001 and lower95>0 vs untouched AND full CE; positive vs prefix_list and random_pair for mechanism. Positive per-parent contrasts vs CE required. Saturday only upon pass.",
          lr=3e-5,warm=48,ema=.99,aux="No auxiliary update for any arm in this adaptation; physical parent aux retained.")


def read(path):return json.loads(path.read_text())
def write(path,v):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(v,indent=2,allow_nan=False));tmp.replace(path)


def schedule(s):
    ts=s.col("ts").astype(np.int64);day=(ts+10800)//86400
    q=np.load(LATE/"query_union.npy")
    forbidden=q[day[q]>int(np.datetime64("2026-09-17","D").astype(int))]
    us=s.col("user_id");fu=np.unique(us[forbidden][us[forbidden]>0])
    pool=np.flatnonzero((day==int(np.datetime64("2026-09-17","D").astype(int)))&~np.isin(us,fu))
    rng=np.random.default_rng(SEED)
    ids=rng.choice(pool,STEPS*BATCH,replace=False).reshape(STEPS,BATCH)
    assert len(np.unique(ids))==ids.size and not np.intersect1d(us[ids][us[ids]>0],fu).size
    return ids,pool,fu


def eligibility(s):
    ids,pool,protected=schedule(s);ids=np.sort(ids.ravel())
    flag=np.load(pre.W/"train_rand_feeds.npy",mmap_mode="r")
    y=s.col("c_target");pos=s.col("c_pos");result={}
    for name,mask in (("ordered",~flag[ids]),("rf",flag[ids])):
        subset=ids[mask];pairs=0;allpairs=0;nonempty=0;positives=0;negsize=[];mixed=0
        for f in subset:
            l,r=s.c_off[f:f+2];a=pos[l:r];clicked=y[l:r].astype(bool)
            p=a[clicked];ng=np.sort(a[~clicked]);n=np.searchsorted(ng,p)
            pairs+=int(n.sum());allpairs+=len(ng)*len(p);nonempty+=int((n>0).sum());positives+=len(p)
            negsize.extend(n.tolist());mixed+=int(len(np.unique(n))>1)
        result[name]=dict(feeds=len(subset),rows=int(s.M[subset].sum()),clicks=positives,admissible_pairs=pairs,
                          potential_pairs=allpairs,retained_pair_fraction=pairs/allpairs,click_fraction_with_preceding_skip=nonempty/positives,
                          skip_count_quantiles=np.quantile(negsize,[0,.25,.5,.75,.95,1]).tolist(),
                          feeds_whose_positive_prefix_sizes_differ=mixed)
    return dict(pool=len(pool),protected_named_users=len(protected),counts=result)


def prepare():
    OUT.mkdir(exist_ok=True)
    s=Split("train");ids,_,_=schedule(s);fit=np.sort(ids.ravel());q=np.load(LATE/"query_union.npy")
    m=pre.masks(pre.paths("train"));assert m[fit].all() and m[q].all()
    ts=s.col("ts").astype("int64")
    assert np.all(ts[fit]>pre.CUTOFF) and np.all(ts[fit]-5*86400<pre.CUTOFF)
    parents={}
    ready=read(pre.PACK/"ready.json")
    for tag in TAGS:
        ck=pre.W/f"nn_{tag}_last.pt";spec=read(pre.PACK/f"{tag}.json")
        assert spec["cutoff"]==pre.CUTOFF and spec["fit"]==ready["fit_sha"] and ready["latest_fit"]<pre.CUTOFF
        parents[tag]=sha(ck)
    emb=used(s,np.union1d(fit,q))
    np.save(OUT/"used.npy",emb);np.save(OUT/"schedule.npy",ids)
    details=eligibility(s)
    assert details["counts"]["ordered"]["click_fraction_with_preceding_skip"]>.30
    write(OUT/"ready.json",dict(spec=SPEC,parents=parents,used_sha=digest(emb),schedule_sha=digest(ids),
                                 eligibility=details,source=sha(__file__)))
    print("SOURCE",details,flush=True)


class Thursday(pre.TemporalFeeds):
    def cpu_batch(self,ids,seed=0):
        self.open()
        d=(self.S.col("ts")[ids].astype("int64")+10800)//86400
        assert np.all(d==int(np.datetime64("2026-09-17","D").astype(int))) and self.ca_ok[ids].all()
        return pre.Feeds.cpu_batch(self,ids,seed)


def list_loss(logit,y,mask,pos,randomized,arm,gen):
    logit=logit.float()
    loss=-F.log_softmax(logit.masked_fill(~mask,-1e4),dim=1)
    k=y.sum(1).clamp_min(1)
    full=(loss*y).sum(1)/k
    if arm=="ce":return full
    row,col=torch.nonzero(y>0,as_tuple=True)
    pos_score=logit[row,col]
    neg=mask&(y==0)
    eligible=neg[row]&(pos[row]<pos[row,col,None])
    n=eligible.sum(1); do=(n>0)&~randomized[row]
    if arm=="random_pair":
        draw=torch.rand(logit.shape,device=logit.device,generator=gen).masked_fill(~neg,2.)
        by_order=draw.argsort(1).argsort(1)
        eligible=neg[row]&(by_order[row]<n[:,None])
    diff=logit[row]-pos_score[:,None]
    masked=diff.masked_fill(~eligible,-1e4)
    listval=F.softplus(torch.logsumexp(masked,1))
    if arm!="prefix_list":
        pair=(F.softplus(diff)*eligible).sum(1)/n.clamp_min(1)
        with torch.no_grad():
            p=(torch.sigmoid(diff)*eligible).sum(1)/n.clamp_min(1)
            mass=-torch.expm1(-listval)
            factor=mass/p.clamp_min(1e-12)
        val=pair*factor
    else:val=listval
    mixed=torch.where(do,val,loss[row,col])
    return torch.zeros_like(k).scatter_add_(0,row,mixed)/k


def check():
    logit=torch.tensor([[.1,1.,-.5,2.,.2,4.],[-2.,1.,2.,3.,.4,2.]],requires_grad=True)
    m=torch.tensor([[1,1,1,1,1,0],[1,1,1,1,1,1]],dtype=torch.bool)
    y=torch.tensor([[0.,1.,0.,0.,1.,0.],[1.,0.,0.,1.,0.,0.]])
    pos=torch.tensor([[0,4,3,7,15,0],[0,3,7,12,20,25]])
    rf=torch.tensor([False,True]);original=torch.Generator().manual_seed(33)
    for arm in ARMS:
        actual=list_loss(logit,y,m,pos,rf,arm,original)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual[1],(-logit[1].log_softmax(0)*y[1]).sum()/2)
    true=list_loss(logit,y,m,pos,rf,"prefix_list",None)
    manual=sum(torch.logsumexp(torch.cat((logit[0,p:p+1],logit[0,ix])),0)-logit[0,p]
               for p,ix in ((1,[0,2]),(4,[0,2,3])))/2
    torch.testing.assert_close(true[0],manual)
    for arm in ("prefix_list","prefix_pair"):
        single_y=torch.tensor([[0.,0.,0.,0.,1.,0.]])
        loss=list_loss(logit[:1],single_y,m[:1],pos[:1],rf[:1],arm,None)
        grad=torch.autograd.grad(loss.sum(),logit)[0][0]
        if arm=="prefix_list":ref=grad
        else:
            torch.testing.assert_close(grad[4],ref[4]);assert not torch.allclose(grad,ref)
    print("matched per-positive mass, distinct negative gradients, padding and RF CE verified",flush=True)


def batch_inputs(g):
    return {k:g[k] for k in ("C","H","U","cm","hm","c_ok","h_ok","cc","hc","et","es","f","hour","rf","ca")}


@torch.no_grad()
def audit_margin(net,bias,rd,tab,ids,flag):
    acc=np.zeros((2,6),np.float64);net.eval()
    for i in range(24):
        b=rd.cpu_batch(ids[i]);g=tab.to_gpu(b);mask=g["cm"];yy=g["y"];pos=g["pos"]
        with torch.autocast("cuda",dtype=torch.bfloat16):raw,_=net(batch_inputs(g))
        obs=raw.float()+bias(g)
        p=raw.float().masked_fill(~mask,-1e4).softmax(1)
        row,col=torch.nonzero(yy>0,as_tuple=True)
        neg=mask[row]&(yy[row]==0);valid=neg&(pos[row]<pos[row,col,None]);n=valid.sum(1)
        rf=torch.as_tensor(flag[np.asarray(b["fid"])],device="cuda")[row]
        for j in range(2):
            take=(rf==bool(j))&(n>0)
            total=(valid[take]).sum();r=raw[row[take]];a=valid[take]
            if not total:continue
            acc[j]+=[float(take.sum()),float(total),float((a&(r>=raw[row[take],col[take],None])).sum()),
                     float((a&(obs[row[take]]>=obs[row[take],col[take],None])).sum()),
                     float((p[row[take]]*(neg[take]&~a)).sum()),float((p[row[take]]*neg[take]).sum())]
    return {name:dict(clicks=int(x[0]),pairs=int(x[1]),native_fraction_misordered_or_tied=x[2]/x[1],
                      position_fitted_fraction_misordered_or_tied=x[3]/x[1],negative_softmax_mass_outside_observed_prefix=x[4]/x[5])
            for name,x in zip(("ordered","rf"),acc)}


def load(tag,md):
    f=pre.W/f"nn_{tag}_last.pt"; assert sha(f)==md["parents"][tag]
    ck=torch.load(f,map_location="cpu",weights_only=False)
    assert ck["step"]==52380 and ck["args"]["tag"]==tag
    net,bias=construct_exact_cpu(ck["args"]);net.load_state_dict(ck["model"],strict=True);bias.load_state_dict(ck["bias"],strict=True)
    return net.cuda(),bias.cuda()


def score_day(net,tab,day):
    ids=np.load((STRONG if day=="fri" else WEEKEND)/f"{day}_feeds.npy")
    rd=pre.TemporalFeeds("train",256,caus=1,query_only=True).open()
    assert rd.c["pos"] is None and rd.c["tgt"] is None and rd.ca_ok[ids].all()
    return predict(net.eval(),rd,tab,ids,cells=22000,workers=0)


def train(tag,arm):
    md=read(OUT/"ready.json");assert md["spec"]==SPEC and md["source"]==sha(__file__)
    t=time.perf_counter();torch.set_num_threads(3);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(SEED);np.random.seed(SEED)
    net,bias=load(tag,md);ema=copy.deepcopy(net).eval()
    for p in ema.parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW([*net.parameters(),*bias.parameters()],lr=SPEC["lr"],weight_decay=.01,betas=(.9,.98),fused=True)
    ids=np.load(OUT/"schedule.npy");emb=np.load(OUT/"used.npy");assert digest(ids)==md["schedule_sha"] and digest(emb)==md["used_sha"]
    tab=pre.data.Table("train",used=emb);rd=Thursday("train",256,caus=1).open()
    flag=np.load(pre.W/"train_rand_feeds.npy");dest=OUT/tag/arm;dest.mkdir(exist_ok=True,parents=True)
    if arm=="ce":
        write(dest/"exposure.json",audit_margin(net,bias,rd,tab,ids,flag))
        original=score_day(net,tab,"fri");np.save(dest/"parent_fri.npy",original)
    torch.manual_seed(SEED+17);net.train()
    devicegen=torch.Generator(device="cuda");devicegen.manual_seed(SEED+33)
    weight=None
    if tag==TAGS[1]:
        k=torch.arange(301,device="cuda");idcg=torch.cat((torch.zeros(1,device="cuda"),(1/torch.log2(k[1:].float()+1)).cumsum(0)))
        weight=k/idcg.clamp_min(1e-7)
    losses=[];steps=0
    for step,b in enumerate(pre.data.loader(rd,list(ids),0,3)):
        g=tab.to_gpu(b);ff=torch.as_tensor(flag[np.asarray(b["fid"])],device="cuda")
        frac=min((step+1)/SPEC["warm"],1.)*(.3+.7*.5*(1+np.cos(np.pi*step/STEPS)))
        for group in opt.param_groups:group["lr"]=SPEC["lr"]*frac
        with torch.autocast("cuda",dtype=torch.bfloat16):raw,aux=net(batch_inputs(g))
        z=raw.float()+bias(g)
        per=list_loss(z,g["y"],g["cm"],g["pos"],ff,arm,devicegen)
        if weight is not None:
            wt=weight[g["y"].sum(1).long()];per=per*wt/wt.mean()
        loss=per.mean()+aux.float().sum()*0.
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([*net.parameters(),*bias.parameters()],1.);opt.step()
        with torch.no_grad():
            d=min(SPEC["ema"],(1+step)/(10+step))
            for a,bp in zip(ema.parameters(),net.parameters()):a.lerp_(bp,1-d)
            for a,bp in zip(ema.buffers(),net.buffers()):a.copy_(bp)
        losses.append(float(loss.detach()));steps+=1
        if (step+1)%192==0:print(tag,arm,step+1,"seconds",round(time.perf_counter()-t,1),flush=True)
    assert steps==STEPS and np.isfinite(losses).all()
    cp=dest/"last.pt";torch.save(ema.state_dict(),cp)
    scores=score_day(ema,tab,"fri");np.save(dest/"fri.npy",scores)
    result=dict(tag=tag,arm=arm,steps=steps,schedule=md["schedule_sha"],parent=md["parents"][tag],
                train_loss=float(np.mean(losses)),score_sha=digest(scores),checkpoint=sha(cp),time=time.perf_counter()-t)
    write(dest/"sealed.json",result);print("DONE",tag,arm,flush=True)


def evaluate(day="fri"):
    s=Split("train");q=np.load(LATE/"query_union.npy");o=off(s.M[q]);folder=STRONG if day=="fri" else WEEKEND
    f=np.load(folder/f"{day}_feeds.npy");anc=np.load(folder/f"{day}_sparse_score.npy")
    at=np.searchsorted(q,f);assert np.array_equal(q[at],f)
    y=s.col("c_target")[row_ids(s.c_off[f],s.M[f])];m=s.M[f];limit=off(m)
    u=s.col("user_id")[f].astype("int64");u=np.where(u>0,u,-s.col("feed_id")[f].astype("int64")-1)
    nd=lambda a:tie_metrics(y,a,limit).pessimistic
    standard=lambda a:slate_z(a,limit,m)[0]
    native_vector=nd(anc);vals={a:anc.copy() for a in ARMS};stand={}
    schema=read(FORWARD/"train.json")["schema"];reference=np.load(FORWARD/"train.npy",mmap_mode="r");ix=row_ids(o[at],m)
    for tag in TAGS:
        sub=OUT/tag;ref=reference[ix,schema.index(tag+"_click")]
        unadapt=np.load(sub/"ce"/f"parent_{day}.npy");err=unadapt.astype("float64")-ref
        assert np.corrcoef(unadapt,ref)[0,1]>.9998 and np.sqrt(np.mean(err**2))<.035
        predictions={}
        for arm in ARMS:
            dest=sub/arm
            arr=np.load(dest/f"{day}.npy")
            if day=="fri":assert digest(arr)==read(dest/"sealed.json")["score_sha"]
            lifted=ref.astype("float64")+(arr.astype("float64")-unadapt)
            vals[arm]+=.4*(standard(lifted)-standard(ref))
            predictions[arm]=nd(lifted)
        stand[tag]=dict(pair_minus_full=paired_delta(predictions["prefix_pair"]-predictions["ce"],u),
                        pair_minus_same_neg_list=paired_delta(predictions["prefix_pair"]-predictions["prefix_list"],u),
                        parent_replay_rmse=float(np.sqrt(np.mean(err**2))))
    measures={a:nd(x) for a,x in vals.items()};measures["untouched"]=native_vector
    contrasts=[("prefix_pair",a) for a in ("untouched","ce","prefix_list","random_pair")]+[("ce","untouched"),("prefix_list","ce"),("random_pair","ce")]
    stats={a+"_minus_"+b:paired_delta(measures[a]-measures[b],u) for a,b in contrasts}
    gate=all(stats["prefix_pair_minus_"+a]["delta"]>=.001 and stats["prefix_pair_minus_"+a]["ci95"][0]>0 for a in ("untouched","ce"))
    gate=bool(gate and all(stats["prefix_pair_minus_"+a]["delta"]>0 for a in ("prefix_list","random_pair")) and all(v["pair_minus_full"]["delta"]>0 for v in stand.values()))
    if day=="fri":assert abs(native_vector.mean()-.38698791415729944)<1e-12
    out=dict(ndcg={a:float(x.mean()) for a,x in measures.items()},contrasts=stats,standalone=stand,gate_passed=gate,n=len(f),rank_targets_sha=digest(y))
    np.savez_compressed(OUT/f"{day}_per_feed.npz",feed=f,user=u,**measures)
    write(OUT/f"{day}_result.json",out);print(day,json.dumps(out),flush=True)
    return gate


def saturday_job(tag,arm):
    assert read(OUT/"fri_result.json")["gate_passed"]
    md=read(OUT/"ready.json");net,bias=load(tag,md);tab=pre.data.Table("train",used=np.load(OUT/"used.npy"))
    dest=OUT/tag/arm
    if arm=="ce":np.save(dest/"parent_sat.npy",score_day(net,tab,"sat"))
    cp=dest/"last.pt";assert sha(cp)==read(dest/"sealed.json")["checkpoint"]
    net.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True))
    np.save(dest/"sat.npy",score_day(net,tab,"sat"))


def launch():
    prepare()
    for action in ("train","saturday"):
        if action=="saturday" and not evaluate("fri"):break
        for tag in TAGS:
            procs=[]
            for gpu,arm in zip((4,5,6,7),ARMS):
                path=OUT/f"{tag}_{arm}_{action}.log";handle=path.open("w")
                cmd=[sys.executable,"-B","-u",__file__,action,tag,arm]
                p=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=handle,stderr=subprocess.STDOUT)
                procs.append((p,handle,arm))
            codes=[]
            for p,h,a in procs:codes.append((a,p.wait()));h.close()
            assert all(c==0 for _,c in codes),(tag,codes)
        if action=="saturday":evaluate("sat")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("proof","source","launch","train","saturday","evaluate"))
    parser.add_argument("tag",nargs="?",choices=TAGS);parser.add_argument("arm",nargs="?",choices=ARMS);a=parser.parse_args()
    if a.action=="proof":check()
    elif a.action=="source":print(json.dumps(eligibility(Split("train")),indent=2))
    elif a.action=="launch":launch()
    elif a.action=="train":train(a.tag,a.arm)
    elif a.action=="saturday":saturday_job(a.tag,a.arm)
    else:evaluate()
