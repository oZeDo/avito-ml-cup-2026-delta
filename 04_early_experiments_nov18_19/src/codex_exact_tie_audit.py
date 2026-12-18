"""Friday-only audit of exact ties in the already frozen cut13 personalization comparison."""
import os
import sys
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[name]="2"
sys.path.insert(0,"E:/avito/src")
import argparse
import itertools
import json
import numpy as np
from numba import njit
from common import Split, ndcg_groups
from codex_quick_rank_screen import paired_delta
import codex_cut13_raw_personalization_eval as source

SEED=20261118
TERMS=("initial_tie_penalty","ordering_inside_native_ties","exchanges_between_native_groups","remaining_adjusted_tie_penalty")


def splitmix(item):
    a=item.astype(np.uint64)^np.uint64(SEED)
    a+=np.uint64(0x9e3779b97f4a7c15)
    a=(a^(a>>30))*np.uint64(0xbf58476d1ce4e5b9)
    a=(a^(a>>27))*np.uint64(0x94d049bb133111eb)
    return a^(a>>31)


@njit
def metrics(y,primary,second,has_secondary,order,off):
    # Order within groups of equal ranking keys is immaterial. Assign the final
    # npos positions to positives for the official metric and the mean discount
    # of all positions in the group to each positive for the random-tie metric.
    largest=int(np.diff(off).max())
    cum=np.zeros(largest+1)
    for i in range(largest):cum[i+1]=cum[i]+1./np.log2(i+2.)
    out=np.zeros((len(off)-1,2))
    stats=np.zeros((len(off)-1,6),np.int64)
    for f,(lo,hi) in enumerate(zip(off[:-1],off[1:])):
        k=y[lo:hi].sum();a=lo
        while a<hi:
            p=order[a];b=a+1;pos=int(y[p])
            while b<hi:
                j=order[b]
                if primary[j]!=primary[p] or (has_secondary and second[j]!=second[p]):break
                pos+=int(y[j]);b+=1
            n=b-a;top=a-lo;end=b-lo
            out[f,0]+=cum[end]-cum[end-pos]
            out[f,1]+=pos*(cum[end]-cum[top])/n
            if n>1:
                stats[f,0]+=n
                stats[f,1]+=1
                if 0<pos<n:
                    stats[f,2]+=n;stats[f,3]+=pos
                    if top<10:stats[f,4]+=1
                    if top==0: stats[f,5]+=1
            a=b
        if k:
            out[f,0]/=cum[k];out[f,1]/=cum[k]
        else:out[f]=1.
    return out,stats


def view(y,score,second,ff,off,descending=False):
    if second is None:
        order=np.lexsort((-score,ff))
        return metrics(y,score,score,False,order,off)
    order=np.lexsort((-second if descending else second,-score,ff))
    return metrics(y,score,second,True,order,off)


def analyze(n,a,y,items,users,ff,off):
    sn,tn=view(y,n,None,ff,off)
    sa,ta=view(y,a,None,ff,off)
    # Preserve the ordering of every pair with different original values. Only
    # an exact native tie permits the adjusted score to determine their order.
    sh,th=view(y,n,a,ff,off,descending=True)
    hashes=splitmix(items)
    hn,_=view(y,n,hashes,ff,off);ha,_=view(y,a,hashes,ff,off)
    components=[sn[:,1]-sn[:,0],sh[:,1]-sn[:,1],sa[:,1]-sh[:,1],sa[:,0]-sa[:,1]]
    official=sa[:,0]-sn[:,0]
    np.testing.assert_allclose(sum(components),official,atol=1e-14)
    def summary(v): return paired_delta(v,users)
    diffs=dict(zip(TERMS,[summary(x) for x in components]))
    diffs.update(official=summary(official),random_tie_adjusted_minus_native=summary(sa[:,1]-sn[:,1]),
                 splitmix_adjusted_minus_native=summary(ha[:,0]-hn[:,0]),splitmix_native_minus_official_native=summary(hn[:,0]-sn[:,0]),
                 tie_only_official_minus_native=summary(sh[:,0]-sn[:,0]),final_official_minus_tie_only=summary(sa[:,0]-sh[:,0]))
    def tie_info(t):
        return dict(all_candidate_rows=len(y),tied_rows=int(t[:,0].sum()),tied_row_share=float(t[:,0].sum()/len(y)),
                    feeds_with_any_tie=int(np.count_nonzero(t[:,0])),tied_groups=int(t[:,1].sum()),
                    mixed_rows=int(t[:,2].sum()),positives_in_mixed_ties=int(t[:,3].sum()),
                    feeds_with_mixed_tie=int(np.count_nonzero(t[:,2])),
                    feeds_with_mixed_tie_starting_in_top10=int(np.count_nonzero(t[:,4])),feeds_with_mixed_top_tie=int(t[:,5].sum()))
    means={"native_official":sn[:,0].mean(),"native_uniform":sn[:,1].mean(),"native_splitmix":hn[:,0].mean(),
           "adjusted_official":sa[:,0].mean(),"adjusted_uniform":sa[:,1].mean(),"adjusted_splitmix":ha[:,0].mean(),
           "tie_only_official":sh[:,0].mean(),"tie_only_uniform":sh[:,1].mean()}
    return dict(means={k:float(v) for k,v in means.items()},paired=diffs,
                native_ties=tie_info(tn),adjusted_ties=tie_info(ta),unbroken_native_ties=tie_info(th))


def fixture():
    y=np.array([0,1,1,0,1],np.int8);n=np.array([3.,3.,3.,1.,1.]);a=np.array([2.,4.,1.,2.,1.])
    f=np.zeros(5,np.int32);o=np.array([0,5]);disc=1/np.log2(np.arange(5)+2);ideal=disc[:3].sum()
    m,_=view(y,n,None,f,o)
    mean=np.mean([y[list(g+h)]@disc/ideal for g in itertools.permutations(range(3)) for h in itertools.permutations((3,4))])
    np.testing.assert_allclose(m[0,1],mean,atol=1e-14)
    np.testing.assert_allclose(m[:,0],ndcg_groups(y,n,o),atol=1e-14)
    h,_=view(y,n,a,f,o,True)
    order=np.lexsort((y,-a,-n));np.testing.assert_allclose(h[0,0],y[order]@disc/ideal)
    yy=np.array([1,0,1,1],np.int8);sc=np.ones(4);of=np.array([0,2,4]);fi=np.array([0,0,1,1])
    sm=splitmix(np.array([6,6,0,8]))
    v,_=view(yy,sc,sm,fi,of);assert v[0,0]<v[0,1] and v[1,0]==1.
    assert len(np.unique(splitmix(np.arange(5000))))==5000


def run():
    fixture();s=Split("train");q,u,(_,fri,sat)=source.src.cohorts(s)
    fri=fri[~np.isin(u[fri],u[sat])]
    # Metadata of the sealed evaluation; no Saturday row, logit subset or label is scored.
    md=source.src.read(source.OUT/"calibration.json")
    assert md["query_sha"]==source.src.QUERY and md["decision"]=="stop_after_friday"
    assert len(fri)==md["cohorts"]["fri"]["feeds"]==25589
    assert source.src.digest(q[fri])==md["cohorts"]["fri"]["sha"]
    beta=np.array([md["coefficients"][k] for k in ("raw_history","raw_user")])
    np.testing.assert_array_equal(beta,[-.033739353671051284,.007559823650535179])
    packed=np.r_[0,s.M[q].cumsum(dtype=np.int64)]
    ce_w,ref,pred,proof=source.read_arrays(s,q,packed)
    assert proof==md["scorers"]
    d,strong,rows=source.subset(s,q,fri,ref,pred,ce_w,packed)
    f,x,off=d;mem,adj=source.combine(f,x,beta,off);native=f.mean(1)
    ff=np.repeat(np.arange(len(fri),dtype=np.int32),np.diff(off))
    y=s.col("c_target")[rows];items=s.col("c_item")[rows];out={}
    for k,n,a,before,after in (("seed21",f[:,0],mem[:,0],"seed21_native","seed21_adjusted"),
                               ("seed22",f[:,1],mem[:,1],"seed22_native","seed22_adjusted"),
                               ("direct",native,adj,"direct_native","direct_adjusted"),
                               ("paired20",.8*strong+.2*native,.8*strong+.2*adj,"native20","adjusted20")):
        v=analyze(n,a,y,items,u[fri],ff,off)
        orig=md["friday"]["rf"]["mean_ndcg"]
        np.testing.assert_allclose([v["means"]["native_official"],v["means"]["adjusted_official"]],[orig[before],orig[after]],atol=2e-13,rtol=0.)
        vv=md["friday"]["rf"]["paired"][k]["delta"]
        np.testing.assert_allclose(v["paired"]["official"]["delta"],vv,atol=2e-13,rtol=0.)
        out[k]=v
        print("AUDITED",k,v["paired"]["official"]["delta"],v["paired"]["random_tie_adjusted_minus_native"]["delta"],flush=True)
    result=dict(protocol="Fixed Friday only. Native and adjusted are the exact original float64 calculation from the frozen float32 logits and frozen Thursday coefficients. Exact equality within each representation, no rounding/tolerance. Hybrid preserves native strict order and uses adjusted values only inside native ties. Uniform means mathematical expectation over tied candidates. Deterministic item-only splitmix64 xor 20261118; indistinguishable item IDs retain pessimistic ties.",
                caveat="Tie-neutral contrasts quantify what did not come from removing pessimistic tie penalties. No FP32-head predictions were produced; attribution to the head's numerical precision needs a separate replay.",
                decomposition=list(TERMS),daily_selection=md["cohorts"]["fri"],score_sources=proof,
                coefficients=md["coefficients"],hash_seed=SEED,models=out)
    print("RESULT_JSON",json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--test",action="store_true")
    if p.parse_args().test:fixture();print("PASS analytic mean vs exhaustive permutations, official reproduction, lexicographic tie-only, hash identity")
    else:run()
