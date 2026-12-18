"""Unified CPU evaluation against frozen all35+3 with STACK WEIGHT FIXED AT .4.

Pair contribution .2 means .2 recipe average + .2 j2 average + .2 trial pair
+ .2 sbl6 + .2 rjl4. It does NOT multiply the whole incumbent by .8.
Both seeds are required; CE/l5 controls get the identical composition.
New eligible j2 seeds are included uniformly from the predeclared tag list,
never chosen by score. Lag j2m0/s0 are separate single-seed diagnostics.
No submission, training or queue mutation. Repeated reports never overwrite.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from common import Split, ndcg_groups

DEFAULT_PAIRS = {'peer': {'control':'ce','variants':['peer']},
                 'distill': {'control':'l5','variants':['dst50','dst80','dt2']}}
DEFAULT_J2 = ['j2d','j2e','j2n','j2o','j2p']+[f'j2k{i}' for i in range(11,25)]


def zs(p,s):
    fr=s.feed_of_row();mu=np.add.reduceat(p,s.c_off[:-1])/s.M
    c=p-mu[fr];sd=np.sqrt(np.add.reduceat(c*c,s.c_off[:-1])/s.M)
    return c/(sd[fr]+1e-9)


def boot(deltas,mask,keys,n,seed):
    _,ix=np.unique(keys[mask],return_inverse=True);counts=np.bincount(ix)
    sums=np.stack([np.bincount(ix,weights=d[mask]) for d in deltas],axis=1)
    rng=np.random.default_rng(seed);samples=[]
    chunk=max(1,min(32,2_000_000//max(1,len(counts)*len(deltas))))
    for start in range(0,n,chunk):
        pick=rng.integers(len(counts),size=(min(chunk,n-start),len(counts)))
        samples.append(sums[pick].sum(1)/counts[pick].sum(1)[:,None])
    samples=np.concatenate(samples)
    return [{'delta':float(d[mask].mean()),'n_feeds':int(mask.sum()),'n_users':int(len(counts)),
             'se':float(samples[:,j].std(ddof=1)) if len(counts)>1 else None,
             'ci95':np.quantile(samples[:,j],[.025,.975]).tolist() if len(counts)>1 else None}
            for j,d in enumerate(deltas)]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',default='server/codex_all35_manifest.json')
    ap.add_argument('--work',default='C:/Users/xkito/avito_work')
    ap.add_argument('--out',default=None)
    ap.add_argument('--groups',default='peer,distill,j2')
    ap.add_argument('--pairs_json',default=None,help='Optional explicit control/variants mapping for new paired experiments')
    ap.add_argument('--regimes',default='ordinary,gap')
    ap.add_argument('--j2_tags',default=','.join(DEFAULT_J2))
    ap.add_argument('--bootstrap',type=int,default=3000)
    ap.add_argument('--seed',type=int,default=20261117)
    ap.add_argument('--require_pairs',action='store_true',help='Exit 2 when requested pair predictions missing; pending new j2 are allowed')
    a=ap.parse_args();w=Path(a.work);manifest_bytes=Path(a.manifest).read_bytes();m=json.loads(manifest_bytes)
    spec=json.loads(Path(a.pairs_json).read_text()) if a.pairs_json else DEFAULT_PAIRS
    groups=a.groups.split(',');regimes=a.regimes.split(',')
    assert set(groups)<=set(spec)|{'j2'} and set(regimes)<={'ordinary','gap'} and a.bootstrap>=2
    assert m['recipe_total_weight']==.3 and m['j2_total_weight']==.3 and m['stackers']=={'sbl6':.2,'rjl4':.2}
    assert len(m['recipe'])==35 and len(m['j2'])==3 and len(set(m['recipe']+m['j2']))==38
    out=Path(a.out) if a.out else w/'codex_frozen_evaluation'
    if (out/'comparison.json').exists() or (out/'feed_metrics.npz').exists():
        out/=datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=True)
    v=Split('val');t=Split('test');y=np.asarray(v.col('c_target'),dtype=np.float32)
    clean=np.load(w/'x_fut_val.npy',mmap_mode='r')[v.c_off[:-1],0]<=0
    uid=np.asarray(v.col('user_id'),dtype=np.int64);keys=np.where(uid!=0,uid,-np.asarray(v.col('feed_id'),dtype=np.int64)-1)
    ts=np.asarray(v.col('ts'),dtype=np.int64);day=(ts+10800)//86400;day-=day.min()
    masks={'clean':clean,**{f'day_{d}':clean&(day==d) for d in np.unique(day)},
           'time_first_half':clean&(ts<=np.median(ts)),'time_second_half':clean&(ts>np.median(ts)),
           'M_5_29':clean&(v.M<30),'M_30_59':clean&(v.M>=30)&(v.M<60),
           'M_60_119':clean&(v.M>=60)&(v.M<120),'M_120_plus':clean&(v.M>=120)}
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'manifest':m,
            'manifest_sha256':hashlib.sha256(manifest_bytes).hexdigest(),'groups':groups,'regimes':regimes,
            'pair_definitions':spec,'bootstrap':a.bootstrap,'seed':a.seed,
            'fixed_pair_formula':'.2*recipe_avg + .2*j2_avg + .2*pair_avg + .2*z(sbl6) + .2*z(rjl4)',
            'expanded_j2_formula':'.3*same35_recipe_avg + .3*ALL_ready_declared_j2_avg + .2*z(sbl6)+.2*z(rjl4)',
            'gap_warning':'Only network predictions are G; legacy stack outputs stay fixed, not retrained gap stackers.',
            'uncertainty':'User bootstrap is descriptive, not corrected for repeated model selection or Public shift.',
            'inputs':{},'missing':{},'models':{},'comparisons':{},'j2_inventory':{},'skipped_comparisons':[]}
    cache={};metrics={};pairs=[];missing_pairs=False

    def load(pathname):
        if pathname in cache:return cache[pathname]
        path=w/pathname
        try:
            p=np.load(path,mmap_mode='r',allow_pickle=False)
            if p.ndim==2:p=p[:,0]
            assert p.ndim==1 and len(p)==len(y) and np.isfinite(p).all(),p.shape
            st=path.stat();report['inputs'][pathname]={'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
            cache[pathname]=zs(np.asarray(p,dtype=np.float64),v);return cache[pathname]
        except (OSError,ValueError,AssertionError,EOFError) as ex:
            report['missing'][pathname]=str(ex);return None

    def family(tags,suffix):
        parts=[load(f'nn_{tag}{suffix}_val.npy') for tag in tags]
        return sum(parts)/len(parts) if all(p is not None for p in parts) else None

    def evaluate(name,score,members):
        nd=ndcg_groups(y,score,v.c_off);metrics[name]=nd
        report['models'][name]={'members':members,'raw':float(nd.mean()),'slices':{
            k:{'n':int(mask.sum()),'ndcg':float(nd[mask].mean())} for k,mask in masks.items() if mask.any()}}
        print('MODEL',name,'clean',f'{nd[clean].mean():.8f}',flush=True)

    def compare(c,b,reason):
        if c in metrics and b in metrics:pairs.append((c,b,reason))
        else:report['skipped_comparisons'].append({'candidate':c,'control':b,'reason':reason})

    expanded=list(m['j2'])
    if 'j2' in groups:
        declared=[x for x in a.j2_tags.split(',') if x]
        assert len(declared)==len(set(declared)) and not set(declared)&({'j2m0','j2s0'}|set(m['j2'])),'Extra j2 must be unique and lag variants must stay separate'
        for tag in declared:
            row={'L_val':(w/f'nn_{tag}L_val.npy').exists(),'L_test':(w/f'nn_{tag}L_test.npy').exists(),
                 'G_val':(w/f'nn_{tag}G_val.npy').exists()};log=w/f'nn_{tag}_log.json'
            if not (row['L_val'] and row['L_test']):row['status']='pending'
            elif not log.exists():row['status']='unresolved_config'
            else:
                log_data=json.loads(log.read_text())
                args=log_data.get('args',{}) if isinstance(log_data,dict) else {}
                row['config']={k:args.get(k) for k in ['epochs','feeds','ta2','ta2nl','seed','arch','caus','htask','rand_mix','val_mix']}
                valid=(args.get('epochs')==6 and args.get('feeds')=='d5s1' and args.get('ta2',0)>0 and
                       args.get('arch')=='v3' and args.get('caus')==1 and
                       not any(args.get(k,0) for k in ['htask','rand_mix','hist_mix','val_mix']))
                if valid:
                    try:
                        for split,ds in [('val',v),('test',t)]:
                            p=np.load(w/f'nn_{tag}L_{split}.npy',mmap_mode='r');assert p.shape[0]==int(ds.c_off[-1])
                        row['status']='eligible';expanded.append(tag)
                    except (OSError,ValueError,AssertionError):row['status']='incomplete_array'
                else:row['status']='not_standard_j2_config'
            report['j2_inventory'][tag]=row
        report['expanded_j2_snapshot']=expanded
        report['lag_j2_policy']='j2m0 and j2s0 excluded from main expansion; separate fixed-.2 single-seed diagnostics vs j2a, not seed-replicated'
    stack_parts=[load(f'pred_{name}_val.npy') for name in m['stackers']]
    assert all(p is not None for p in stack_parts),'Frozen stack scores missing'
    st=.2*sum(stack_parts)
    for regime in regimes:
        suffix='L' if regime=='ordinary' else 'G'
        recipe=family(m['recipe'],suffix);jbase=family(m['j2'],suffix)
        if recipe is None or jbase is None:continue
        original=.3*recipe+.3*jbase+st;ref=regime+'/frozen35r3j'
        evaluate(ref,original,{'recipe':m['recipe'],'j2':m['j2'],'stack_total':.4})
        expected=m['expected_ordinary_clean' if regime=='ordinary' else 'expected_gap_clean']
        assert abs(metrics[ref][clean].mean()-expected)<1e-8,'Frozen baseline failed exact reproduction'
        prefix=.2*recipe+.2*jbase+st
        for group in [g for g in groups if g!='j2']:
            control=spec[group]['control'];variants=[control]+spec[group]['variants']
            for variant in variants:
                taglist=[f'cx_{variant}_{s}' for s in ['e','f']]
                parts=[load(f'nn_{tag}{suffix}_val.npy') for tag in taglist]
                if any(p is None for p in parts):
                    missing_pairs=True;print('INCOMPLETE_PAIR',regime,variant,flush=True);continue
                for sd,p,tag in zip(['e','f'],parts,taglist):evaluate(regime+'/'+variant+'/'+sd,p,[tag])
                avg=(parts[0]+parts[1])/2
                evaluate(regime+'/'+variant+'/pair',avg,taglist)
                name=regime+'/'+variant+'/fixed20'
                evaluate(name,prefix+.2*avg,{'trial_tags':taglist,'trial_total':.2,'recipe_total':.2,'j2_total':.2,'stack_total':.4})
                compare(name,ref,'Fixed .2 contribution, stack total fixed .4')
            for variant in spec[group]['variants']:
                for unit in ['e','f','pair','fixed20']:
                    compare(regime+'/'+variant+'/'+unit,regime+'/'+control+'/'+unit,'Matched seed(s), architecture control and identical fixed mixture')
        if 'j2' in groups:
            newj=family(expanded,suffix)
            if newj is not None:
                name=regime+'/all_ready_j2'
                evaluate(name,.3*recipe+.3*newj+st,{'recipe':m['recipe'],'j2':expanded,'weights':[.3,.3,.4]})
                compare(name,ref,'All predeclared eligible completed j2 seeds; uniform family weights, no validation selection')
            for tag in ['j2a','j2m0','j2s0']:
                p=load(f'nn_{tag}{suffix}_val.npy')
                if p is None:continue
                name=regime+'/'+tag+'/lag_diagnostic20';evaluate(name,prefix+.2*p,{'single_network':tag,'single_seed_diagnostic':True,'stack_total':.4})
                compare(name,ref,'Separate single-seed lag diagnostic; not main eligible expansion')
            for tag in ['j2m0','j2s0']:compare(regime+'/'+tag+'/lag_diagnostic20',regime+'/j2a/lag_diagnostic20','Paired seed0 lag intervention, same fixed mixture')
        cache.clear()
    pairs=list(dict.fromkeys(pairs))
    if pairs:
        delta=np.stack([metrics[c]-metrics[b] for c,b,_ in pairs])
        for mask_name,mask in masks.items():
            if not mask.any():continue
            est=boot(delta,mask,keys,a.bootstrap,a.seed)
            for (c,b,why),x in zip(pairs,est):report['comparisons'].setdefault(c+' minus '+b,{'reason':why,'slices':{}})['slices'][mask_name]=x
    (out/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    np.savez_compressed(out/'feed_metrics.npz',**metrics,clean=clean,user_key=keys,day=day,M=v.M)
    if 'j2' in groups:
        expanded_manifest=dict(m);expanded_manifest['j2']=expanded;expanded_manifest['inclusion']='Frozen35 recipe; all completed eligible predeclared standard j2; lagm0/s0 separate'
        expanded_manifest.pop('expected_ordinary_clean',None);expanded_manifest.pop('expected_gap_clean',None)
        (out/'expanded_manifest.json').write_text(json.dumps(expanded_manifest,indent=2))
    for name,entry in report['comparisons'].items():
        x=entry['slices']['clean'];print('DELTA',name,f"{x['delta']:+.8f}",'se',x['se'],'CI95',x['ci95'],flush=True)
    print('REPORT',out/'comparison.json','missing',len(report['missing']),flush=True)
    if a.require_pairs and missing_pairs:raise SystemExit(2)


if __name__=='__main__':main()
