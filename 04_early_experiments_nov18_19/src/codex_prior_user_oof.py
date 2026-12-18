"""CPU-only fixed 5-userfold test of earlier TRAIN user embedding information.

Three predeclared features, one L2=.01, no search, no submission or cache edits.
Each cosine is centered within its feed; trainfold equal-feed RMS preserves age.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from common import Split, RAW, ndcg_groups
from codex_evaluate_frozen import boot, zs

GAP_FROM = 1789419600  # Same as server/new11/make_jobs.py gapA_idx.
GAP_TO = 1789855200
FEATURES = ['current_cos', 'prior_cos', 'prior_cos_exp_age14']
L2 = .01


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2)


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def normalized(a):
    a = np.asarray(a, dtype=np.float32)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(n, 1e-12), n[:, 0] > 0


def prior_indices(uid, ts, dst_uid, dst_ts, cutoff=None):
    """Latest observed train feed; a zero U is missing, not skipped for older U.

    This audit requires the whole permitted train archive earlier than destinations.
    This makes source selection label-free, deterministic and cheap.
    """
    eligible = (uid != 0)
    if cutoff is not None:
        eligible &= ts < cutoff
    ix = np.flatnonzero(eligible)
    assert len(ix) and ts[ix].max() < dst_ts.min()
    order = np.lexsort((ix, ts[ix], uid[ix]))
    ix = ix[order]
    last = np.r_[uid[ix][1:] != uid[ix][:-1], True]
    ix = ix[last]
    keys = uid[ix]
    k = np.searchsorted(keys, dst_uid)
    found = (dst_uid != 0) & (k < len(keys))
    found &= keys[np.minimum(k, len(keys)-1)] == dst_uid
    source = np.full(len(dst_uid), -1, dtype=np.int64)
    source[found] = ix[k[found]]
    assert np.all(uid[source[found]] == dst_uid[found])
    assert np.all(ts[source[found]] < dst_ts[found])
    if cutoff is not None:
        assert np.all(ts[source[found]] < cutoff)
    return source


def source_features(train, val):
    """Only this function extracts features. No target/pos/label access occurs."""
    allowed = {'user_id', 'ts', 'user_emb', 'c_emb', 'feed_id'}
    def read(s, col):
        assert col in allowed
        return np.asarray(s.col(col))
    uid, ts = read(train, 'user_id'), read(train, 'ts').astype(np.int64)
    vu, vt = read(val, 'user_id'), read(val, 'ts').astype(np.int64)
    current, current_ok = normalized(read(val, 'user_emb'))
    sources, profiles, coverage, info = {}, {}, {}, {}
    assert ts.max() < GAP_TO and ts.max() < vt.min()
    for domain, cutoff in [('ordinary', None), ('gap', GAP_FROM)]:
        source = prior_indices(uid, ts, vu, vt, cutoff)
        found = source >= 0
        previous = np.zeros_like(current)
        previous[found], ok = normalized(read(train, 'user_emb')[source[found]])
        valid = np.zeros(val.n, bool); valid[found] = ok
        age = np.zeros(val.n, dtype=np.float64)
        age[found] = (vt[found] - ts[source[found]]) / 86400
        profiles[domain] = previous
        sources[domain] = source
        coverage[domain] = {'found': found, 'valid': valid, 'age_days': age}
        q = [0, .1, .5, .9, 1]
        info[domain] = {'matched_train_feed': int(found.sum()), 'usable_prior_U': int(valid.sum()),
            'feeds': val.n, 'prior_fraction': float(valid.mean()), 'current_valid': int(current_ok.sum()),
            'both_valid': int((valid & current_ok).sum()), 'age_quantiles_matched': np.quantile(age[found], q).tolist(),
            'source_timestamp_max': int(ts[source[found]].max()), 'destination_timestamp_min': int(vt.min()),
            'cutoff_exclusive': cutoff, 'source_index_sha256': sha_array(source),
            'source_feed_id_sha256': sha_array(read(train, 'feed_id')[source[found]]),
            'user_id_zero_matches': int(np.sum(found & (vu == 0))),
            'source_policy': 'Latest observed eligible TRAIN feed, tie highest cached feed index; zero source U stays missing'}
    fr = val.feed_of_row(); emb = val.emb(); idx = read(val, 'c_emb')
    current_cos = np.zeros(len(idx), np.float32)
    previous_cos = {d: np.zeros(len(idx), np.float32) for d in profiles}
    for start in range(0, len(idx), 32768):
        end = min(start+32768, len(idx)); valid = idx[start:end] >= 0
        c = np.zeros((end-start, 128), np.float32)
        c[valid], _ = normalized(emb[idx[start:end][valid]])
        f = fr[start:end]
        current_cos[start:end] = np.einsum('ij,ij->i', c, current[f])
        for d, u in profiles.items():
            previous_cos[d][start:end] = np.einsum('ij,ij->i', c, u[f])
    X = {}
    for d in profiles:
        p = previous_cos[d].astype(np.float64)
        x = np.column_stack([current_cos, p, p*np.exp(-coverage[d]['age_days'][fr]/14)])
        x -= (np.add.reduceat(x, val.c_off[:-1], axis=0)/val.M[:, None])[fr]
        assert np.isfinite(x).all()
        assert np.all(x[~coverage[d]['valid'][fr], 1:] == 0)
        X[d] = x
    return X, sources, coverage, info


def verify_raw(train, val, sources):
    """Read only raw ID/time/U columns, never targets, for sampled exact lineage."""
    import pyarrow.dataset as ds
    found = np.unique(np.concatenate([s[s >= 0] for s in sources.values()]))
    selected = found[np.linspace(0, len(found)-1, min(32, len(found)), dtype=int)]
    result = {}
    for s, ix in [(train, selected), (val, np.linspace(0, val.n-1, 16, dtype=int))]:
        ids = np.asarray(s.col('feed_id'))[ix]
        table = ds.dataset(str(Path(RAW)/s.name/'impressions'), format='parquet').to_table(
            columns=['feed_id', 'timestamp', 'user_id', 'user_embedding'],
            filter=ds.field('feed_id').isin(ids.tolist()))
        rows = {int(x['feed_id']): x for x in table.to_pylist()}
        assert len(rows) == len(ix)
        for j in ix:
            r = rows[int(s.col('feed_id')[j])]
            assert r['timestamp'] == int(s.col('ts')[j])
            assert r['user_id'] == int(s.col('user_id')[j])
            assert np.array_equal(np.asarray(r['user_embedding'], np.int8), s.col('user_emb')[j])
        result[s.name] = {'samples': len(ix), 'exact_feed_id_user_id_timestamp_U': True,
                          'raw_columns': ['feed_id', 'timestamp', 'user_id', 'user_embedding']}
    return result


def objective(theta, base, X, target, off, fr):
    alpha = np.logaddexp(0, theta[0]); beta = theta[1:]
    score = alpha*base + X@beta
    maximum = np.maximum.reduceat(score, off[:-1])
    exp = np.exp(score-maximum[fr]); total = np.add.reduceat(exp, off[:-1])
    logz = np.log(total)+maximum
    k = np.add.reduceat(target, off[:-1]); assert np.all(k > 0)
    normalized_target = target/k[fr]
    loss = np.mean(logz-np.add.reduceat(normalized_target*score, off[:-1])) + L2*np.sum(beta*beta)
    err = (exp/total[fr]-normalized_target)/len(k)
    grad = np.r_[np.dot(err, base)*expit(theta[0]), X.T@err + 2*L2*beta]
    return loss, grad


def fit_fold(base, X, y, M, offsets, train_feeds, columns):
    row_mask = np.repeat(train_feeds, M)
    lengths = M[train_feeds]; off = np.r_[0, np.cumsum(lengths)]
    fr = np.repeat(np.arange(len(lengths)), lengths)
    # No holdout rows or labels enter fitting or scaling; each feed has equal weight.
    energy = np.add.reduceat(X*X, offsets[:-1], axis=0)/M[:, None]
    scale = np.maximum(np.sqrt(energy[train_feeds].mean(0)), 1e-8)
    x = X[row_mask][:, columns]/scale[columns]
    b = base[row_mask]; target = y[row_mask]
    init = np.r_[np.log(np.expm1(1.)), np.zeros(len(columns))]
    start = time.perf_counter()
    result = minimize(objective, init, args=(b, x, target, off, fr), jac=True,
                      method='L-BFGS-B', options={'maxiter': 100, 'ftol': 1e-11, 'gtol': 1e-7})
    assert np.isfinite(result.fun) and np.isfinite(result.x).all()
    assert result.success, str(result.message)
    alpha = float(np.logaddexp(0, result.x[0]))
    info = {'alpha': alpha, 'beta': result.x[1:].tolist(), 'columns': [FEATURES[i] for i in columns],
            'scale_trainfold': scale[columns].tolist(), 'objective': float(result.fun),
            'iterations': int(result.nit), 'message': str(result.message),
            'train_feeds': int(train_feeds.sum()), 'seconds': time.perf_counter()-start}
    return alpha, result.x[1:], scale[columns], info


def fixtures():
    uid=np.array([0,7,7,8,7,9]); ts=np.array([10,11,12,10,12,15]); du=np.array([0,7,8,9,10]); dt=np.full(5,30)
    assert np.array_equal(prior_indices(uid,ts,du,dt), [-1,4,3,5,-1])
    assert np.array_equal(prior_indices(uid,ts,du,dt,12), [-1,1,3,-1,-1])
    try: prior_indices(uid,ts,du,np.full(5,10))
    except AssertionError: pass
    else: raise AssertionError('Noncausal source accepted')
    u,ok=normalized([[0,0],[3,4]]); assert not ok[0] and np.array_equal(u[0],[0,0])
    rng=np.random.default_rng(91); lengths=np.array([2,4,3]); off=np.r_[0,np.cumsum(lengths)]
    fr=np.repeat(np.arange(3),lengths); b=rng.normal(size=9); X=rng.normal(size=(9,3)); y=np.array([1,0,0,1,0,1,0,0,1.])
    t=np.array([.4,.1,-.2,.3]); loss,grad=objective(t,b,X,y,off,fr)
    numeric=[]
    for j in range(4):
        d=np.zeros(4);d[j]=1e-5
        numeric.append((objective(t+d,b,X,y,off,fr)[0]-objective(t-d,b,X,y,off,fr)[0])/2e-5)
    assert np.allclose(grad,numeric,atol=1e-8)
    from scipy.special import logsumexp
    manual=np.mean([logsumexp((np.logaddexp(0,t[0])*b+X@t[1:])[off[i]:off[i+1]])-
                    np.average((np.logaddexp(0,t[0])*b+X@t[1:])[off[i]:off[i+1]],weights=y[off[i]:off[i+1]]) for i in range(3)])+L2*sum(t[1:]**2)
    assert abs(loss-manual)<1e-12
    age=np.array([1.,8.,20.]); p=rng.normal(size=9)
    p-=np.add.reduceat(p,off[:-1])[fr]/lengths[fr]
    decay=p*np.exp(-age[fr]/14)
    assert np.linalg.matrix_rank(np.column_stack([p,decay]))==2
    a,bb,sd,info=fit_fold(b,X,y,lengths,off,np.array([True,True,False]),[0])
    X2=X.copy();X2[6:]*=100; y2=y.copy();y2[6:]=1-y2[6:]
    a2,bb2,sd2,_=fit_fold(b,X2,y2,lengths,off,np.array([True,True,False]),[0])
    assert a==a2 and np.array_equal(bb,bb2) and np.array_equal(sd,sd2)
    assert a>0
    return {'source_latest_tie_anonymous_cutoff':True, 'noncausal_rejected':True,
            'zero_U_zero_cos':True,'CE_manual_and_analytic_gradient':True,
            'holdout_values_and_labels_do_not_change_fit':True,'age_decay_survives_scaling':True}


def baseline(work, manifest, suffix, val, inputs):
    result=np.zeros(int(val.c_off[-1]), np.float64)
    entries=[(f'nn_{t}{suffix}_val.npy', .3/len(manifest[fam])) for fam in ['recipe','j2'] for t in manifest[fam]]
    entries += [(f'pred_{t}_val.npy',weight) for t,weight in manifest['stackers'].items()]
    for name,weight in entries:
        p=work/name; a=np.load(p,mmap_mode='r'); raw=np.asarray(a[:,0] if a.ndim==2 else a,dtype=np.float64)
        assert raw.shape==result.shape and np.isfinite(raw).all()
        result+=weight*zs(raw,val)
        inputs[name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work',default='C:/Users/xkito/avito_work')
    ap.add_argument('--out',default=None)
    ap.add_argument('--manifest',default='server/codex_all35_manifest.json')
    ap.add_argument('--fixtures_only',action='store_true')
    ap.add_argument('--bootstrap',type=int,default=3000)
    a=ap.parse_args(); checks=fixtures(); print('FIXTURES',checks,flush=True)
    if a.fixtures_only:return
    started=time.perf_counter(); w=Path(a.work)
    out=Path(a.out) if a.out else w/('codex_prior_user_oof_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path(a.manifest).read_text())
    assert len(manifest['recipe'])==35 and len(manifest['j2'])==3
    assert manifest['recipe_total_weight']==manifest['j2_total_weight']==.3 and manifest['stackers']=={'sbl6':.2,'rjl4':.2}
    train,val=Split('train'),Split('val')
    # Extraction and raw provenance run to completion BEFORE reading any target.
    X,sources,coverage,source_info=source_features(train,val)
    rawcheck=verify_raw(train,val,sources)
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'fixtures':checks,'source_info':source_info,'raw_check':rawcheck,
        'source_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'manifest':manifest,'manifest_sha256':hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
        'feature_names':FEATURES,'l2_beta':L2,'alpha':'softplus(theta), unpenalized, positive',
        'scaling':'Per-feed centered; each column divided by equal-feed RMS on fit-fold only; no feature mean or scale uses labels',
        'gap_source':'TRAIN ts < 1789419600; existing gapA removes [1789419600,1789855200), all TRAIN is below upper bound',
        'gap_warning':'Mixed gap: G networks, original ordinary legacy stack predictions; same validation labels',
        'uncertainty':'Descriptive user bootstrap; repeated validation, not corrected for past hypothesis testing or Public distribution shift',
        'inputs':{},'fits':{},'models':{},'comparisons':{}}
    write_json(out/'source_audit.json',report)
    print('SOURCE_CHECK',json.dumps(source_info),flush=True)
    y=np.asarray(val.col('c_target'),dtype=np.float64)
    clean=np.load(w/'x_fut_val.npy',mmap_mode='r')[val.c_off[:-1],0]<=0
    assert np.all(np.add.reduceat(y,val.c_off[:-1])>0)
    uid=np.asarray(val.col('user_id'),dtype=np.int64); fid=np.asarray(val.col('feed_id'),dtype=np.int64)
    keys=np.where(uid!=0,uid,-fid-1); folds=(keys*2654435761+12345)%1000003%5
    for f in range(5): assert not np.intersect1d(keys[folds==f],keys[folds!=f]).size
    ts=np.asarray(val.col('ts'),dtype=np.int64);day=(ts+10800)//86400;day-=day.min();fr=val.feed_of_row()
    masks={'clean':clean, **{f'day_{d}':clean&(day==d) for d in np.unique(day)},
           'time_first_half':clean&(ts<=np.median(ts)), 'time_second_half':clean&(ts>np.median(ts)),
           'M_5_29':clean&(val.M<30),'M_30_59':clean&(val.M>=30)&(val.M<60),
           'M_60_119':clean&(val.M>=60)&(val.M<120),'M_120_plus':clean&(val.M>=120),
           **{f'userfold_{f}':clean&(folds==f) for f in range(5)}}
    metrics={}; npz={'clean':clean,'user_key':keys,'folds':folds,'day':day,'M':val.M}
    for domain,suffix in [('ordinary','L'),('gap','G')]:
        b=baseline(w,manifest,suffix,val,report['inputs'])
        metrics[domain+'/baseline']=ndcg_groups(y,b,val.c_off)
        expected=manifest['expected_ordinary_clean' if domain=='ordinary' else 'expected_gap_clean']
        assert abs(metrics[domain+'/baseline'][clean].mean()-expected)<1e-8
        domain_masks={**masks,'prior_present':clean&coverage[domain]['valid'],'prior_missing':clean&~coverage[domain]['valid']}
        for kind,cols in [('control',[0]),('augmented',[0,1,2])]:
            score=np.full(len(y),np.nan); fits=[]
            for f in range(5):
                fit=clean&(folds!=f)
                alpha,beta,scale,info=fit_fold(b,X[domain],y,val.M,val.c_off,fit,cols)
                hold=folds[fr]==f
                score[hold]=alpha*b[hold]+(X[domain][hold][:,cols]/scale)@beta
                info['heldout_fold']=f;fits.append(info)
                print('FIT',domain,kind,f,'alpha',alpha,'beta',beta,'seconds',info['seconds'],flush=True)
            assert np.isfinite(score).all()
            name=domain+'/'+kind;report['fits'][name]=fits
            metrics[name]=ndcg_groups(y,score,val.c_off)
        names=[domain+'/'+k for k in ['baseline','control','augmented']]
        for name in names:
            report['models'][name]={key:{'feeds':int(mask.sum()),'ndcg':float(metrics[name][mask].mean())} for key,mask in domain_masks.items() if mask.any()}
        comparisons=[('control','baseline'),('augmented','baseline'),('augmented','control')]
        deltas=[metrics[domain+'/'+c]-metrics[domain+'/'+r] for c,r in comparisons]
        for slice_name,mask in domain_masks.items():
            if not mask.any():continue
            values=boot(deltas,mask,keys,a.bootstrap,20261117)
            for (c,r),value in zip(comparisons,values):
                name=domain+'/'+c+' minus '+r
                report['comparisons'].setdefault(name,{})[slice_name]=value
        for c,r in comparisons:
            name=domain+'/'+c+' minus '+r
            print('DELTA',name,report['comparisons'][name]['clean'],flush=True)
        npz[domain+'_source_idx']=sources[domain]; npz[domain+'_prior_valid']=coverage[domain]['valid'];npz[domain+'_age_days']=coverage[domain]['age_days']
    report['seconds']=time.perf_counter()-started
    write_json(out/'report.json',report)
    with (out/'feed_metrics.npz').open('xb') as f:np.savez_compressed(f,**npz,**metrics)
    print('REPORT',out/'report.json','SECONDS',report['seconds'],flush=True)


if __name__=='__main__':main()
