"""CPU replay for a from-scratch Sep 15 cutoff and genuinely randomized official val.

Run: .venv/Scripts/python.exe src/codex_temporal_refit_stand.py
For a new recipe, import `make_plan`, `batches` and `paired_report`. `batches`
can return the requested raw columns for a cutoff refit or label-free prediction.
All IDs in a plan index the local flattened Split cache. Predictions must be
recorded in the order in which the query loader yields rows. No learned
randomization indicator, legacy model, scaler, or cross-feed feature is loaded.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

from common import Split, ndcg_groups

MSK = timezone(timedelta(hours=3))
CUTOFF = int(datetime(2026, 9, 15, tzinfo=MSK).timestamp())
SEED = 20261117
CANDIDATE = {'c_cat', 'c_item', 'c_emb', 'c_f'}
HISTORY = {'h_cat', 'h_item', 'h_emb', 'h_es', 'h_et'}
FEED = {'M', 'H', 'ts', 'user_id', 'feed_id', 'user_emb'}
DEFAULT_WORK = Path('C:/Users/xkito/avito_work/codex_temporal_refit_20261117')


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def make_plan(train, val, fit_limit=0, diagnostic_per_day=4096):
    train_ts = train.col('ts'); val_ts = val.col('ts')
    fit = np.flatnonzero(train_ts < CUTOFF)
    if fit_limit:
        fit = np.sort(np.random.default_rng(SEED).choice(fit, fit_limit, replace=False))
    # The train diagnostic spans natural, mixed exposure. Sampling depends only
    # on the calendar and a fixed RNG, never on targets or an old ranker's mask.
    day = (train_ts.astype(np.int64) + 10800) // 86400
    rng = np.random.default_rng(SEED + 1); diagnostic = []
    for d in (17, 18, 19):
        num = int(datetime(2026, 9, d, tzinfo=MSK).timestamp() + 10800) // 86400
        pool = np.flatnonzero(day == num)
        diagnostic.extend(rng.choice(pool, min(len(pool), diagnostic_per_day), replace=False))
    diagnostic = np.sort(diagnostic).astype(np.int64)
    official = np.arange(val.n, dtype=np.int64)
    assert len(fit) and np.all(train_ts[fit] < CUTOFF) and np.all(val_ts > CUTOFF)
    assert np.all(train_ts[diagnostic] > CUTOFF) and not np.intersect1d(fit, diagnostic).size
    return {'fit':fit, 'train_diagnostic':diagnostic, 'official':official}


def selected_rows(offsets, feeds):
    n = offsets[feeds + 1] - offsets[feeds]
    packed = np.r_[0, np.cumsum(n)]
    rows = np.repeat(offsets[feeds] - packed[:-1], n) + np.arange(packed[-1], dtype=np.int64)
    return rows, packed


def batches(split, feeds, fields, purpose, batch_size=2048):
    fields = set(fields)
    allowed = CANDIDATE | HISTORY | FEED
    if purpose == 'fit':
        if split.name != 'train' or np.any(split.col('ts')[feeds] >= CUTOFF):
            raise ValueError('Fit rows exceed the prespecified training time boundary')
        allowed = allowed | {'c_target', 'c_pos'}
    elif purpose in ('predict', 'measure'):
        if np.any(split.col('ts')[feeds] <= CUTOFF):
            raise ValueError('Query rows precede the observation window')
        if purpose == 'measure':
            allowed = {'c_target'}
    else:
        raise ValueError(purpose)
    if fields - allowed:
        raise ValueError(f'{purpose} disallows {fields - allowed}')
    data = {k:split.col(k) for k in fields}
    for start in range(0, len(feeds), batch_size):
        f = feeds[start:start+batch_size]; rows, off = selected_rows(split.c_off, f)
        b = {'indices':f, 'offsets':off}
        if fields & HISTORY:
            hr, b['history_offsets'] = selected_rows(split.h_off, f)
        for k in fields:
            b[k] = data[k][hr if k in HISTORY else f if k in FEED else rows]
        yield b


def cat_codes(values):
    # The raw signed int8 category is a dictionary code; use all 256 bit patterns.
    return values.view(np.uint8).astype(np.int32)


def context_bin(b):
    off = b['history_offsets']; n = np.minimum(np.diff(off), 16)
    compact = np.r_[0, np.cumsum(n)]
    f = np.repeat(np.arange(len(n), dtype=np.int32), n)
    ix = np.repeat(off[:-1] - compact[:-1], n) + np.arange(compact[-1])
    hcat = cat_codes(b['h_cat'][ix]); known = hcat != 0
    counts = np.bincount(f[known]*256+hcat[known], minlength=len(n)*256)
    rowf = np.repeat(np.arange(len(n), dtype=np.int32), np.diff(b['offsets']))
    cat = cat_codes(b['c_cat']); hits = counts[256*rowf + cat]
    return cat*5 + np.searchsorted([1,2,4,8], hits, side='right')


def fitted_tables(train, fit):
    hits = np.zeros(256*5, dtype=np.int64); trials = np.zeros_like(hits)
    for b in batches(train, fit, {'c_cat', 'h_cat', 'c_target'}, 'fit'):
        k = context_bin(b); y = b['c_target']
        assert np.all((y == 0) | (y == 1))
        trials += np.bincount(k, minlength=len(trials))
        hits += np.bincount(k[y == 1], minlength=len(trials))
    n = trials.reshape(256, 5); h = hits.reshape(256, 5); prior = hits.sum()/trials.sum()
    cat = (h.sum(1) + 200*prior) / (n.sum(1) + 200)
    cat_hist = (h + 100*cat[:,None]) / (n + 100)
    return np.column_stack((np.repeat(cat, 5), cat_hist.ravel())), int(trials.sum())


def label_blind_ties(raw, b):
    # A fixed hash breaks exact ties, shared across controls. Return integer
    # ordinal scores so serializing to float32 preserves the chosen order.
    n = np.diff(b['offsets']); groups = np.repeat(np.arange(len(n)), n)
    items = b['c_item'].astype(np.uint64)
    x = (b['feed_id'].astype(np.uint64)[groups] << np.uint64(32)) | items
    x ^= x >> np.uint64(30); x *= np.uint64(0xbf58476d1ce4e5b9)
    x ^= x >> np.uint64(27); x *= np.uint64(0x94d049bb133111eb); x ^= x >> np.uint64(31)
    order = np.lexsort((items, x, raw, groups)); rank = np.empty(len(order), np.float32)
    rank[order] = np.arange(len(order)) - np.repeat(b['offsets'][:-1], n)
    return rank


def predict_tables(split, feeds, tables):
    output = []
    for b in batches(split, feeds, {'c_cat', 'h_cat', 'feed_id', 'c_item'}, 'predict'):
        p = tables[context_bin(b)]
        output.append(np.column_stack([label_blind_ties(p[:,k], b) for k in range(2)]))
    return np.concatenate(output)


def paired_report(split, feeds, left, right):
    """Score two already fixed arrays in query order against held-out outcomes."""
    m = np.asarray(split.M[feeds]); off = np.r_[0, np.cumsum(m)]
    if left.shape != (off[-1],) or right.shape != left.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Invalid score arrays for selected feed rows')
    targets = np.concatenate([b['c_target'] for b in batches(split,feeds,{'c_target'},'measure')])
    a = ndcg_groups(targets, left, off); b = ndcg_groups(targets, right, off)
    ts = split.col('ts')[feeds].astype(np.int64); day = (ts+10800)//86400
    uid = split.col('user_id')[feeds].astype(np.int64); fid = split.col('feed_id')[feeds].astype(np.int64)
    user = np.where(uid>0,uid,-fid-1); masks={'overall':np.ones(len(m),bool)}
    for d in np.unique(day):
        date = str(np.datetime64('1970-01-01') + np.timedelta64(d,'D')); masks[date] = day==d
    for lo,hi in [(5,30),(30,60),(60,120),(120,302)]:
        masks[f'M_{lo}_{hi-1}']=(m>=lo)&(m<hi)
    result={}
    for name,mask in masks.items():
        if not mask.any():
            continue
        d=b[mask]-a[mask]; _,g=np.unique(user[mask],return_inverse=True); nu=int(g.max()+1); delta=d.mean()
        sums=np.bincount(g,weights=d-delta); se=np.sqrt(np.sum(sums*sums)*nu/(nu-1))/len(d) if nu>1 else None
        result[name]={'n':len(d),'n_users':nu,'mean_M':float(m[mask].mean()),'baseline':float(a[mask].mean()),
                      'candidate':float(b[mask].mean()),'delta':float(delta),
                      'ci95_cluster_user':[float(delta-1.96*se),float(delta+1.96*se)] if se is not None else None}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-limit',type=int,default=0,help='0 trains on the entire eligible prefix')
    parser.add_argument('--diagnostic-per-day',type=int,default=4096)
    parser.add_argument('--out',type=Path,default=DEFAULT_WORK); args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    train=Split('train'); val=Split('val'); plan=make_plan(train,val,args.fit_limit,args.diagnostic_per_day)
    # Fail closed on target access at predict time or accidentally fitting a query row.
    for split,indices,columns,mode in [(val,plan['official'][:1],{'c_target'},'predict'),(train,plan['train_diagnostic'][:1],{'c_target'},'fit')]:
        try:
            next(batches(split,indices,columns,mode))
        except ValueError:
            continue
        raise AssertionError('Expected access check to fail')
    tables,n_train_rows=fitted_tables(train,plan['fit']); source_latest=int(train.col('ts')[plan['fit']].max())
    print('fitted',len(plan['fit']),n_train_rows,flush=True)
    config={'source_latest_ts':source_latest, 'source_latest_msk':datetime.fromtimestamp(source_latest,MSK).isoformat(),
            'cutoff_exclusive_msk':datetime.fromtimestamp(CUTOFF,MSK).isoformat(),'fit_feeds':len(plan['fit']),'fit_rows':n_train_rows,
            'indexes_sha256':{k:digest(v) for k,v in plan.items()}, 'train_source':'feed timestamps; outcome delay unavailable',
            'controls':['smoothed category CTR','smoothed category CTR conditional on first 16 history-event category matches'],
            'smoothing_exposures':[200,100],'seed':SEED,'queries':{},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    sources={'official':val,'train_diagnostic':train}; scores={}
    for name,split in sources.items():
        f=plan[name]; scores[name]=predict_tables(split,f,tables)
        ages=(split.col('ts')[f].astype(np.int64)-source_latest)/86400
        config['queries'][name]={'feed_age_days_quantiles_0_25_50_75_100':np.quantile(ages,[0,.25,.5,.75,1]).tolist(),
                                 'feed_count':len(f),'scores_sha256':digest(scores[name])}
    # Seal both predictions before measuring either cohort.
    np.savez_compressed(args.out/'replay_inputs.npz',**plan, **{k+'_scores':p for k,p in scores.items()},thresholds=tables)
    for name,split in sources.items():
        config['queries'][name]['paired']=paired_report(split,plan[name],scores[name][:,0],scores[name][:,1]); print(name,config['queries'][name]['paired']['overall'],flush=True)
    (args.out/'report.json').write_text(json.dumps(config,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
