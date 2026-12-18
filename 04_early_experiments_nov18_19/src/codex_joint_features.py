"""Snapshot of existing gpu_joint.assemble; no top-level training execution.
Gap changes only val network predictions. f5r val comes from the equivalent
causal block directly; x_from_caus.py exports that block as float32.
"""
import sys, json, numpy as np
sys.path.insert(0, 'E:/avito/src')
from common import Split
from fk_feats import _infeed
from nn3_data import CAUS, caus_keep, W
CINF = ['uk_h_cent', 'uk_h_max', 'uk_s_cent', 'uk_c_cent', 'oc_d_rec', 'oc_bm25', 'ih_all', 'it_ctrs_all', 'tm_h_rate']
EXTRA = {}
def assemble(split, feeds=None):
    """split: val | test | trs1 (feeds = sorted subset of the held-out s1 feeds)."""
    tr = split == 'trs1'
    S = Split('train' if tr else split)
    if tr:
        held = np.load(f'{W}/train_s1_feeds.npy')
        Mh = S.M[held].astype(np.int64)
        loff = np.concatenate([[0], np.cumsum(Mh)])
        hi = np.searchsorted(held, feeds)
        assert (held[hi] == feeds).all()
        M = S.M[feeds].astype(np.int64)
        n = int(M.sum())
        off = np.concatenate([[0], np.cumsum(M)])
        loc = np.arange(n) - np.repeat(off[:-1], M)
        rg = np.repeat(S.c_off[feeds], M) + loc
        rl = np.repeat(loff[hi], M) + loc
        mask = np.load(f'{CAUS}/train_lag5/uk_c_feeds.npy')
        assert mask[feeds].all()
        ca_off = np.concatenate([[0], np.cumsum(np.where(mask, S.M, 0).astype(np.int64))[:-1]])
        rc = np.repeat(ca_off[feeds], M) + loc
        cdir = 'train_lag5'
    else:
        feeds = np.arange(S.n)
        M = S.M.astype(np.int64)
        n = int(S.c_off[-1])
        off = S.c_off.astype(np.int64)
        rg = rl = rc = slice(None)
        cdir = split
    cols = []
    F = np.asarray(S.col('c_f')[rg])
    cols += [(f'f{k + 1}', F[:, k]) for k in range(5)] + [('cat', np.asarray(S.col('c_cat')[rg]).astype(np.float32))]
    ts = np.asarray(S.col('ts')).astype(np.int64)[feeds] + 3 * 3600
    cols.append(('hour', np.repeat((ts // 3600 % 24).astype(np.float32), M)))
    for t in tags:
        p = np.load(f'{W}/nn_{t}_trs1_last.npy' if tr else f'{W}/nn_{t}{("G" if split == "val" and a.domain == "gap" else "L")}_{split}.npy', mmap_mode='r')
        p = np.asarray(p[rl]) if tr else np.asarray(p)
        for k in range(p.shape[1]):
            cols.append((f'nn_{t}_{k}', p[:, k]))
            if k < 2:
                z, r, _ = _infeed(p[:, k], off, M)
                cols += [(f'nn_{t}_{k}_z', z), (f'nn_{t}_{k}_rk', r)]
    zall = np.stack([dict(cols)[f'nn_{t}_0_z'] for t in tags])
    zs = zall.mean(0)
    cols.append(('nn_mean_z', zs.astype(np.float32)))
    if a.agree:
        fr2 = np.repeat(np.arange(len(M)), M)
        top = np.maximum.reduceat(zs, off[:-1])[fr2]
        cols += [('nn_std_z', zall.std(0).astype(np.float32)), ('nn_gap_top', (zs - top).astype(np.float32)), ('nn_aux_gap', (dict(cols)[f'nn_{tags[0]}_0_z'] - dict(cols)[f'nn_{tags[0]}_1_z']).astype(np.float32))]
    for b in blocks:
        A = np.load(f'{CAUS}/{cdir}/{b}.npy', mmap_mode='r')
        nm = json.load(open(f'{CAUS}/val/{b}_names.json'))
        A = np.asarray(A[rc]).astype(np.float32) if tr else np.asarray(A).astype(np.float32)
        for i in keep[b] if b in keep else range(len(nm)):
            cols.append(('c_' + nm[i], A[:, i]))
            if nm[i] in CINF:
                z, r, _ = _infeed(A[:, i], off, M)
                cols += [('c_' + nm[i] + '_z', z), ('c_' + nm[i] + '_rk', r)]
        del A
    if a.fin:
        for k in range(5):
            z, r, mu = _infeed(F[:, k], off, M)
            cols += [(f'f{k + 1}_z', z), (f'f{k + 1}_rk', r), (f'f{k + 1}_fm', mu)]
    if a.f5:
        A = np.load(f'{W}/x_{a.f5b}_trs1.npy', mmap_mode='r') if tr else np.load(f'{CAUS}/val/{a.f5b}.npy' if split == 'val' else f'{W}/x_{a.f5b}_test.npy')
        A = np.asarray(A[rl], dtype=np.float32) if tr else np.asarray(A, dtype=np.float32)
        nm5 = json.load(open(f'{W}/x_{a.f5b}_names.json'))
        for i, nme in enumerate(nm5):
            cols.append((nme, A[:, i]))
            if nme in ('f5n_d', 'f5p_d'):
                z, r, mu = _infeed(A[:, i], off, M)
                cols += [(nme + '_z', z), (nme + '_rk', r), (nme + '_fm', mu)]
        del A
    for xb in [v for v in a.xb.split(',') if v]:
        A = np.load(f'{W}/x_{xb}_trs1.npy', mmap_mode='r') if tr else np.load(f'{W}/x_{xb}_{split}.npy')
        A = np.asarray(A[rl], dtype=np.float32) if tr else np.asarray(A, dtype=np.float32)
        cols += [(nme, A[:, i]) for i, nme in enumerate(json.load(open(f'{W}/x_{xb}_names.json')))]
        del A
    lp = None
    if a.base:
        fr_ = np.repeat(np.arange(len(M)), M)
        lp = 0
        for t in a.base.split(','):
            pz = np.asarray(np.load(f'{W}/nn_{t}_trs1_last.npy', mmap_mode='r')[rl][:, 0] if tr else np.load(f'{W}/nn_{t}{("G" if split == "val" and a.domain == "gap" else "L")}_{split}.npy')[:, 0]).astype(np.float64)
            mx = np.maximum.reduceat(pz, off[:-1])[fr_]
            lp = lp + pz - (np.log(np.add.reduceat(np.exp(pz - mx), off[:-1]))[fr_] + mx)
        lp = lp / len(a.base.split(','))
    if tr:
        pos = np.asarray(S.col('c_pos')[rg]).astype(np.float32)
        mp = np.repeat(np.maximum.reduceat(pos, off[:-1]), M)
        EXTRA['pos'] = pos
        EXTRA['last'] = pos == mp
    if a.pos:
        if tr:
            cols += [('t_lpos', np.log1p(pos)), ('t_last', (pos == mp).astype(np.float32))]
        else:
            cols += [('t_lpos', np.full(n, np.nan, np.float32)), ('t_last', np.full(n, np.nan, np.float32))]
    X = np.empty((n, len(cols)), np.float32)
    for i, (_, v) in enumerate(cols):
        X[:, i] = v
    X[~np.isfinite(X)] = np.nan
    y = np.asarray(S.col('c_target')[rg]).astype(np.float32) if split != 'test' else None
    return (X, y, np.repeat(np.arange(len(feeds)), M), [c for c, _ in cols], S, lp)
