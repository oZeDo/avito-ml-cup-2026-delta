"""Train-only HISTORY embedding repair, isolated preparation and prediction.

No labels enter preparation. Original caches, candidate embeddings, checkpoints,
L/G predictions and shared trainers are never modified. Prediction outputs R/RG.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from common import Split


def digest(x):
    x = np.ascontiguousarray(x)
    return hashlib.sha256(memoryview(x).cast('B')).hexdigest()


def write_npy_new(path, array):
    """Exclusive creation: concurrent/repeated runs cannot clobber a result."""
    with Path(path).open('xb') as f:
        np.save(f, array, allow_pickle=False)


def write_json_new(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


def update_latest(best, positions, timestamps, embedding_indices):
    """Latest timestamp wins; equal timestamps choose largest embedding index."""
    assert np.all(timestamps > 0) and np.all(embedding_indices >= 0)
    packed = (timestamps.astype(np.uint64) << np.uint64(32)) | embedding_indices.astype(np.uint64)
    np.maximum.at(best, positions, packed)


def prepare(a):
    started = time.perf_counter(); out = Path(a.pack)
    out.mkdir(parents=True, exist_ok=False)
    train = Split('train'); destinations = {s: Split(s) for s in ('val', 'test')}
    # Coverage target is HISTORY ONLY. Candidate embeddings remain unchanged.
    targets = np.unique(np.concatenate([S.col('h_item')[(S.col('h_emb') < 0) & (S.col('h_item') > 0)]
                                       for S in destinations.values()]))
    lookup = np.full(int(targets.max()) + 1, -1, np.int32)
    lookup[targets] = np.arange(len(targets), dtype=np.int32)
    latest = np.zeros(len(targets), np.uint64)
    train_ts = np.asarray(train.col('ts'), dtype=np.int64)
    assert all(train_ts.max() < S.col('ts').min() for S in destinations.values())
    for p, off in (('c', train.c_off), ('h', train.h_off)):
        ids, emb = train.col(p + '_item'), train.col(p + '_emb')
        for start in range(0, len(ids), a.chunk):
            ii = np.asarray(ids[start:start + a.chunk]); valid = (ii > 0) & (ii < len(lookup))
            pp = np.full(len(ii), -1, np.int32); pp[valid] = lookup[ii[valid]]
            at = np.flatnonzero(pp >= 0); ee = np.asarray(emb[start:start + a.chunk])[at]
            ok = ee >= 0; at = at[ok]; ee = ee[ok]
            feeds = np.searchsorted(off[1:], start + at, side='right')
            update_latest(latest, pp[at], train_ts[feeds], ee)
            if start % (a.chunk * 10) == 0:
                print('scan', p, start, len(ids), 'recovered_items', int((latest > 0).sum()),
                      'seconds', round(time.perf_counter() - started, 1), flush=True)
    del lookup
    source_emb = (latest & np.uint64(0xffffffff)).astype(np.int32)
    source_ts = (latest >> np.uint64(32)).astype(np.int64)
    table = train.emb(); summary = {}
    for split, S in destinations.items():
        d = out / split; d.mkdir()
        hi, he = S.col('h_item'), S.col('h_emb')
        rows = np.flatnonzero((he < 0) & (hi > 0))
        pos = np.searchsorted(targets, hi[rows]); assert np.array_equal(targets[pos], hi[rows])
        good = latest[pos] > 0; rows, pos = rows[good], pos[good]
        compact, codes = np.unique(pos, return_inverse=True)
        item_ids = targets[compact].astype(np.int32)
        indices, times = source_emb[compact], source_ts[compact]
        assert np.all(times < S.col('ts').min())
        order = np.argsort(indices); vectors = np.empty((len(compact), 128), np.int8)
        vectors[order] = table[indices[order]]
        arrays = {'rows': rows.astype(np.int64), 'codes': codes.astype(np.int32),
                  'item_ids': item_ids, 'vectors': vectors,
                  'source_embedding_idx': indices, 'source_timestamp': times}
        for name, array in arrays.items(): write_npy_new(d / (name + '.npy'), array)
        meta = {'split': split, 'source': 'train only; candidates and histories; labels never read',
                'selection': 'latest valid feed timestamp, deterministic maximum embedding index on timestamp ties',
                'rows': len(rows), 'items': len(compact), 'base_embedding_rows': int(S.emb().shape[0]),
                'history_rows': len(he), 'history_item_sha256': digest(hi), 'history_emb_sha256': digest(he),
                'candidate_emb_sha256': digest(S.col('c_emb')), 'source_max_timestamp': int(times.max()),
                'destination_min_timestamp': int(S.col('ts').min()),
                'array_sha256': {n: digest(v) for n, v in arrays.items()}}
        write_json_new(d / 'meta.json', meta); summary[split] = meta
    write_json_new(out / 'ready.json', {'splits': summary, 'seconds': time.perf_counter() - started,
                                      'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print('PREPARED', out, 'seconds', time.perf_counter() - started, flush=True)


class RepairPack:
    def __init__(self, root, split):
        root = Path(root); assert (root / 'ready.json').exists(), 'Preparation is incomplete'
        d = root / split; self.meta = json.loads((d / 'meta.json').read_text())
        self.arrays = {n: np.load(d / (n + '.npy'), mmap_mode='r') for n in self.meta['array_sha256']}
        for n, v in self.arrays.items(): assert digest(v) == self.meta['array_sha256'][n], n
        self.rows = self.arrays['rows']; self.codes = self.arrays['codes']; self.vectors = self.arrays['vectors']
        assert self.rows.dtype == np.int64 and self.codes.dtype == np.int32 and self.vectors.dtype == np.int8
        assert self.vectors.shape == (self.meta['items'], 128)
        assert np.all(np.diff(self.rows) > 0) and np.all((self.codes >= 0) & (self.codes < len(self.vectors)))
        S = Split(split)
        assert digest(S.col('h_item')) == self.meta['history_item_sha256']
        assert digest(S.col('h_emb')) == self.meta['history_emb_sha256']
        assert digest(S.col('c_emb')) == self.meta['candidate_emb_sha256']
        assert np.all(S.col('h_emb')[self.rows] == -1)
        assert np.array_equal(S.col('h_item')[self.rows], self.arrays['item_ids'][self.codes])
        assert np.all(self.arrays['source_timestamp'] < S.col('ts').min())


class RepairFeeds:
    """Pickle-safe Feeds adapter. Only a private in-memory h_emb copy is changed."""
    def __init__(self, split, pack, hist_max=256, caus=0, enabled=True):
        from nn3_data import Feeds
        self.base = Feeds(split, hist_max, caus=caus)
        self.split = split; self.pack = str(pack); self.enabled = enabled; self.S = None

    def __getstate__(self):
        state = self.__dict__.copy(); state['S'] = None
        return state

    def open(self):
        if self.S is not None: return self
        self.base.open(); self.S = self.base.S
        if self.enabled:
            pack = RepairPack(self.pack, self.split)
            he = self.base.c['h_emb'].copy()
            assert len(he) == pack.meta['history_rows']
            he[pack.rows] = pack.meta['base_embedding_rows'] + pack.codes
            self.base.c['h_emb'] = he
        return self

    def cpu_batch(self, fid, seed=0):
        self.open()
        return self.base.cpu_batch(fid, seed)


def repaired_table(split, pack, device='cuda', enabled=True):
    import torch
    from nn3_data import Table
    table = Table(split, dev=device)
    if enabled:
        data = RepairPack(pack, split)
        assert table.remap is None and len(table.E) == data.meta['base_embedding_rows']
        table.E = torch.cat([table.E, torch.from_numpy(np.array(data.vectors)).to(device)], dim=0)
    return table


def load_model(tag, work, device):
    import torch
    from nn3_arch import RankerV3
    from nn3_data import caus_dim
    ck = torch.load(Path(work) / f'nn_{tag}_last.pt', map_location='cpu', weights_only=False)
    g = ck['args']; assert g['arch'] == 'v3'
    kw = {k: g[k] for k in ('d', 'heads', 'hist_layers', 'cand_layers', 'drop', 'simx', 'feat2', 'ta', 'dcn', 'norm')}
    kw.update(caus=caus_dim() if g.get('caus') else 0, aux_n=5 if g.get('aux_x') else 2,
              htok=int(g.get('htok', 0) or g.get('htask', 0) > 0), ta2k=g.get('ta2k', 1))
    for k in ('aux_layer', 'rtok', 'auxp', 'ta2', 'ta2_freeze', 'ta2nl', 'ta2f', 'crank', 'cbins', 'cdeep', 'chead'):
        kw[k] = g.get(k, 0)
    model = RankerV3(**kw).to(device); model.load_state_dict(ck['model'], strict=True); model.eval()
    return model, g


def configure(a):
    # Imports of nn3_data must occur AFTER configuring its import-time globals.
    root = Path(a.caus_root)
    chosen = root / 'gap14' if a.domain == 'gap' else (root / 'all5' if a.extra == 'f5q' else root)
    os.environ['AVITO_CAUS'] = str(chosen); os.environ['CAUS_EXTRA'] = a.extra
    for block in ('uk_c', 'oc_c', 'fs_c', 'tm_c', a.extra):
        assert (chosen / a.split / (block + '.npy')).exists(), (chosen, block)


def prediction(a):
    configure(a)
    import torch
    from nn3_train import predict
    assert a.split == 'val' or a.domain == 'ordinary', 'Gap test has no defined protocol'
    suffix = 'RG' if a.domain == 'gap' else 'R'
    paths = [Path(a.work) / f'nn_{t}{suffix}_{a.split}.npy' for t in a.tags.split(',')]
    assert not any(p.exists() or p.with_suffix('.json').exists() for p in paths), 'Refusing to overwrite existing R/RG artifacts'
    torch.cuda.set_per_process_memory_fraction(a.vram_frac)
    table = repaired_table(a.split, a.pack)
    for tag, destination in zip(a.tags.split(','), paths):
        started = time.perf_counter(); model, g = load_model(tag, a.work, 'cuda')
        assert (tag.startswith('s5_') and a.extra == 'f5r') or (tag.startswith('j2') and a.extra == 'f5q'), 'Wrong source sensor block'
        feeds = RepairFeeds(a.split, a.pack, g['hist_max'], caus=g.get('caus', 0))
        p = predict(model, feeds, table, aux=g.get('aux', 0) > 0, cells=a.cells, workers=a.workers)
        assert p.shape[0] == Split(a.split).c_off[-1] and np.isfinite(p).all()
        write_npy_new(destination, p)
        write_json_new(destination.with_suffix('.json'), {'tag': tag, 'domain': a.domain, 'extra': a.extra,
            'pack': str(a.pack), 'history_only': True, 'checkpoint_args': g, 'shape': list(p.shape),
            'gap_protocol': 'Raw train-only history repair is identical in ordinary/gap; gap changes causal feature archive only',
            'sha256': digest(p), 'seconds': time.perf_counter() - started})
        print('PREDICTED', destination, p.shape, 'seconds', time.perf_counter() - started, flush=True)
        del model; torch.cuda.empty_cache()


def self_test(a):
    import tempfile
    best = np.zeros(3, np.uint64)
    update_latest(best, np.array([0, 0, 1, 0]), np.array([3, 2, 5, 3]), np.array([1, 9, 2, 7]))
    assert (best >> np.uint64(32)).tolist() == [3, 5, 0]
    assert (best & np.uint64(0xffffffff)).tolist() == [7, 2, 0]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'x.npy'; write_npy_new(p, np.array([1]))
        try: write_npy_new(p, np.array([2]))
        except FileExistsError: pass
        else: raise AssertionError('overwrite was accepted')
        assert np.load(p).tolist() == [1]
    print('PASS latest-timestamp/tie/no-overwrite tests', flush=True)
    if not a.pack: return
    configure(a)
    import pickle
    import torch
    from nn3_data import Feeds, Table
    torch.set_num_threads(4); torch.manual_seed(1)
    pack = RepairPack(a.pack, a.split); S = Split(a.split)
    fi = np.unique(np.searchsorted(S.h_off[1:], pack.rows, side='right'))
    chosen = fi[np.argsort(S.M[fi])[:3]]
    no_repair = np.setdiff1d(np.arange(S.n), fi)
    if len(no_repair): chosen = np.r_[chosen, no_repair[np.argmin(S.M[no_repair])]]
    model, g = load_model(a.tag, a.work, 'cpu')
    base = Feeds(a.split, g['hist_max'], caus=g.get('caus', 0))
    adapter0 = RepairFeeds(a.split, a.pack, g['hist_max'], caus=g.get('caus', 0), enabled=False)
    adapter1 = RepairFeeds(a.split, a.pack, g['hist_max'], caus=g.get('caus', 0))
    b0, bn, b1 = base.cpu_batch(chosen), adapter0.cpu_batch(chosen), adapter1.cpu_batch(chosen)
    for k in b0:
        assert torch.allclose(b0[k], bn[k], rtol=0, atol=0, equal_nan=True), k
        if k != 'he': assert torch.allclose(b0[k], b1[k], rtol=0, atol=0, equal_nan=True), k
    assert ((b0['he'] < 0) & (b1['he'] >= pack.meta['base_embedding_rows']) & b0['hm']).any()
    # Actual spawn serialization must reopen and reapply exactly once.
    reopened = pickle.loads(pickle.dumps(adapter1)).cpu_batch(chosen)
    assert torch.equal(reopened['he'], b1['he'])
    T = Table(a.split, dev='cpu'); gb = T.to_gpu(b0, dev='cpu'); gn = T.to_gpu(bn, dev='cpu')
    T.E = torch.cat([T.E, torch.from_numpy(np.array(pack.vectors))], dim=0)
    gr = T.to_gpu(b1, dev='cpu')
    assert torch.equal(gb['C'], gr['C']) and torch.equal(gb['c_ok'], gr['c_ok'])
    assert (gr['H'][~gr['hm']] == 0).all() and torch.equal(gb['hm'], gr['hm'])
    assert torch.isfinite(gr['H']).all() and gr['H'].dtype == torch.float32
    with torch.inference_mode():
        s0, r0 = model(gb); sn, rn = model(gn); sr, rr = model(gr)
    assert torch.equal(s0, sn) and torch.equal(r0, rn), 'No-repair identity failed'
    assert torch.isfinite(sr).all() and torch.isfinite(rr).all()
    result = {'tag': a.tag, 'feeds': chosen.tolist(), 'shape': list(sr.shape),
              'repaired_history_events': int((gr['h_ok'] & ~gb['h_ok']).sum()),
              'max_score_change': float((sr - s0).abs().max()), 'identity_without_repair': True,
              'candidate_tensor_unchanged': True, 'padding_valid': True, 'pickle_reopen_valid': True}
    print('PASS actual checkpoint CPU batch', json.dumps(result), flush=True)
    if a.report: write_json_new(a.report, result)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare'); prep.add_argument('--pack', required=True); prep.add_argument('--chunk', type=int, default=8000000)
    pred = sub.add_parser('predict'); pred.add_argument('--tags', required=True); pred.add_argument('--pack', required=True)
    pred.add_argument('--workers', type=int, default=4); pred.add_argument('--cells', type=int, default=30000)
    pred.add_argument('--vram-frac', type=float, default=.7)
    test = sub.add_parser('self-test'); test.add_argument('--pack'); test.add_argument('--tag', default='s5_g2e'); test.add_argument('--report')
    for parser in (pred, test):
        parser.add_argument('--work', default='C:/Users/xkito/avito_work')
        parser.add_argument('--split', choices=['val', 'test'], default='val')
        parser.add_argument('--domain', choices=['ordinary', 'gap'], default='ordinary')
        parser.add_argument('--extra', choices=['f5r', 'f5q'], default='f5r')
        parser.add_argument('--caus-root', default='E:/avito/cache_causal')
    a = ap.parse_args()
    {'prepare': prepare, 'predict': prediction, 'self-test': self_test}[a.action](a)


if __name__ == '__main__': main()
