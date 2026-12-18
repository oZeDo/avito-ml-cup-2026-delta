"""Isolated K/IDCG(K)-weighted CE wrapper; shared trainer is never edited."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import Split
from nn3_model import rank_loss as original_rank_loss

W = Path('C:/Users/xkito/avito_work')
DEFAULT_STATS = W/'codex_ndcgw_v1'
PROTOCOL = 'full_idcg_cardinality_weighted_ce_fixed_train_mean_v1'
SOURCE_FILES = ('nn3_train.py', 'nn3_model.py', 'nn3_data.py', 'nn3_arch.py', 'nn_model.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''): h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    with Path(path).open('x', encoding='utf-8') as f: json.dump(data, f, indent=2)


def save_array(path, data):
    with Path(path).open('xb') as f: np.save(f, data, allow_pickle=False)


def idcg_weights(max_k):
    disc = 1/np.log2(np.arange(max_k, dtype=np.float64)+2)
    idcg = np.r_[0., np.cumsum(disc)]
    weights = np.zeros(max_k+1, np.float64)
    weights[1:] = np.arange(1, max_k+1)/idcg[1:]
    return idcg, weights


def loss_factory(mean_weight, max_candidates):
    assert np.isfinite(mean_weight) and mean_weight > 0
    _, weights = idcg_weights(max_candidates)
    normalized = (weights/mean_weight).astype(np.float32)
    cached = {}

    def weighted_ce(s, z, y, cm, wneg, mode='ce', lam=0.):
        if mode != 'ce' or lam != 0:
            raise ValueError('NDCGW requires CE and zero Lambda coefficient')
        if z.shape[1] > max_candidates:
            raise ValueError('Candidate count exceeds fixed train-statistics bound')
        yy = y.float()*cm
        k = yy.sum(1).long()
        if z.device not in cached:
            cached[z.device] = torch.as_tensor(normalized, device=z.device)
        weight = cached[z.device][k]
        ce, zero = original_rank_loss(s, z, yy, cm, wneg, 'ce', 0.)
        return ce*weight, zero

    return weighted_ce


def control_args(suffix):
    # Exact explicit options from snapshot jobs_m.txt lines68/74, verified
    # against actual server control log args INCLUDING the trainer defaults.
    seed = {'e': 21, 'f': 22}[suffix]
    return ('--tag cx_ce_'+suffix+' --init s5_g2'+suffix+
            ' --feeds devs1 --epochs .3 --stop_step 1500 --bias 3 --aux 2'
            ' --arch v3 --simx 1 --ta 1 --ta2 64 --rtok 1 --caus 1 --lr 1e-4'
            ' --warm 100 --ema .999 --eval_every 500 --workers 4 --seed '+str(seed)+
            ' --pred_test 1').split()


def capture_args(arguments):
    """Use the REAL shared parser, but stop before its first CUDA/data action."""
    import nn3_train
    class Captured(Exception):
        def __init__(self, namespace): self.namespace = namespace
    original_parse = argparse.ArgumentParser.parse_args
    def intercept(parser, args=None, namespace=None):
        parsed = original_parse(parser, arguments, namespace)
        raise Captured(parsed)
    argparse.ArgumentParser.parse_args = intercept
    try:
        nn3_train.main()
    except Captured as value:
        return vars(value.namespace)
    finally:
        argparse.ArgumentParser.parse_args = original_parse
    raise AssertionError('Shared parser was not captured')


def source_hashes():
    return {name: sha(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def controls_metadata():
    result = {}
    for suffix in ('e', 'f'):
        tag = 'cx_ce_'+suffix
        path = W/f'nn_{tag}_log.json'
        report = json.loads(path.read_text())
        parsed = capture_args(control_args(suffix))
        assert parsed == report['args'], {k: (parsed.get(k), report['args'].get(k))
                                         for k in parsed.keys() | report['args'].keys()
                                         if parsed.get(k) != report['args'].get(k)}
        assert report['final']['step'] == 1500
        checkpoint = W/f'nn_{tag}_last.pt'
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert ck['args'] == parsed and ck['step'] == 1500
        initial = W/f"nn_{parsed['init']}_last.pt"
        result[suffix] = {'args': parsed, 'command_args': control_args(suffix),
                         'log_path': str(path), 'log_sha256': sha(path),
                         'control_checkpoint_sha256': sha(checkpoint),
                         'init_checkpoint': str(initial), 'init_sha256': sha(initial)}
    return result


def collect_train():
    from nn3_data import select_feeds
    S = Split('train')
    feeds = select_feeds('devs1').astype(np.int64)
    counts = np.empty(len(feeds), np.int32)
    rh, yh = hashlib.sha256(), hashlib.sha256()
    target = S.col('c_target')
    for lo in range(0, len(feeds), 8000):
        hi = min(lo+8000, len(feeds)); fi = feeds[lo:hi]
        sizes = S.M[fi].astype(np.int64)
        off = np.r_[0, np.cumsum(sizes)]
        rows = np.repeat(S.c_off[fi]-off[:-1], sizes)+np.arange(off[-1])
        y = np.asarray(target[rows])
        assert np.isin(y, [0, 1]).all()
        counts[lo:hi] = np.add.reduceat(y.astype(np.int32), off[:-1])
        rh.update(np.ascontiguousarray(rows).tobytes())
        yh.update(np.ascontiguousarray(y).tobytes())
    return S, feeds, counts, rh.hexdigest(), yh.hexdigest()


def prepare(a):
    started = time.perf_counter()
    control = controls_metadata()
    S, feeds, k, row_sha, label_sha = collect_train()
    max_m = int(S.M[feeds].max())
    _, w = idcg_weights(max_m)
    values = w[k]
    mu = float(values.mean())
    out = Path(a.stats); out.mkdir(parents=True, exist_ok=False)
    save_array(out/'train_feeds.npy', feeds); save_array(out/'train_K.npy', k)
    stats = {'protocol': PROTOCOL, 'train_subset': 'devs1', 'feeds': len(feeds),
             'candidate_rows': int(S.M[feeds].astype(np.int64).sum()), 'max_candidates': max_m,
             'mean_weight': mu, 'zero_click_feeds': int((k == 0).sum()),
             'K_histogram': {str(v): int(n) for v,n in zip(*np.unique(k, return_counts=True))},
             'K_quantiles': np.quantile(k, [0, .5, .9, .99, 1]).tolist(),
             'weight_quantiles': np.quantile(values, [0, .5, .9, .99, 1]).tolist(),
             'normalized_weight_mean': float((values/mu).mean()),
             'normalizer_source': 'unweighted mean of K/full-IDCG(K) over devs1 TRAIN feeds only; K0 has weight0',
             'selection_hash': sha(out/'train_feeds.npy'), 'K_file_sha256': sha(out/'train_K.npy'),
             'compact_row_sha256': row_sha, 'compact_label_sha256': label_sha,
             'controls': control, 'shared_source_sha256': source_hashes(),
             'script_sha256': sha(__file__), 'seconds': time.perf_counter()-started}
    write_json(out/'stats.json', stats)
    print('PREPARED', json.dumps({k: stats[k] for k in ('feeds','candidate_rows','mean_weight','K_quantiles','weight_quantiles','zero_click_feeds','seconds')}), flush=True)


def load_stats(path):
    p = Path(path)
    s = json.loads((p/'stats.json').read_text())
    assert s['protocol'] == PROTOCOL and s['train_subset'] == 'devs1'
    assert s['script_sha256'] == sha(__file__)
    assert s['shared_source_sha256'] == source_hashes()
    assert s['selection_hash'] == sha(p/'train_feeds.npy') and s['K_file_sha256'] == sha(p/'train_K.npy')
    k = np.load(p/'train_K.npy'); _, weight = idcg_weights(s['max_candidates'])
    assert float(weight[k].mean()) == s['mean_weight']
    return s


def self_test():
    torch.manual_seed(17)
    # K0, K1, K2, K>30. Positive padding is intentionally dirty.
    sizes, ks = [5, 4, 8, 48], [0, 1, 2, 35]
    cm = torch.arange(48)[None, :] < torch.tensor(sizes)[:, None]
    y = torch.zeros(4, 48)
    for i,k in enumerate(ks): y[i, :k] = 1
    dirty = y.clone(); dirty[~cm] = 1
    z = torch.randn(4, 48, requires_grad=True)
    mu = 1.2345
    func = loss_factory(mu, 48)
    loss, lam = func(z, z, dirty, cm, (1-y)*cm)
    idcg, weights = idcg_weights(48)
    expected = []
    for i,k in enumerate(ks):
        lp = F.log_softmax(z[i, :sizes[i]], dim=0)
        expected.append(-lp[:k].sum()/(mu*idcg[k]) if k else lp.sum()*0.)
    expected = torch.stack(expected)
    torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-6)
    assert lam.eq(0).all() and loss[0] == 0
    grad = torch.autograd.grad(loss.sum(), z, retain_graph=True)[0]
    analytic = torch.zeros_like(z)
    for i,k in enumerate(ks):
        if k: analytic[i, :sizes[i]] = (k*torch.softmax(z[i, :sizes[i]], 0)-y[i, :sizes[i]])/(mu*idcg[k])
    torch.testing.assert_close(grad, analytic, atol=2e-7, rtol=2e-6)
    assert grad[~cm].eq(0).all() and grad[0].eq(0).all()
    assert weights[1] == 1 and idcg[35] > idcg[30]
    # Fixed normalizer never cancels against the current batch mean.
    for i in range(4):
        got = func(z[i:i+1], z[i:i+1], dirty[i:i+1], cm[i:i+1], ((1-y)*cm)[i:i+1])[0]
        torch.testing.assert_close(got[0], loss[i])
    # Constant K => constant raw weight; normalization makes loss/gradient no-op.
    for k in (1, 3):
        zz = torch.randn(3, 7, requires_grad=True); mask = torch.ones_like(zz, dtype=torch.bool)
        yy = torch.zeros_like(zz); yy[:, :k] = 1
        own = loss_factory(weights[k], 48)(zz, zz, yy, mask, 1-yy)[0]
        ce = original_rank_loss(zz, zz, yy, mask, 1-yy)[0]
        assert torch.equal(own, ce)
        assert torch.equal(torch.autograd.grad(own.sum(), zz, retain_graph=True)[0], torch.autograd.grad(ce.sum(), zz)[0])
    # AUX remains outside weighted rank_loss: demonstrate exact separate aux
    # gradient and combined click gradient with the ACTUAL shared aux function.
    from nn_model import aux_pos_loss
    rr = torch.randn(4, 48, 2, requires_grad=True)
    pos = torch.arange(48)[None, :].expand(4, -1)
    aux = aux_pos_loss(rr, pos, cm)
    total = loss.mean()+2*aux
    gz, gr = torch.autograd.grad(total, (z, rr), retain_graph=True)
    torch.testing.assert_close(gz, grad/4, atol=1e-7, rtol=1e-6)
    assert torch.equal(gr, torch.autograd.grad(2*aux, rr)[0])
    assert torch.isfinite(total) and torch.isfinite(gz).all() and torch.isfinite(gr).all()
    print('PASS algebra/analytic-gradient/K0/K1/multiclick/K35/padding/uniform/no-batch-normalization/aux fixtures', flush=True)


def fixture(a):
    torch.set_num_threads(4)
    self_test()
    if not a.stats: return
    path = Path(a.stats); stats = load_stats(path)
    assert controls_metadata() == stats['controls']
    S, feeds, counts, rows_sha, labels_sha = collect_train()
    assert np.array_equal(feeds, np.load(path/'train_feeds.npy'))
    assert np.array_equal(counts, np.load(path/'train_K.npy'))
    assert rows_sha == stats['compact_row_sha256'] and labels_sha == stats['compact_label_sha256']
    from nn3_data import Feeds
    selected = np.unique(np.r_[np.linspace(0,len(feeds)-1,12).astype(int), np.argmax(counts), 7999,8000,15999,16000])
    original = Feeds('train', 256, caus=0).cpu_batch(feeds[selected])
    mask = original['cm']; yy = original['y'].float()*mask
    assert np.array_equal(yy.sum(1).numpy(), counts[selected])
    expected_rows = np.concatenate([np.arange(S.c_off[f],S.c_off[f+1]) for f in feeds[selected]])
    assert np.array_equal(original['rows'].numpy(), expected_rows)
    z = torch.randn_like(yy, requires_grad=True)
    weighted = loss_factory(stats['mean_weight'], stats['max_candidates'])(z,z,original['y'],mask,(1-yy)*mask)[0]
    original_ce = original_rank_loss(z,z,yy,mask,(1-yy)*mask)[0]
    _, weights = idcg_weights(stats['max_candidates'])
    normalized = torch.tensor((weights[counts[selected]]/stats['mean_weight']).astype(np.float32))
    assert torch.equal(weighted, original_ce*normalized)
    g_weighted = torch.autograd.grad(weighted.sum(),z,retain_graph=True)[0]
    g_original = torch.autograd.grad(original_ce.sum(),z)[0]
    torch.testing.assert_close(g_weighted, g_original*normalized[:,None],atol=1e-7,rtol=2e-6)
    proof = {'passed':True,'protocol':PROTOCOL,'script_sha256':sha(__file__),
             'stats_sha256':sha(path/'stats.json'),'shared_source_sha256':source_hashes(),
             'all_control_args_match_actual_logs':True,'all_train_counts_recomputed_exact':True,
             'actual_batch_feeds':feeds[selected].tolist(),'actual_batch_K':counts[selected].tolist(),
             'actual_batch_rows':int(mask.sum()), 'padding_positive_labels':int(((original['y']>0)&~mask).sum()),
             'max_K':int(counts.max()),'normalized_train_mean':stats['normalized_weight_mean']}
    write_json(path/'fixtures.json',proof)
    print('PASS actual train counts/labels/row-order/padding and weighted-gradient gate',json.dumps(proof),flush=True)


def train(a, rest):
    path = Path(a.stats); stats = load_stats(path)
    proof = json.loads((path/'fixtures.json').read_text())
    assert proof['passed'] and proof['protocol']==PROTOCOL
    assert proof['script_sha256']==sha(__file__) and proof['stats_sha256']==sha(path/'stats.json')
    assert proof['shared_source_sha256']==source_hashes()
    expected_env = {'AVITO_CAUS':'E:/avito/cache_causal','CAUS_EXTRA':'f5r','AVITO_LAG':'5','AVITO_TEACHER':''}
    defaults = {'AVITO_CAUS':'E:/avito/cache_causal','AVITO_LAG':'5','AVITO_TEACHER':''}
    for name,value in expected_env.items():
        assert os.environ.get(name, defaults.get(name))==value,(name,os.environ.get(name),value)
    parsed = capture_args(rest)
    suffix = parsed['tag'].removeprefix('cx_ndcgw_')
    assert suffix in ('e','f') and parsed['tag']=='cx_ndcgw_'+suffix
    control = stats['controls'][suffix]
    expected_args = dict(control['args'],tag=parsed['tag'])
    assert parsed==expected_args,{k:(parsed.get(k),expected_args.get(k)) for k in parsed.keys()|expected_args.keys() if parsed.get(k)!=expected_args.get(k)}
    assert sha(control['log_path'])==control['log_sha256']
    assert sha(control['init_checkpoint'])==control['init_sha256']
    assert sha(W/f'nn_cx_ce_{suffix}_last.pt')==control['control_checkpoint_sha256']
    config_path = W/f"nn_{parsed['tag']}_ndcgw.json"
    assert not any((W/f"nn_{parsed['tag']}{s}").exists() for s in ('_last.pt','_log.json','_resume.pt','_ndcgw.json'))
    config = {'protocol':PROTOCOL,'mean_weight':stats['mean_weight'],'stats_path':str(path),
              'stats_sha256':sha(path/'stats.json'),'fixtures_sha256':sha(path/'fixtures.json'),
              'script_sha256':sha(__file__),'shared_source_sha256':source_hashes(),
              'matched_control':'cx_ce_'+suffix,'trainer_args':parsed,'control':control,
              'environment':expected_env,'aux_coefficient_unchanged':2.0,
              'normalization':'global train-only fixed mean; no minibatch normalization'}
    write_json(config_path,config)
    import nn3_model,nn3_train
    nn3_model.rank_loss=loss_factory(stats['mean_weight'],stats['max_candidates'])
    print('NDCGW CONFIG',json.dumps(config),flush=True)
    sys.argv=[sys.argv[0],*rest]
    nn3_train.main()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','check','train'])
    parser.add_argument('--stats',default=None)
    args,remaining=parser.parse_known_args()
    if args.stats is None: args.stats='' if args.mode=='check' else str(DEFAULT_STATS)
    if args.mode!='train' and remaining: parser.error('unexpected arguments: '+' '.join(remaining))
    {'prepare':lambda:prepare(args),'check':lambda:fixture(args),'train':lambda:train(args,remaining)}[args.mode]()
