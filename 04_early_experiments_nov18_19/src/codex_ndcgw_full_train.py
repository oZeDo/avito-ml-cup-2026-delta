"""One fixed scratch d5s1 weighted-CE pair, with stamped resumable checkpoints.

Shared trainer, short wrapper, data, optimizer and RNG handling remain unchanged.
Every restart enters this wrapper and verifies the objective before restoration.
"""
import argparse
import ast
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import codex_ndcgw_train as short
from common import Split

W = short.W
PACK = W/'codex_ndcgw_full_v1'
PROTOCOL = 'scratch_d5s1_full_idcg_ce_fixed_feed_mean_resume_v1'
SHORT_SHA = 'a1755afbafb2732b692bf63b52d840339ba08902f67d4a55e498291da93d2ce5'
MU = 1.1326281806215777
TOTAL = 88398
ENV = {'AVITO_CAUS':'E:/avito/cache_causal/all5','CAUS_EXTRA':'f5q',
       'AVITO_LAG':'5','AVITO_TEACHER':'','AVITO_NP_BATCH':'1'}
STAMP = 'codex_ndcgw_full_objective'
sha, write_json, save_array = short.sha, short.write_json, short.save_array


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def require_env():
    for k,v in ENV.items():
        assert os.environ.get(k, '' if k=='AVITO_TEACHER' else '5' if k=='AVITO_LAG' else None)==v,(k,os.environ.get(k),v)
    assert sha(short.__file__)==SHORT_SHA


def sources():
    return {**short.source_hashes(), 'codex_ndcgw_train.py':sha(short.__file__),
            'common.py':sha(Path(__file__).with_name('common.py')),
            'caus_stats_f5q.npy':sha(W/'caus_stats_f5q.npy')}


def control_args(seed):
    return (f'--tag j2k{seed} --feeds d5s1 --epochs 6 --bias 3 --aux 2.0 --arch v3'
            f' --simx 1 --ta 1 --caus 1 --rtok 1 --ta2 64 --ema .999'
            f' --eval_every 10000 --workers 5 --seed {seed} --pred_test 1 --resume_auto 1').split()


def stable_checkpoint(path):
    # Controls are still running and overwrite last.pt. Read a byte snapshot;
    # retry only a transient partially-written file, never modify its writer.
    for attempt in range(3):
        try:
            data=Path(path).read_bytes()
            ck=torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
            return ck,hashlib.sha256(data).hexdigest()
        except (OSError,RuntimeError,EOFError,ValueError):
            if attempt==2: raise
            time.sleep(.5)


def control_snapshot(seed):
    tag=f'j2k{seed}'; expected=short.capture_args(control_args(seed))
    ck,digest=stable_checkpoint(W/f'nn_{tag}_last.pt')
    assert ck['args']==expected
    path=W/f'nn_{tag}_log.json'
    if path.exists():
        try: log_args=json.loads(path.read_text())['args']
        except json.JSONDecodeError: log_args=None  # live final log is being written
        if log_args is not None: assert log_args==expected
    return {'tag':tag,'args':expected,'snapshot_checkpoint_sha256':digest,
            'snapshot_step':int(ck['step']),'snapshot_time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'run_history':control_run_history(seed),
            'mutable_control_policy':'snapshot SHA is provenance only; later starts compare args, never require live file SHA unchanged'}


def control_run_history(seed):
    path=W/f'nn_j2k{seed}.log'; raw=path.read_bytes(); txt=raw.decode('utf-8',errors='replace')
    attempts=re.findall(r'\[run_nn3 [^\]]*\] start #(\d+)',txt)
    resumed=[int(v) for v in re.findall(r'resumed at step (\d+)',txt)]
    assert attempts,'Cannot establish control launcher history'
    return {'log_path':str(path),'log_snapshot_sha256':hashlib.sha256(raw).hexdigest(),
            'start_count':len(attempts),'launcher_attempt_numbers':[int(v) for v in attempts],
            'resume_count':len(resumed),'resume_steps':resumed,
            'pairing_lost':len(attempts)>1 or bool(resumed),
            'observed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}


def collect_train():
    from nn3_data import select_feeds
    S=Split('train'); feeds=select_feeds('d5s1').astype(np.int64)
    k=np.empty(len(feeds),np.int32); rows_hash=hashlib.sha256(); labels_hash=hashlib.sha256()
    y=S.col('c_target')
    for lo in range(0,len(feeds),8000):
        hi=min(lo+8000,len(feeds)); fi=feeds[lo:hi]; sizes=S.M[fi].astype(np.int64)
        offsets=np.r_[0,np.cumsum(sizes)]
        rows=np.repeat(S.c_off[fi]-offsets[:-1],sizes)+np.arange(offsets[-1])
        yy=np.asarray(y[rows]); assert np.isin(yy,[0,1]).all()
        k[lo:hi]=np.add.reduceat(yy.astype(np.int32),offsets[:-1])
        rows_hash.update(rows.tobytes()); labels_hash.update(np.ascontiguousarray(yy).tobytes())
    return S,feeds,k,rows_hash.hexdigest(),labels_hash.hexdigest()


def batch_stats(S,feeds,k,mu):
    from nn3_data import make_batches
    _,weight=short.idcg_weights(int(S.M[feeds].max()))
    population=np.zeros(S.n,np.float64); population[feeds]=weight[k]/mu
    scheduled=len(make_batches(S.M,feeds,10000,True,0,1024))*6
    assert scheduled==TOTAL
    result={}
    for seed in (21,22):
        batches=make_batches(S.M,feeds,10000,True,seed*100,1024)
        hh=hashlib.sha256()
        for fi in batches:
            hh.update(np.asarray([len(fi)],np.int64).tobytes()); hh.update(fi.astype(np.int64).tobytes())
        means=np.array([population[fi].mean() for fi in batches])
        result[str(seed)]={'batches':len(batches),'feed_rows':int(sum(map(len,batches))),
                          'batch_order_sha256':hh.hexdigest(),
                          'step_average_normalized_weight':float(means.mean()),
                          'batch_weight_quantiles':np.quantile(means,[0,.25,.5,.75,1]).tolist()}
    assert result['21']['batches']==14733 and result['22']['batches']==14734
    return result


def prepare(a):
    require_env(); started=time.perf_counter()
    controls={str(seed):control_snapshot(seed) for seed in (21,22)}
    S,feeds,k,rows_hash,labels_hash=collect_train()
    _,weights=short.idcg_weights(int(S.M[feeds].max()))
    mu=float(weights[k].mean()); assert mu==MU
    assert len(feeds)==1853872 and int(S.M[feeds].astype(np.int64).sum())==145021457
    out=Path(a.pack); out.mkdir(parents=True,exist_ok=False)
    save_array(out/'train_feeds.npy',feeds); save_array(out/'train_K.npy',k)
    bs=batch_stats(S,feeds,k,mu)
    stats={'protocol':PROTOCOL,'subset':'d5s1','mean_weight':mu,'feeds':len(feeds),
           'candidate_rows':int(S.M[feeds].astype(np.int64).sum()),'max_candidates':int(S.M[feeds].max()),
           'zero_click_feeds':int((k==0).sum()),'K_quantiles':np.quantile(k,[0,.5,.9,.99,1]).tolist(),
           'raw_weight_quantiles':np.quantile(weights[k],[0,.5,.9,.99,1]).tolist(),
           'normalized_feed_mean':float((weights[k]/mu).mean()),'epoch0':bs,'scheduled_steps':TOTAL,
           'feed_file_sha256':sha(out/'train_feeds.npy'),'K_file_sha256':sha(out/'train_K.npy'),
           'raw_feed_sha256':hashlib.sha256(feeds.tobytes()).hexdigest(),
           'raw_K_int64_sha256':hashlib.sha256(k.astype(np.int64).tobytes()).hexdigest(),
           'compact_row_sha256':rows_hash,'compact_label_sha256':labels_hash,
           'controls':controls,'environment':ENV,'sources_sha256':sources(),'script_sha256':sha(__file__),
           'normalizer_policy':'fixed uniform-feed d5s1 train mean; step mean is about1.05983 and is intentionally NOT renormalized',
           'seconds':time.perf_counter()-started}
    assert stats['raw_feed_sha256']=='a26b31c0575407d9649821cf95ced3bc4e21d3dd0b847182dbf27a957ab50dc5'
    write_json(out/'stats.json',stats)
    print('PREPARED',json.dumps({k:stats[k] for k in ('mean_weight','feeds','candidate_rows','epoch0','seconds')}),flush=True)


def load_stats(path):
    require_env(); p=Path(path); stats=json.loads((p/'stats.json').read_text())
    assert stats['protocol']==PROTOCOL and stats['subset']=='d5s1' and stats['mean_weight']==MU
    assert stats['script_sha256']==sha(__file__) and stats['sources_sha256']==sources()
    assert stats['feed_file_sha256']==sha(p/'train_feeds.npy') and stats['K_file_sha256']==sha(p/'train_K.npy')
    assert stats['environment']==ENV and stats['scheduled_steps']==TOTAL
    return stats


def state_hash(module):
    hh=hashlib.sha256()
    for name,value in module.state_dict().items():
        hh.update(name.encode()); hh.update(str(value.dtype).encode()); hh.update(np.asarray(value.shape,np.int64).tobytes())
        hh.update(value.detach().cpu().contiguous().numpy().tobytes())
    return hh.hexdigest()


def construct_exact_cpu(args):
    # Execute the exact constructor expressions from the SHA-bound shared
    # trainer, replacing only its destination device. No hand-copied defaults.
    import nn3_train
    from nn3_arch import RankerV3
    from nn3_model import PosBias
    from nn3_data import caus_dim
    tree=ast.parse(Path(nn3_train.__file__).read_text())
    expressions={}
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign):
            for name in ('RankerV3','PosBias'):
                if any(isinstance(child,ast.Call) and isinstance(child.func,ast.Name) and child.func.id==name for child in ast.walk(node.value)):
                    expressions[name]=ast.Expression(node.value)
    assert set(expressions)=={'RankerV3','PosBias'}
    namespace={'a':SimpleNamespace(**args),'RankerV3':RankerV3,'PosBias':PosBias,'caus_dim':caus_dim,'dev':'cpu'}
    model=eval(compile(ast.fix_missing_locations(expressions['RankerV3']),'<shared-constructor>','eval'),namespace)
    bias=eval(compile(ast.fix_missing_locations(expressions['PosBias']),'<shared-constructor>','eval'),namespace)
    return model,bias


def make_stamp(config):
    return {'protocol':PROTOCOL,'tag':config['tag'],'mean_weight':config['mean_weight'],
            'stats_sha256':config['stats_sha256'],'script_sha256':config['script_sha256'],
            'config_sha256':canonical_sha(config)}


def save_hook(tag,stamp,work=W):
    original=torch.save
    targets={(work/f'nn_{tag}_resume.pt.tmp').resolve(),(work/f'nn_{tag}_last.pt').resolve()}
    def wrapped(obj,f,*args,**kwargs):
        if isinstance(f,(str,os.PathLike)) and Path(f).resolve() in targets:
            assert isinstance(obj,dict)
            obj=dict(obj); obj[STAMP]=copy.deepcopy(stamp)
        return original(obj,f,*args,**kwargs)
    return original,wrapped


def validate_resume(ck,stamp):
    assert ck.get(STAMP)==stamp,'Resume objective/config stamp mismatch (ordinary CE checkpoints are forbidden)'
    assert {'raw','bias','ema','opt','step','best','log','ep','bi'}<=ck.keys()
    assert isinstance(ck['raw'],dict) and isinstance(ck['bias'],dict) and isinstance(ck['opt'],dict)
    assert ck['ema'] is not None and 0<=int(ck['step'])<=TOTAL
    assert int(ck['ep'])>=0 and int(ck['bi'])>=0
    return int(ck['step'])


def check_sidecar(saved,current):
    assert saved==current,'Sidecar config/protocol/mean/source change is forbidden on restart'


def resume_fixture(path):
    torch.manual_seed(123)
    def create():
        m=nn.Linear(3,4); b=nn.Parameter(torch.zeros(4)); e=copy.deepcopy(m)
        o=torch.optim.AdamW(list(m.parameters())+[b],lr=.001,betas=(.9,.98))
        return m,b,e,o
    m,b,e,o=create(); x=torch.randn(5,3); y=torch.tensor([[1,0,0,0],[0,1,1,0],[0,0,1,0],[1,0,0,1],[0,1,0,0.]],dtype=torch.float32)
    cm=torch.ones_like(y,dtype=torch.bool); loss=short.loss_factory(MU,4)
    def step(m,b,e,o):
        s=m(x); z=s+b; ll=loss(s,z,y,cm,1-y)[0].mean()
        o.zero_grad(); ll.backward(); o.step()
        with torch.no_grad():
            for pe,pm in zip(e.parameters(),m.parameters()): pe.lerp_(pm,.1)
    step(m,b,e,o)
    config={'tag':'fixture_ndcgw_full','mean_weight':MU,'stats_sha256':'fixture','script_sha256':sha(__file__)}
    stamp=make_stamp(config); tag=config['tag']; target=path/f'nn_{tag}_resume.pt.tmp'
    assert not target.exists()
    old,wrapped=save_hook(tag,stamp,path)
    torch.save=wrapped
    try:
        torch.save({'raw':m.state_dict(),'bias':{'value':b.detach()},'ema':e.state_dict(),'opt':o.state_dict(),
                    'step':1000,'best':.1,'log':[],'ep':0,'bi':1000},target)
    finally: torch.save=old
    ck=torch.load(target,map_location='cpu',weights_only=False)
    assert validate_resume(ck,stamp)==1000 and ck['ep']==0 and ck['bi']==1000
    m2,b2,e2,o2=create(); m2.load_state_dict(ck['raw']); e2.load_state_dict(ck['ema'])
    with torch.no_grad(): b2.copy_(ck['bias']['value'])
    o2.load_state_dict(ck['opt'])
    step(m,b,e,o); step(m2,b2,e2,o2)
    assert state_hash(m)==state_hash(m2) and state_hash(e)==state_hash(e2) and torch.equal(b,b2)
    for field,value in (('protocol','ordinary_ce'),('mean_weight',MU+1),('config_sha256','changed')):
        bad=copy.deepcopy(ck); bad[STAMP][field]=value
        try: validate_resume(bad,stamp)
        except AssertionError: pass
        else: raise AssertionError('Changed checkpoint objective accepted')
    try: check_sidecar(config,dict(config,mean_weight=MU+1))
    except AssertionError: pass
    else: raise AssertionError('Changed sidecar accepted')
    target.unlink()
    return {'stamped_checkpoint':True,'optimizer_EMA_model_bias_continuation_exact':True,
            'step_ep_bi_restored':True,'changed_objective_mu_config_rejected':True,
            'RNG_limitation':'shared resume lacks dropout/loader RNG; real restarts lose exact trajectory pairing'}


def fixture(a):
    torch.set_num_threads(4); short.self_test()
    path=Path(a.pack); stats=load_stats(path)
    S,feeds,k,rh,yh=collect_train()
    assert np.array_equal(feeds,np.load(path/'train_feeds.npy')) and np.array_equal(k,np.load(path/'train_K.npy'))
    assert rh==stats['compact_row_sha256'] and yh==stats['compact_label_sha256']
    assert batch_stats(S,feeds,k,MU)==stats['epoch0']
    import nn3_model
    original_loss=nn3_model.rank_loss; init={}
    for seed in (21,22):
        args=stats['controls'][str(seed)]['args']
        assert control_snapshot(seed)['args']==args
        collected=[]
        for weighted in (False,True):
            torch.manual_seed(seed); np.random.seed(seed)
            nn3_model.rank_loss=short.loss_factory(MU,stats['max_candidates']) if weighted else original_loss
            model,bias=construct_exact_cpu(args)
            collected.append({'model_sha256':state_hash(model),'bias_sha256':state_hash(bias),
                              'torch_rng_sha256':hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                              'numpy_rng_sha256':hashlib.sha256(np.random.get_state()[1].tobytes()).hexdigest(),
                              'trainable_names':[n for n,p in model.named_parameters() if p.requires_grad],
                              'frozen_names':[n for n,p in model.named_parameters() if not p.requires_grad]})
            del model,bias
        assert collected[0]==collected[1]
        init[str(seed)]=collected[0]
    nn3_model.rank_loss=original_loss
    from nn3_data import Feeds
    selected=np.unique(np.r_[np.linspace(0,len(feeds)-1,12).astype(int),np.argmax(k),7999,8000])
    original=Feeds('train',256,caus=0).cpu_batch(feeds[selected]); mask=original['cm']
    assert np.array_equal((original['y']*mask).sum(1).numpy(),k[selected])
    resume=resume_fixture(path)
    proof={'passed':True,'protocol':PROTOCOL,'script_sha256':sha(__file__),'stats_sha256':sha(path/'stats.json'),
           'sources_sha256':sources(),'init_parity':init,'resume':resume,'actual_batch_feeds':feeds[selected].tolist(),
           'actual_batch_K':k[selected].tolist(),'all_train_counts_and_batches_exact':True,'scheduled_steps':TOTAL,
           'step_mean_weight_note':stats['normalizer_policy']}
    write_json(path/'fixtures.json',proof)
    print('PASS full stats/init RNG/model+bias/source/batches/resume checks',json.dumps({k:proof[k] for k in ('protocol','script_sha256','stats_sha256','resume')}),flush=True)


def run_config(a,rest):
    path=Path(a.pack); stats=load_stats(path); proof=json.loads((path/'fixtures.json').read_text())
    assert proof['passed'] and proof['protocol']==PROTOCOL and proof['script_sha256']==sha(__file__)
    assert proof['stats_sha256']==sha(path/'stats.json') and proof['sources_sha256']==sources()
    args=short.capture_args(rest); seed=args['seed']; tag=args['tag']
    assert seed in (21,22) and tag==f'cx_j2nd{seed}'
    control=stats['controls'][str(seed)]
    assert args==dict(control['args'],tag=tag)
    # The control is mutable while running: compare args, not its old file SHA.
    assert control_snapshot(seed)['args']==control['args']
    config={'protocol':PROTOCOL,'tag':tag,'trainer_args':args,'mean_weight':MU,'pack_path':str(path),
            'stats_sha256':sha(path/'stats.json'),'fixtures_sha256':sha(path/'fixtures.json'),
            'script_sha256':sha(__file__),'sources_sha256':sources(),'environment':ENV,
            'control_tag':control['tag'],'control_args':control['args'],'scheduled_steps':TOTAL,
            'control_initial_run_history':control['run_history'],
            'aux_coefficient':2.,'epoch0_step_mean_normalized_weight':stats['epoch0'][str(seed)]['step_average_normalized_weight'],
            'step_mean_confound':'about+6% mean click weight across length-bucketed steps; not exactly gradient norm scaling; no renormalization',
            'RNG_resume_policy':'original trainer RNG restore unchanged; any restart loses exact RNG trajectory pairing'}
    side=W/f'nn_{tag}_ndcgw_full.json'; resume=W/f'nn_{tag}_resume.pt'; stamp=make_stamp(config)
    if side.exists(): check_sidecar(json.loads(side.read_text()),config)
    else:
        assert not any((W/f'nn_{tag}{s}').exists() for s in ('_last.pt','_resume.pt','_log.json')),'Existing run without objective sidecar'
    ck=None
    if resume.exists():
        ck,_=stable_checkpoint(resume); validate_resume(ck,stamp)
    elif (W/f'nn_{tag}_last.pt').exists():
        raise AssertionError('Existing model without resumable checkpoint')
    return stats,config,stamp,side,ck


def complete(config,stamp):
    tag=config['tag']; last=W/f'nn_{tag}_last.pt'; log=W/f'nn_{tag}_log.json'
    if not last.exists() or not log.exists(): return False
    ck,_=stable_checkpoint(last); report=json.loads(log.read_text())
    assert ck.get(STAMP)==stamp and ck['args']==config['trainer_args']
    if ck['step']!=TOTAL or report['final']['step']!=TOTAL: return False
    assert report['args']==config['trainer_args']
    for split in ('val','test'):
        p=W/f'nn_{tag}_{split}_last.npy'
        if not p.exists(): return False
        pred=np.load(p,mmap_mode='r')
        assert pred.shape==(int(Split(split).c_off[-1]),3) and np.isfinite(pred).all()
    return True


def write_completion(config,stamp):
    tag=config['tag']; destination=W/f'nn_{tag}_ndcgw_full_complete.json'
    starts=W/f'nn_{tag}_ndcgw_full_starts.jsonl'
    events=[json.loads(line) for line in starts.read_text().splitlines()]
    control=control_snapshot(config['trainer_args']['seed'])
    assert control['args']==config['control_args']
    record={'protocol':PROTOCOL,'tag':tag,'step':TOTAL,'config_sha256':stamp['config_sha256'],
            'starts':len(events),'any_weighted_restart':any(e['exact_RNG_pairing_lost'] for e in events),
            'control_step_at_completion':control['snapshot_step'],'control_args_match':True,
            'control_run_history':control['run_history'],'any_control_restart':control['run_history']['pairing_lost'],
            'combined_pairing_lost':any(e['exact_RNG_pairing_lost'] for e in events) or control['run_history']['pairing_lost'],
            'final_pair_audit_required':'recheck live control history again when BOTH arms are final',
            'outputs_sha256':{s:sha(W/f'nn_{tag}_{s}_last.npy') for s in ('val','test')}}
    if destination.exists():
        old=json.loads(destination.read_text())
        for key in ('protocol','tag','step','config_sha256','outputs_sha256'): assert old[key]==record[key]
    else: write_json(destination,record)
    return record


def train(a,rest):
    # Config failures must stop the retry launcher, rather than silently train CE.
    try:
        stats,config,stamp,side,resume=run_config(a,rest)
        if complete(config,stamp):
            write_completion(config,stamp)
            print('already complete weighted run',config['tag'],TOTAL,flush=True); return
    except Exception as exc:
        print('NDCGW FULL PREFLIGHT REJECTED',repr(exc),flush=True)
        raise SystemExit(78) from exc
    tag=config['tag']
    if not side.exists(): write_json(side,config)
    starts=W/f'nn_{tag}_ndcgw_full_starts.jsonl'
    previous=starts.read_text().splitlines() if starts.exists() else []
    event={'start':len(previous)+1,'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
           'resume_step':int(resume['step']) if resume is not None else 0,'config_sha256':stamp['config_sha256'],
           'exact_RNG_pairing_lost':bool(previous or resume is not None)}
    event['control_run_history']=control_run_history(config['trainer_args']['seed'])
    event['combined_pairing_lost']=event['exact_RNG_pairing_lost'] or event['control_run_history']['pairing_lost']
    with starts.open('a',encoding='utf-8') as f: f.write(json.dumps(event)+'\n')
    import nn3_model,nn3_train
    old_loss=nn3_model.rank_loss
    nn3_model.rank_loss=short.loss_factory(MU,stats['max_candidates'])
    old_save,wrapped=save_hook(tag,stamp)
    torch.save=wrapped
    print('NDCGW FULL CONFIG',json.dumps(config),'START',json.dumps(event),flush=True)
    sys.argv=[sys.argv[0],*rest]
    try: nn3_train.main()
    finally:
        torch.save=old_save; nn3_model.rank_loss=old_loss
    assert complete(config,stamp),'Shared trainer returned without complete final outputs'
    completion=write_completion(config,stamp)
    print('WEIGHTED COMPLETE',json.dumps(completion),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['prepare','check','train'])
    p.add_argument('--pack',default=str(PACK)); a,rest=p.parse_known_args()
    if a.mode!='train' and rest:p.error('unexpected arguments')
    {'prepare':lambda:prepare(a),'check':lambda:fixture(a),'train':lambda:train(a,rest)}[a.mode]()
