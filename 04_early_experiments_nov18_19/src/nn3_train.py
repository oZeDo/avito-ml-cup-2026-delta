"""v3 trainer: multi-process loading, bf16 autocast, configurable debiasing / losses / sub-pool sampling.
python nn3_train.py --tag d_ctrl --feeds dev --epochs 1 --bias 1 --aux 0.5        (old v2 recipe on the dev stand)
"""
import sys, os, time, json, argparse, math, copy, numpy as np, torch

sys.path.insert(0, "E:/avito/src")
W = "C:/Users/xkito/avito_work"
dev = "cuda"


def val_metrics(nd, M, leak):
    r = {"all": float(nd.mean()), "clean": float(nd[~leak].mean())}
    for name, lo, hi in (("M<10", 0, 10), ("M10-49", 10, 50), ("M50-149", 50, 150), ("M150+", 150, 10 ** 6)):
        m = (M >= lo) & (M < hi); r[name] = float(nd[m].mean())
    return r


@torch.no_grad()
def hist_task(g, M=32, kmax=4, caus=0):
    """Self-supervised pretext batch built on the GPU from the histories of a normal batch (no feed labels are used):
    for every user the event at a random recent position k is the positive, the older events (k+1 ...) are the history, and the
    negatives are events of OTHER users of the batch - half of them from the same category as the positive (hard), half random.
    The user embedding is zeroed (it was computed after the positive event), f1..f5 are a constant."""
    H, hc, et, es, hm, h_ok = g["H"], g["hc"], g["et"], g["es"], g["hm"], g["h_ok"]; B, L, _ = H.shape; dv = H.device
    n = hm.sum(1); k = (torch.rand(B, device=dv) * torch.minimum(n - 8, torch.full_like(n, kmax)).clamp(min=1)).long()
    ok_u = (n >= 9) & h_ok[torch.arange(B, device=dv), k]                                   # users with enough history and a positive that has an embedding
    idx = (k[:, None] + 1 + torch.arange(L, device=dv)[None, :]).clamp(max=L - 1); val = (k[:, None] + 1 + torch.arange(L, device=dv)[None, :]) < L
    sh = lambda x: torch.gather(x, 1, idx if x.dim() == 2 else idx[..., None].expand(-1, -1, x.shape[-1]))
    P = H[torch.arange(B, device=dv), k]; pc = hc[torch.arange(B, device=dv), k]
    flat = h_ok.flatten().nonzero().squeeze(1); own = flat // L; pe = H.flatten(0, 1)[flat]; pcat = hc.flatten()[flat]; N = len(flat)
    o = torch.argsort(pcat, stable=True); cs = pcat[o]; start = torch.searchsorted(cs, pc); cnt = torch.searchsorted(cs, pc, right=True) - start
    nh = (M - 1) // 2; r1 = start[:, None] + (torch.rand(B, nh, device=dv) * cnt[:, None].clamp(min=1)).long().clamp(max=cnt[:, None].clamp(min=1) - 1)
    hard = o[r1.clamp(max=N - 1)]; rnd = torch.randint(0, N, (B, M - 1 - nh), device=dv); neg = torch.cat([hard, rnd], 1)
    nok = (own[neg] != torch.arange(B, device=dv)[:, None]); nok[:, :nh] &= (cnt > 0)[:, None]
    C = torch.cat([P[:, None], pe[neg]], 1); cc = torch.cat([pc[:, None], pcat[neg]], 1); cm = torch.cat([ok_u[:, None], nok & ok_u[:, None]], 1)
    cm[~ok_u, 0] = True                                                                     # keep one dummy candidate so that no row is empty
    y = torch.zeros(B, M, device=dv); y[:, 0] = ok_u.float()
    out = dict(C=C * cm[..., None], cc=cc * cm, cm=cm, c_ok=cm.clone(), H=sh(H) * (sh(h_ok) & val)[..., None], hc=sh(hc) * (sh(hm) & val), et=sh(et) * (sh(hm) & val),
               es=sh(es) * (sh(hm) & val), hm=sh(hm) & val, h_ok=sh(h_ok) & val, U=torch.zeros_like(g["U"]), hour=g["hour"], rf=torch.ones_like(g["rf"]),
               f=torch.full((B, M, 5), 0.5, device=dv), y=y)
    if caus: out["ca"] = torch.full((B, M, caus), float("nan"), device=dv)
    return out


@torch.no_grad()
def predict(model, F, T, feed_ids=None, cells=30000, aux=False, workers=0):
    from nn3_data import make_batches, loader
    model.eval(); S = F.open().S
    feed_ids = np.arange(S.n) if feed_ids is None else np.sort(np.asarray(feed_ids))
    loff = np.zeros(len(feed_ids) + 1, np.int64); np.cumsum(S.M[feed_ids].astype(np.int64), out=loff[1:])
    out = None
    for b in loader(F, make_batches(S.M, feed_ids, cells, False, 0, 384), 0, workers):
        fid = b["fid"].numpy(); cm = b["cm"].numpy(); g = T.to_gpu(b)
        rows = (loff[np.searchsorted(feed_ids, fid)][:, None] + np.arange(cm.shape[1])[None, :])[cm]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, r = model(g)
        if out is None: out = np.zeros((int(loff[-1]), 1 + (r.shape[-1] if aux else 0)), np.float32)
        out[rows, 0] = s.float()[g["cm"]].cpu().numpy()
        if aux: out[rows, 1:] = r.float()[g["cm"]].cpu().numpy()
    return out if aux else out[:, 0]


def main():
    from common import Split, ndcg_groups
    from nn3_data import Feeds, Table, select_feeds, make_batches, loader, used_emb, ensure_maxpos, caus_dim
    from nn3_model import Ranker3, PosBias, neg_weights, rank_loss, aux_pos_loss_x, aux_pos_loss_m
    from nn_model import aux_pos_loss
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--feeds", default="dev"); ap.add_argument("--max_feeds", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--stop_step", type=int, default=0)
    ap.add_argument("--d", type=int, default=160); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--hist_layers", type=int, default=1); ap.add_argument("--cand_layers", type=int, default=3)
    ap.add_argument("--drop", type=float, default=0.1); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.02); ap.add_argument("--warm", type=int, default=1000)
    ap.add_argument("--cells", type=int, default=10000); ap.add_argument("--max_b", type=int, default=1024)
    ap.add_argument("--hist_max", type=int, default=256); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bias", type=int, default=1, help="0 none, 1 emb(pos)+emb(last), 2 emb(pos), 3 smooth mlp(log pos)")
    ap.add_argument("--aux", type=float, default=0.0); ap.add_argument("--loss", default="ce"); ap.add_argument("--wl", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.0); ap.add_argument("--w_below", type=float, default=1.0)
    ap.add_argument("--feedw", type=int, default=0, help="1: weight each batch by its number of feeds (equal weight per feed)")
    ap.add_argument("--sub_p", type=float, default=0.0); ap.add_argument("--sub_mode", type=int, default=2); ap.add_argument("--sub_exp", type=float, default=0.7)
    ap.add_argument("--ema", type=float, default=0.0); ap.add_argument("--eval_every", type=int, default=2500)
    ap.add_argument("--ckpt_every", type=int, default=1000); ap.add_argument("--resume_auto", type=int, default=0)
    ap.add_argument("--pred_test", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", default="v2"); ap.add_argument("--simx", type=int, default=0); ap.add_argument("--feat2", type=int, default=0)
    ap.add_argument("--ta", type=int, default=0); ap.add_argument("--dcn", type=int, default=0); ap.add_argument("--norm", type=int, default=0)
    ap.add_argument("--pred_s1", type=int, default=0)
    ap.add_argument("--aux_layer", type=int, default=0, help="0: aux head on the last candidate layer; k: on layer k")
    ap.add_argument("--aux_x", type=int, default=0, help="1: far-range aux targets (tau 100, reversed, Huber log pos)")
    ap.add_argument("--freeze_steps", type=int, default=0, help="fine-tuning phase A: only the new blocks (--new_blocks) are trained")
    ap.add_argument("--new_blocks", default="cnum,chw,out,aux,auxp_in,auxp_out,r_u,r_c,mA,mB,tattn2,mAx,mBx,tattn2x,num2,h_u,h_c,c_rbf,c_hw"); ap.add_argument("--lr_trunk", type=float, default=0.0, help="lr of everything except --new_blocks")
    ap.add_argument("--caus", type=int, default=0, help="1: feed strictly causal tabular blocks (train lag-5: dev + s1 feeds only)")
    ap.add_argument("--init", default="", help="tag of a finished run to start from (its eval weights)")
    ap.add_argument("--val_mix", type=float, default=0.0, help="share of steps taken from val feeds (co-training)")
    ap.add_argument("--aux_mask", type=int, default=0, help="1: no aux (production-position) loss on randomized train feeds")
    ap.add_argument("--auxp", type=int, default=0, help="1: pointwise production-rank head before candidate self-attention (ordered feeds only)")
    ap.add_argument("--rtok", type=int, default=0, help="1: feed-type token (randomized / ordered) in the feed context")
    ap.add_argument("--rand_mix", type=float, default=0.0, help="share of steps taken from RANDOMIZED train feeds (same exposure as val/test; no aux loss on them)")
    ap.add_argument("--val_fold", type=int, default=-1, help="held-out val fold (0..4) for co-training; -1 = train on all val")
    ap.add_argument("--hist_mix", type=float, default=0.0, help="share of steps that are self-supervised next-event steps built from the batch histories (hist_task)")
    ap.add_argument("--hist_w", type=float, default=1.0, help="loss weight of those steps")
    ap.add_argument("--htask", type=float, default=0.0, help="share of steps taken from the history task: pseudo-feeds 'next history event vs shown-and-not-clicked items + other users' positives' (nn3_data.Feeds.pre_batch)")
    ap.add_argument("--htok", type=int, default=0, help="1: build the pseudo-feed flag input without running the task (fine-tuning a net pre-trained with --htask)")
    ap.add_argument("--h_own", type=int, default=24); ap.add_argument("--h_ib", type=int, default=24)
    ap.add_argument("--ta2", type=int, default=0, help="N > 0: second target attention on a learned similarity (cosine of v + 0.1 * B(A v), A: 128 -> N)")
    ap.add_argument("--ta2k", type=int, default=1, help="number of independent learned metrics for --ta2 (each with its own target attention)")
    ap.add_argument("--ta2nl", type=int, default=0, help="1: GELU between the two maps of the learned metric (non-linear metric)")
    ap.add_argument("--ta2f", type=int, default=0, help="1: the similarity features recomputed in the learned metric, through their own MLP")
    ap.add_argument("--ta2_freeze", type=int, default=0, help="1: control for --ta2 - the same second attention on the plain cosine (the map is not applied)")
    ap.add_argument("--crank", type=int, default=0, help="1: add the in-feed percentile rank of every causal feature")
    ap.add_argument("--cbins", type=int, default=0, help="N > 0: radial-basis expansion (N centres) of every causal feature and of its in-feed z-score")
    ap.add_argument("--cdeep", type=int, default=0, help="1: deeper MLP for the causal block (512-512)")
    ap.add_argument("--chead", type=int, default=0, help="1: direct path from the causal block to the click logit")
    ap.add_argument("--distill", type=float, default=0.0, help="W in (0, 1]: share of the list loss taken from the ensemble teacher (env AVITO_TEACHER=<name>, file teacher_<name>.npy from mk_teacher.py); feeds without a teacher keep the plain label loss")
    ap.add_argument("--dtemp", type=float, default=1.0, help="temperature of the distillation softmax")
    ap.add_argument("--rf_w", type=float, default=1.0, help="loss weight of RANDOMIZED train feeds (the exposure of val / test) relative to ordered ones; emphasis without repeating feeds")
    ap.add_argument("--vram_frac", type=float, default=0.92, help="hard cap of this process' VRAM share: OOM error instead of silent spill to shared memory")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.vram_frac)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    t0 = time.time(); ensure_maxpos()
    Sv = Split("val"); yv = np.asarray(Sv.col("c_target")).astype(np.float32); Mv = np.asarray(Sv.M)
    leak = np.load(f"{W}/x_fut_val.npy", mmap_mode="r")[Sv.c_off[:-1], 0] > 0
    Fv = Feeds("val", a.hist_max, caus=a.caus); Tv = Table("val")
    Mtr = np.asarray(Split("train").M)
    feeds = select_feeds(a.feeds)
    if a.max_feeds: feeds = np.sort(np.random.default_rng(1).choice(feeds, a.max_feeds, replace=False))
    Ftr = Feeds("train", a.hist_max, a.sub_p, a.sub_mode, a.sub_exp, caus=a.caus)
    Ttr = Table("train", used=None if (a.feeds == "full" and not a.max_feeds) else used_emb(feeds, f"{a.feeds}{a.max_feeds or ''}"))
    print(f"data ready {time.time() - t0:.0f}s feeds {len(feeds)} emb rows {Ttr.E.shape[0]} vram {torch.cuda.memory_allocated() / 2 ** 30:.1f}GB", flush=True)

    if a.arch == "v3":
        from nn3_arch import RankerV3
        model = RankerV3(a.d, a.heads, a.hist_layers, a.cand_layers, a.drop, simx=a.simx, feat2=a.feat2, ta=a.ta, dcn=a.dcn, norm=a.norm, caus=caus_dim() if a.caus else 0, aux_layer=a.aux_layer, aux_n=5 if a.aux_x else 2, rtok=a.rtok, auxp=a.auxp,
                         htok=int(a.htok or a.htask > 0), ta2=a.ta2, ta2_freeze=a.ta2_freeze, ta2k=a.ta2k, ta2nl=a.ta2nl, ta2f=a.ta2f,
                         crank=a.crank, cbins=a.cbins, cdeep=a.cdeep, chead=a.chead).to(dev)
    elif a.arch == "alt":                                     # second topology: conv history + set-competition candidates + tabular highway
        from nn_alt import AltRanker
        model = AltRanker(a.d, a.heads, a.cand_layers, a.drop, caus=caus_dim() if a.caus else 0).to(dev)
    else:
        model = Ranker3(a.d, a.heads, a.hist_layers, a.cand_layers, a.drop).to(dev)
    bias = PosBias(a.bias).to(dev)
    ema = copy.deepcopy(model).eval() if a.ema > 0 else None
    if ema is not None:
        for p_ in ema.parameters(): p_.requires_grad_(False)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    named = list(model.named_parameters()) + list(bias.named_parameters())
    isdec = lambda n, p: p.dim() >= 2 and "emb" not in n and "bias" not in n
    nb = tuple(a.new_blocks.split(",")); isnew = lambda n: n.split(".")[0] in nb
    tsc = a.lr_trunk / a.lr if a.lr_trunk > 0 else 1.0        # lr scale of the pre-trained trunk
    if a.lr_trunk > 0 or a.freeze_steps > 0:                  # fine-tuning: separate groups for the new blocks and the pre-trained trunk
        groups = [{"params": [p for n, p in named if isdec(n, p) == dec and isnew(n) == new], "weight_decay": a.wd if dec else 0.0, "scale": 1.0 if new else tsc}
                  for dec in (True, False) for new in (True, False)]
    else:                                                     # plain training: the original two groups (keeps old resume checkpoints loadable)
        groups = [{"params": [p for n, p in named if isdec(n, p) == dec], "weight_decay": a.wd if dec else 0.0, "scale": 1.0} for dec in (True, False)]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=a.lr, betas=(0.9, 0.98), fused=True)
    trunk = [p for n, p in named if not isnew(n)]

    def set_trunk(on):
        for p_ in trunk: p_.requires_grad_(on)
    spe = len(make_batches(Mtr, feeds, a.cells, True, 0, a.max_b)); total = int(spe * a.epochs); b_ref = len(feeds) / spe
    if 0 < a.htask < 1: total = int(total / (1 - a.htask))    # --epochs counts real-feed epochs; history-task steps come on top
    stop = a.stop_step if a.stop_step else total
    sched = lambda s: min(1.0, (s + 1) / a.warm) * (0.5 * (1 + math.cos(math.pi * min(s, total) / total)) * 0.98 + 0.02)
    step = 0; best = 0.0; log = []; ep0 = 0; bi0 = 0
    if a.init:
        ck0 = torch.load(f"{W}/nn_{a.init}_last.pt", map_location="cpu")
        miss = model.load_state_dict(ck0["model"], strict=False); bias.load_state_dict(ck0["bias"])   # new blocks (e.g. causal branch) keep their init
        assert not miss.unexpected_keys, miss.unexpected_keys
        if miss.missing_keys: print("init: fresh params", sorted({k.split(".")[0] for k in miss.missing_keys}), flush=True)
        if ema is not None: ema.load_state_dict(model.state_dict())
        print(f"init from {a.init} (step {ck0['step']}, val {ck0['ndcg']:.5f})", flush=True)
    ev_mask = np.ones(Sv.n, bool); val_iter = None
    if a.val_mix > 0:
        from nn3_data import val_folds
        vf = val_folds(); tr_v = np.flatnonzero(vf != a.val_fold); ev_mask = vf == a.val_fold if a.val_fold >= 0 else ev_mask
        print(f"co-training: val feeds for training {len(tr_v)}, held-out for eval {int(ev_mask.sum()) if a.val_fold >= 0 else 0}", flush=True)

        def _val_gen():
            k = 0
            while True:
                for fb in make_batches(Mv, tr_v, a.cells, True, a.seed * 31 + k, a.max_b, chunk=4000):
                    yield Fv.cpu_batch(fb)
                k += 1
        val_iter = _val_gen(); mix_rng = np.random.default_rng(a.seed + 77)
    hmix_rng = np.random.default_rng(a.seed + 55)
    rand_iter = None
    if a.rand_mix > 0:
        rfeeds = select_feeds({"dev": "rdev", "devs1": "rdevs1"}.get(a.feeds, "rfull"))
        print(f"randomized train feeds mixed in: {len(rfeeds)} (share of steps {a.rand_mix})", flush=True)

        def _rand_gen():
            k = 0
            while True:
                for fb in make_batches(Mtr, rfeeds, a.cells, True, a.seed * 53 + k, a.max_b, chunk=20000):
                    yield Ftr.cpu_batch(fb, a.seed * 977 + k)
                k += 1
        rand_iter = _rand_gen(); rmix_rng = np.random.default_rng(a.seed + 91)
    pre_iter = None
    if a.htask > 0:
        from nn3_data import pre_batches
        Fpre = Feeds("train", a.hist_max, pre=1, pre_own=a.h_own, pre_ib=a.h_ib); bp = max(8, a.cells // (1 + a.h_own + a.h_ib))
        print(f"history task: share of steps {a.htask}, {bp} pseudo-feeds per batch, negatives {a.h_own} own + {a.h_ib} in-batch", flush=True)

        def _pre_gen():
            k = 0
            while True:
                for pb in loader(Fpre, pre_batches(feeds, bp, a.seed * 131 + k), a.seed * 613 + k, max(1, a.workers // 2)):
                    if pb["cm"].shape[0] > 1: yield pb
                k += 1
        pre_iter = _pre_gen(); pmix_rng = np.random.default_rng(a.seed + 55)
    RES = f"{W}/nn_{a.tag}_resume.pt"
    if a.resume_auto and os.path.exists(RES):
        ck = torch.load(RES, map_location="cpu")
        model.load_state_dict(ck["raw"]); bias.load_state_dict(ck["bias"]); opt.load_state_dict(ck["opt"])
        if ema is not None: ema.load_state_dict(ck["ema"])
        step, best, log, ep0, bi0 = ck["step"], ck["best"], ck["log"], ck["ep"], ck["bi"]
        print(f"resumed at step {step} (ep {ep0}, batch {bi0})", flush=True)

    def evaluate(tag_step):
        nonlocal best
        m = ema if ema is not None else model
        if ema is not None:                                   # EMA tracks parameters only: sync running buffers (FeedStats.gvar etc.)
            with torch.no_grad():
                for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)
        pv = predict(m, Fv, Tv, aux=a.aux > 0); p0 = pv[:, 0] if a.aux > 0 else pv
        nd_all = ndcg_groups(yv, p0, Sv.c_off)
        r = val_metrics(nd_all[ev_mask], Mv[ev_mask], leak[ev_mask]); r["step"] = tag_step
        if ema is not None:
            r["raw_all"] = float(ndcg_groups(yv, predict(model, Fv, Tv), Sv.c_off).mean())
        if a.aux > 0:
            r["aux5"] = float(ndcg_groups(yv, pv[:, 1], Sv.c_off).mean())
        print("== val " + " ".join(f"{k} {v:.5f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
        log.append(r)
        torch.save({"model": m.state_dict(), "raw": model.state_dict(), "bias": bias.state_dict(), "args": vars(a), "step": tag_step, "ndcg": r["all"]},
                   f"{W}/nn_{a.tag}_last.pt")
        if a.val_mix > 0:                                     # only held-out rows are out-of-fold; the rest were trained on -> NaN
            pv = pv.copy(); pv[~np.repeat(ev_mask, Mv) if a.val_fold >= 0 else np.ones(len(pv), bool)] = np.nan
        np.save(f"{W}/nn_{a.tag}_val_last.npy", pv)
        if r["all"] > best:
            best = r["all"]; np.save(f"{W}/nn_{a.tag}_val.npy", pv)
        return r

    run_loss = run_ll = run_lam = 0.0; run_n = 0; t_data = 0.0; t_log = time.time(); torch.cuda.reset_peak_memory_stats(); run_h = 0.0; n_h = 0
    for ep in range(ep0, math.ceil(a.epochs) + 1):
        if step >= stop: break
        bl = make_batches(Mtr, feeds, a.cells, True, a.seed * 100 + ep, a.max_b)
        start = bi0 if ep == ep0 else 0
        ds_seed = a.seed * 7919 + ep * 104729 + start
        it = iter(loader(Ftr, bl[start:], ds_seed, a.workers)); bi = start
        while step < stop:
            td = time.time()
            is_rand = False; is_pre = False
            if pre_iter is not None and pmix_rng.random() < a.htask:
                g = Ttr.to_gpu(next(pre_iter)); is_pre = True
            elif val_iter is not None and mix_rng.random() < a.val_mix:
                g = Tv.to_gpu(next(val_iter))
            elif rand_iter is not None and rmix_rng.random() < a.rand_mix:
                g = Ttr.to_gpu(next(rand_iter)); is_rand = True
            else:
                try: b = next(it)
                except StopIteration: break
                bi += 1; g = Ttr.to_gpu(b)
            t_data += time.time() - td
            is_hist = a.hist_mix > 0 and hmix_rng.random() < a.hist_mix
            if is_hist: g = hist_task(g, caus=caus_dim() if a.caus else 0)
            for pg in opt.param_groups: pg["lr"] = a.lr * pg.get("scale", 1.0) * sched(step)
            if a.freeze_steps:
                if step == 0 or (step < a.freeze_steps and trunk[0].requires_grad): set_trunk(False)
                elif step == a.freeze_steps: set_trunk(True)
            model.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s, r = model(g)
            is_tr = "pos" in g
            s = s.float(); z = s + bias(g) if is_tr else s
            l_list, l_lam = rank_loss(s, z, g["y"], g["cm"], neg_weights(g, a.w_below), a.loss, a.lam)
            l_mix = l_list
            if a.distill > 0 and "tz" in g and is_tr and not is_hist:
                # soft targets = softmax(teacher logit + the student's own position bias): the teacher's click distribution under the same exposure
                cmg = g["cm"]; tz = g["tz"]; has = (torch.isfinite(tz) | ~cmg).all(1).float()
                tl = ((tz.nan_to_num(0.0) + (z - s).detach()) / a.dtemp).masked_fill(~cmg, -1e4)
                l_d = -(torch.softmax(tl, 1) * torch.log_softmax((z / a.dtemp).masked_fill(~cmg, -1e4), 1)).sum(1) * a.dtemp ** 2
                l_mix = (1 - a.distill * has) * l_list + a.distill * has * l_d
            lf = a.wl * l_mix + a.lam * l_lam
            if a.rf_w != 1.0 and is_tr and not is_hist:
                wf = 1.0 + (a.rf_w - 1.0) * g["rf"].float(); loss = (lf * wf).sum() / wf.sum()
            else: loss = lf.mean()
            loss = loss * (a.hist_w if is_hist else 1.0)
            if a.feedw: loss = loss * (l_list.shape[0] / b_ref)
            if a.aux > 0 and is_tr and not is_rand:
                if a.aux_mask:
                    loss = loss + a.aux * aux_pos_loss_m(r, g["pos"], g["cm"], ~g["rf"])
                    if a.auxp: loss = loss + a.aux * aux_pos_loss_m(r[..., 2:], g["pos"], g["cm"], ~g["rf"])
                else: loss = loss + a.aux * (aux_pos_loss_x if a.aux_x else aux_pos_loss)(r, g["pos"], g["cm"])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if ema is not None:
                dcy = min(a.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()): pe.lerp_(pm, 1 - dcy)
                    for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)   # running stats (FeedStats) follow the raw model
            run_loss += loss.item(); run_lam += l_lam.mean().item(); run_n += 1; step += 1
            if is_pre: run_h += l_list.mean().item(); n_h += 1
            else: run_ll += l_list.mean().item()
            if step % 250 == 0:
                dt = time.time() - t_log
                print(f"ep {ep} step {step}/{total} loss {run_loss / run_n:.4f} list {run_ll / max(run_n - n_h, 1):.4f}" + (f" hist {run_h / max(n_h, 1):.4f}" if a.htask > 0 else "") + f" lam {run_lam / run_n:.4f} lr {a.lr * sched(step):.2e} "
                      f"{1000 * dt / run_n:.0f}ms/step (data wait {100 * t_data / dt:.0f}%) vram {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB {time.time() - t0:.0f}s", flush=True)
                run_loss = run_ll = run_lam = 0.0; run_n = 0; t_data = 0.0; t_log = time.time(); run_h = 0.0; n_h = 0
            if step % a.ckpt_every == 0 and a.resume_auto:
                torch.save({"raw": model.state_dict(), "bias": bias.state_dict(), "ema": ema.state_dict() if ema is not None else None, "opt": opt.state_dict(),
                            "step": step, "best": best, "log": log, "ep": ep, "bi": bi}, RES + ".tmp")
                os.replace(RES + ".tmp", RES)
            if step % a.eval_every == 0 and step < stop:
                evaluate(step); t_log = time.time(); t_data = 0.0; run_n = 0; run_loss = run_ll = run_lam = 0.0; run_h = 0.0; n_h = 0
        del it
    r = evaluate(step)
    json.dump({"args": vars(a), "log": log, "final": r, "time": time.time() - t0}, open(f"{W}/nn_{a.tag}_log.json", "w"))
    if a.pred_s1 or a.pred_test:
        del Ttr; torch.cuda.empty_cache()
    m = ema if ema is not None else model
    if a.pred_s1:                                             # scores for the held-out train feeds (inputs of train-side stackers)
        held = np.load(f"{W}/train_s1_feeds.npy")
        np.save(f"{W}/nn_{a.tag}_trs1_last.npy", predict(m, Feeds("train", a.hist_max, caus=a.caus), Table("train", used=used_emb(held, "s1")), held, aux=a.aux > 0))
        torch.cuda.empty_cache()
    if a.pred_test:
        np.save(f"{W}/nn_{a.tag}_test_last.npy", predict(m, Feeds("test", a.hist_max, caus=a.caus), Table("test"), aux=a.aux > 0))
    print(f"done {r['all']:.5f} clean {r['clean']:.5f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
