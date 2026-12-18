"""Data pipeline for the v3 trainer: picklable feed reader (multi-process loading), length-bucketed batches,
compact embedding tables on GPU, train-time candidate sub-pool sampling."""
import os, sys, time, numpy as np, torch

sys.path.insert(0, "E:/avito/src")
from common import Split

W = "C:/Users/xkito/avito_work"


CAUS = os.environ.get("AVITO_CAUS", "E:/avito/cache_causal"); CAUS_EXTRA = [b for b in os.environ.get("CAUS_EXTRA", "").split(",") if b]      # e.g. CAUS_EXTRA=uc_c
CAUS_BLOCKS = ("uk_c", "oc_c", "fs_c", "tm_c") + tuple(CAUS_EXTRA)
CAUS_STATS = "C:/Users/xkito/avito_work/caus_stats" + ("_" + "_".join(CAUS_EXTRA) if CAUS_EXTRA else "") + ".npy"
TEACHER = os.environ.get("AVITO_TEACHER", "")                # distillation: WORK/teacher_<name>.npy (mk_teacher.py), one logit per train candidate row
CAUS_DROP = {"lab_stale_d", "tm_vt_n", "tm_vt_n1d", "tm_vt_n3d", "tm_hvt_n", "up_dt_any_h", "up_it_dt_h", "emb_missing", "u_norm", "fd_M", "u_H", "oc_hlen",
             "tm_c_last_h", "tm_h_last_h"}


def caus_keep():
    """Per causal block: column indices fed to the network (extrapolation-prone columns dropped, as in gb_causal)."""
    import json
    return {bl: np.array([i for i, n in enumerate(json.load(open(f"{CAUS}/val/{bl}_names.json"))) if n not in CAUS_DROP]) for bl in CAUS_BLOCKS}


def caus_dim():
    return int(sum(len(v) for v in caus_keep().values()))


def day_off(ts, t0=None):
    d = (np.asarray(ts).astype(np.int64) + 3 * 3600) // 86400
    return d - (d.min() if t0 is None else t0)


def select_feeds(name):
    """dev = train day offsets 11..13 (17-19.09), full = all; both without the held-out 's1' feeds."""
    S = Split("train"); held = np.load(f"{W}/train_s1_feeds.npy")
    if name == "dev":
        f = np.flatnonzero(day_off(S.col("ts")) >= 11)
    elif name in ("rfull", "rdev", "rdevs1"):                 # RANDOMIZED train feeds only (flags from nn3_flat.py): same exposure as val / test
        rnd = np.load(f"{W}/train_rand_feeds.npy"); late = day_off(S.col("ts")) >= 11; hm = np.zeros(S.n, bool); hm[held] = True
        m = rnd & ~hm if name == "rfull" else rnd & late & ~hm if name == "rdev" else rnd & (late | hm)
        return np.flatnonzero(m)
    elif name in ("d5", "d5s1"):                              # all feeds from day 5 on (lag-5 causal features have a past there); needs blocks for them
        f = np.flatnonzero(day_off(S.col("ts")) >= 5)
        return np.setdiff1d(f, held) if name == "d5" else np.union1d(f, held)
    elif name in ("rd5s1", "devs1r"):                         # RANDOMIZED feeds of all days with lag-5 features (AVITO_CAUS=.../all5): alone / added to devs1
        rnd = np.load(f"{W}/train_rand_feeds.npy"); d = day_off(S.col("ts")); hm = np.zeros(S.n, bool); hm[held] = True
        r5 = rnd & ((d >= 5) | hm)
        return np.flatnonzero(r5) if name == "rd5s1" else np.flatnonzero(r5 | (d >= 11) | hm)
    elif name == "devs1":                                     # dev stand + the held-out s1 feeds (all feeds with lag-5 causal features)
        return np.union1d(np.setdiff1d(np.flatnonzero(day_off(S.col("ts")) >= 11), held), held)
    elif name == "full":
        f = np.arange(S.n)
    else:
        raise ValueError(name)
    return np.setdiff1d(f, held)


def val_folds(n=5):
    """User-grouped folds of val feeds (anonymous feeds are split by feed id)."""
    S = Split("val"); u = np.asarray(S.col("user_id")).astype(np.int64); fid = np.asarray(S.col("feed_id")).astype(np.int64)
    key = np.where(u != 0, u, -fid - 1)
    return ((key * 2654435761 + 12345) % 1000003 % n).astype(np.int64)


def make_batches(M, feed_ids, cells, shuffle, seed=0, max_b=1024, chunk=60_000):
    """Length-bucketed batches: sort by M inside random mega-chunks, cut so that B * max(M) <= cells."""
    M = M[feed_ids]; rng = np.random.default_rng(seed)
    if shuffle:
        perm = rng.permutation(len(feed_ids))
        order = np.concatenate([perm[a:a + chunk][np.argsort(M[perm[a:a + chunk]], kind="stable")] for a in range(0, len(perm), chunk)])
    else:
        order = np.argsort(M, kind="stable")
    out = []; i = 0; n = len(order)
    while i < n:
        j = i; mx = 0
        while j < n and j - i < max_b:
            mx2 = max(mx, M[order[j]])
            if (j - i + 1) * mx2 > cells and j > i: break
            mx = mx2; j += 1
        out.append(feed_ids[order[i:j]]); i = j
    if shuffle:
        out = [out[k] for k in rng.permutation(len(out))]
    return out


def pre_batches(feed_ids, bsz, seed=0):
    """Random groups of bsz feeds for the history task (its pseudo-feeds all have the same number of candidates)."""
    p = np.random.default_rng(seed).permutation(np.asarray(feed_ids)); return [np.sort(p[a:a + bsz]) for a in range(0, len(p) - bsz + 1, bsz)]


def ensure_maxpos():
    p = f"{W}/train_maxpos.npy"
    if not os.path.exists(p):
        S = Split("train"); np.save(p, np.maximum.reduceat(np.asarray(S.col("c_pos")), S.c_off[:-1]).astype(np.int16))
    return p


class Feeds:
    """Reads feeds of one split into padded CPU batches. Picklable (memmaps are opened lazily in each worker)."""

    def __init__(self, split, hist_max=256, sub_p=0.0, sub_mode=2, sub_exp=0.7, sub_min=60, caus=0, pre=0, pre_own=24, pre_ib=24):
        self.split = split; self.hist_max = hist_max; self.caus = caus
        self.pre = pre; self.pre_own = pre_own; self.pre_ib = pre_ib          # pre=1: cpu_batch builds history-task pseudo-feeds (see pre_batch)
        self.sub_p = sub_p; self.sub_mode = sub_mode; self.sub_exp = sub_exp; self.sub_min = sub_min
        self.S = None

    def __getstate__(self):
        d = dict(self.__dict__); d["S"] = None; d.pop("c", None); d.pop("ca", None); d.pop("ca_sets", None); return d

    def open(self):
        if self.S is not None: return self
        S = Split(self.split); self.S = S; lean = self.split == "train"
        ld = (lambda k: S.col(k)) if lean else (lambda k: np.array(S.col(k)))
        c = {k: ld(k) for k in ("c_emb", "h_emb", "c_cat", "h_cat", "h_et", "h_es", "user_emb", "c_f")}
        c["tgt"] = ld("c_target") if self.split != "test" else None
        c["pos"] = ld("c_pos") if self.split == "train" else None
        c["hour"] = (((np.asarray(S.col("ts")).astype(np.int64) + 3 * 3600) // 3600) % 24).astype(np.float32)
        c["rf"] = np.load(f"{W}/train_rand_feeds.npy") if self.split == "train" else np.ones(S.n, bool)
        if self.pre: c["h_item"] = ld("h_item")
        if self.split == "train":
            c["maxpos"] = np.load(ensure_maxpos())
            if self.sub_mode == 1: c["val_M"] = np.asarray(Split("val").M)
            if TEACHER: c["tz"] = np.load(f"{W}/teacher_{TEACHER}.npy", mmap_mode="r")   # NaN = no teacher for the row
        if self.caus:                                          # strictly causal tabular blocks (train: lag-5 compact arrays)
            # AVITO_LAG may list several lags ("5,8"): every train feed then gets the blocks of one of them at random (robustness to the
            # staleness of the label archive: val sees it 2.5-5 days old, test 6.5-10). A block missing in a later directory (e.g. the
            # lag-independent sensor block) is taken from the first one.
            keep = caus_keep(); lags = os.environ.get("AVITO_LAG", "5").split(",") if self.split == "train" else [None]; self.ca_sets = []; mask = None; d0 = None
            for lg in lags:
                d = f"{CAUS}/{'train_lag' + lg if self.split == 'train' else self.split}"; d0 = d0 or d
                self.ca_sets.append([(np.load(f"{d}/{bl}.npy" if os.path.exists(f"{d}/{bl}.npy") else f"{d0}/{bl}.npy", mmap_mode="r"), keep[bl]) for bl in CAUS_BLOCKS])
                mk = np.load(f"{d}/{CAUS_BLOCKS[0]}_feeds.npy")
                assert mask is None or np.array_equal(mk, mask), "all lag directories must cover the same feeds"
                mask = mk
            self.ca = self.ca_sets[0]; Mm = np.where(mask, S.M, 0).astype(np.int64)
            self.ca_off = np.concatenate([[0], np.cumsum(Mm)[:-1]]); self.ca_ok = mask
            assert all(int(Mm.sum()) == cs[0][0].shape[0] for cs in self.ca_sets)
        self.c = c
        return self

    def pre_batch(self, fid, seed=0, jmax=32, min_mem=5, max_gap=10):
        """History task (self-supervised, no feed labels as targets): pseudo-feeds built from the histories of the given feeds.
        positive  = one history event of the user - a click from the recommendation feed when there is one (event type 1 /
                    source 1 is what the click target consists of), otherwise any type-1 event - among the jmax newest events;
        memory    = only events OLDER than the positive, after a random gap of 0..max_gap events (so that 'the item right after the
                    newest memory event' is not the answer), and without any other event on the same item;
        negatives = up to pre_own items of the same real feed that were shown and not clicked (the user never viewed them: viewed
                    items are excluded from candidates) + pre_ib positives of other users of the batch, half of them from the
                    category of the positive; a random share of the negatives is dropped, so the pool size varies.
        Neutralised shortcuts: positives always have an embedding (14% of history items have none, candidates always do);
        f1..f5 are zero for every pseudo-candidate (history items have none); the user embedding is zero (it was computed after
        the positive event); no positions (the trainer then applies neither the position bias nor the production-rank loss);
        no negative comes from the user's own memory or from another feed of the same user."""
        self.open(); S = self.S; c = self.c; rng = np.random.default_rng(seed); fid = np.sort(np.asarray(fid)); rec = []
        for f in fid:
            h0 = int(S.h_off[f]); H = int(S.H[f])
            if H < min_mem + 1: continue
            L = min(H - min_mem, jmax); he = np.asarray(c["h_emb"][h0:h0 + H]); et = np.asarray(c["h_et"][h0:h0 + L]); es = np.asarray(c["h_es"][h0:h0 + L])
            ok = he[:L] >= 0; a = np.flatnonzero(ok & (et == 1) & (es == 1))
            if len(a) == 0: a = np.flatnonzero(ok & (et == 1))
            if len(a) == 0: continue
            k = int(a[rng.integers(len(a))]); hi = np.asarray(c["h_item"][h0:h0 + H])
            gap = int(rng.integers(0, max_gap + 1)); gap = min(gap, max(0, H - (k + 1) - min_mem))
            mem = (np.flatnonzero(hi[k + 1 + gap:] != hi[k]) + k + 1 + gap)[:self.hist_max]
            if len(mem) < min_mem: continue
            c0 = int(S.c_off[f]); m = int(S.M[f]); neg = np.flatnonzero((np.asarray(c["tgt"][c0:c0 + m]) == 0) & (np.asarray(c["c_emb"][c0:c0 + m]) >= 0))
            if len(neg) > self.pre_own: neg = rng.choice(neg, self.pre_own, replace=False)
            rec.append((f, h0, k, mem, c0 + np.sort(neg), hi))
        B = len(rec); no, ni = self.pre_own, self.pre_ib; Mp = 1 + no + ni; mH = max(len(r[3]) for r in rec) if B else 1
        ce = np.full((B, Mp), -1, np.int32); cc = np.zeros((B, Mp), np.int8); cm = np.zeros((B, Mp), bool); y = np.zeros((B, Mp), np.int8)
        he_ = np.full((B, mH), -1, np.int32); hc = np.zeros((B, mH), np.int8); et_ = np.zeros((B, mH), np.int8); es_ = np.zeros((B, mH), np.int8); hm = np.zeros((B, mH), bool)
        p_emb = np.array([int(c["h_emb"][r[1] + r[2]]) for r in rec], np.int32); p_cat = np.array([int(c["h_cat"][r[1] + r[2]]) for r in rec], np.int8)
        p_item = np.array([int(r[5][r[2]]) for r in rec], np.int64); fk = np.array([r[0] for r in rec], np.int64)
        p_uid = np.asarray(S.col("user_id"))[fk].astype(np.int64) if B else np.zeros(0, np.int64)
        by_cat = {int(v): np.flatnonzero(p_cat == v) for v in np.unique(p_cat)} if B else {}
        for i, (f, h0, k, mem, own, hi) in enumerate(rec):
            ce[i, 0] = p_emb[i]; cc[i, 0] = p_cat[i]; cm[i, 0] = True; y[i, 0] = 1
            n = len(own); ce[i, 1:1 + n] = c["c_emb"][own]; cc[i, 1:1 + n] = c["c_cat"][own]; cm[i, 1:1 + n] = True
            if B > 1 and ni:                                     # positives of other users: half from the same category (hard), half random
                j = rng.integers(0, B - 1, ni); j = j + (j >= i); sc = by_cat[int(p_cat[i])]; nh = min(ni // 2, len(sc))
                if nh: j[:nh] = sc[rng.integers(0, len(sc), nh)]
                good = (j != i) & (p_item[j] != p_item[i]) & ~np.isin(p_item[j], hi[mem]) & ((p_uid[j] != p_uid[i]) | (p_uid[i] == 0))
                _, first = np.unique(j, return_index=True); uq = np.zeros(ni, bool); uq[first] = True         # one copy of each
                ce[i, 1 + no:] = p_emb[j]; cc[i, 1 + no:] = p_cat[j]; cm[i, 1 + no:] = good & uq
            keep = rng.random(Mp) < rng.uniform(0.35, 1.0); keep[0] = True; nz = np.flatnonzero(cm[i, 1:]) + 1  # variable pool size, at least 4 negatives
            if len(nz) > 4: keep[rng.choice(nz, 4, replace=False)] = True
            cm[i] &= keep
            hr = h0 + mem; n = len(mem)
            he_[i, :n] = c["h_emb"][hr]; hc[i, :n] = c["h_cat"][hr]; et_[i, :n] = c["h_et"][hr]; es_[i, :n] = c["h_es"][hr]; hm[i, :n] = True
        ce[~cm] = -1; cc[~cm] = 0
        b = dict(cm=cm, hm=hm, ce=ce, he=he_, cc=cc, hc=hc, et=et_, es=es_, f=np.zeros((B, Mp, 5), np.float32), U=np.zeros((B, 128), np.int8),
                 hour=c["hour"][fk] if B else np.zeros(0, np.float32), rows=np.zeros(int(cm.sum()), np.int64), fid=fk, rf=np.ones(B, bool),
                 pre=np.ones(B, np.float32), y=y)
        return {k_: torch.from_numpy(np.ascontiguousarray(v)) for k_, v in b.items()}

    def cpu_batch(self, fid, seed=0):
        if self.pre: return self.pre_batch(fid, seed)
        self.open(); S = self.S; c = self.c; fid = np.sort(np.asarray(fid))
        M = S.M[fid].astype(np.int64); H = np.minimum(S.H[fid].astype(np.int64), self.hist_max)
        mH = max(int(H.max()), 1); off = S.c_off[fid]
        if self.sub_p > 0 and c["pos"] is not None:
            rng = np.random.default_rng(seed); lists = []
            for m, a0 in zip(M, off):
                m = int(m); a0 = int(a0)
                if self.sub_mode == 3:                         # short random pools (val/test-like short feeds): 5..12 candidates, <= 2 positives
                    if m > 12 and rng.random() < self.sub_p:
                        yy = np.asarray(c["tgt"][a0:a0 + m]); ps = np.flatnonzero(yy == 1); ng = np.flatnonzero(yy == 0)
                        if len(ps) > 2: ps = rng.choice(ps, 2, replace=False)
                        kn = min(max(int(rng.integers(5, 13)) - len(ps), 3), len(ng))
                        if kn > 0:
                            lists.append(a0 + np.sort(np.concatenate([ps, rng.choice(ng, kn, replace=False)]))); continue
                    lists.append(np.arange(a0, a0 + m)); continue
                if m > self.sub_min and rng.random() < self.sub_p:
                    if self.sub_mode == 2:
                        k = int(rng.integers(20, min(m, 140) + 1))
                    else:
                        k = max(5, int(round(m * c["val_M"][rng.integers(len(c["val_M"]))] / 300.0)))
                    yy = np.asarray(c["tgt"][a0:a0 + m]) if k < m else None
                    if k < m and (yy == 0).any():
                        ps = np.flatnonzero(yy == 1); ng = np.flatnonzero(yy == 0)
                        kn = min(max(k - len(ps), 4), len(ng))
                        if self.sub_mode == 2 and self.sub_exp > 0:
                            w = (np.asarray(c["pos"][a0:a0 + m])[ng].astype(np.float64) + 20.0) ** self.sub_exp
                            key = np.log(w) + rng.gumbel(size=len(ng)); sel = ng[np.argpartition(-key, kn - 1)[:kn]]
                        else:
                            sel = rng.choice(ng, kn, replace=False)
                        lists.append(a0 + np.sort(np.concatenate([ps, sel]))); continue
                lists.append(np.arange(a0, a0 + m))
            M = np.array([len(l) for l in lists], np.int64); mM = int(M.max())
            cm = np.arange(mM)[None, :] < M[:, None]; cidx = np.repeat(off[:, None], mM, axis=1); cidx[cm] = np.concatenate(lists)
        else:
            mM = int(M.max()); ar = np.arange(mM)[None, :]; cm = ar < M[:, None]
            cidx = np.where(cm, off[:, None] + ar, off[:, None])
        arh = np.arange(mH)[None, :]; hm = arh < H[:, None]
        hidx = np.where(hm, S.h_off[fid][:, None] + arh, np.minimum(S.h_off[fid][:, None], len(c["h_emb"]) - 1))
        b = dict(cm=cm, hm=hm, ce=c["c_emb"][cidx], he=c["h_emb"][hidx], cc=c["c_cat"][cidx], hc=c["h_cat"][hidx],
                 et=c["h_et"][hidx], es=c["h_es"][hidx], f=c["c_f"][cidx].astype(np.float32), U=c["user_emb"][fid],
                 hour=c["hour"][fid], rows=cidx[cm], fid=fid, rf=c["rf"][fid])
        if self.caus:
            ok = self.ca_ok[fid]; ci = np.where(ok[:, None], cidx - off[:, None] + self.ca_off[fid][:, None], 0)
            b["ca"] = np.concatenate([m[ci][..., k] for m, k in self.ca], axis=-1)
            if len(self.ca_sets) > 1:                          # several lags: one of them per feed
                pick = np.random.default_rng(seed + 7919).integers(0, len(self.ca_sets), len(fid))
                for j in range(1, len(self.ca_sets)):
                    sel = pick == j
                    if sel.any(): b["ca"][sel] = np.concatenate([m[ci[sel]][..., k] for m, k in self.ca_sets[j]], axis=-1)
            if not ok.all(): b["ca"][~ok] = np.nan             # feeds without causal features (a few day-14 feeds): all missing
        if c["tgt"] is not None: b["y"] = c["tgt"][cidx]
        if "tz" in c: b["tz"] = np.asarray(c["tz"][cidx]).astype(np.float32)
        if c["pos"] is not None:
            p = c["pos"][cidx].astype(np.int64); p[~cm] = -1
            b["pos"] = np.clip(p, 0, 300).astype(np.int16); b["last"] = (p == c["maxpos"][fid][:, None].astype(np.int64)) & cm
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}


NP_BATCH = os.environ.get("AVITO_NP_BATCH", "0") == "1"      # Linux container with a tiny /dev/shm: workers ship numpy through pipes, not shared-memory tensors


class BatchDS(torch.utils.data.Dataset):
    def __init__(self, feeds, batches, seed=0, as_np=False):
        self.F = feeds; self.batches = batches; self.seed = seed; self.as_np = as_np

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        b = self.F.cpu_batch(self.batches[i], self.seed * 1_000_003 + i)
        return {k: v.numpy() for k, v in b.items()} if self.as_np else b


def _ident(x):
    return x


class _NpLoader:
    """Iterates a DataLoader whose workers return dicts of numpy arrays; yields dicts of tensors (AVITO_NP_BATCH=1)."""

    def __init__(self, dl):
        self.dl = dl

    def __len__(self):
        return len(self.dl)

    def __iter__(self):
        for b in self.dl:
            yield {k: torch.from_numpy(v) for k, v in b.items()}


def loader(feeds, batches, seed=0, workers=6):
    if workers == 0:
        return torch.utils.data.DataLoader(BatchDS(feeds, batches, seed), batch_size=None, shuffle=False, num_workers=0, pin_memory=True)
    if NP_BATCH:
        return _NpLoader(torch.utils.data.DataLoader(BatchDS(feeds, batches, seed, True), batch_size=None, shuffle=False, num_workers=workers, pin_memory=False,
                                                     prefetch_factor=6, multiprocessing_context="spawn", collate_fn=_ident))
    return torch.utils.data.DataLoader(BatchDS(feeds, batches, seed), batch_size=None, shuffle=False, num_workers=workers, pin_memory=True, prefetch_factor=6,
                                       multiprocessing_context="spawn")           # same worker start method on Windows and Linux


def used_emb(feeds, key):
    """Sorted unique embedding rows referenced by candidates/history of the given train feeds (cached on disk)."""
    path = f"{W}/emb_used_{key}.npy"
    if os.path.exists(path): return np.load(path)
    S = Split("train"); N = S.emb().shape[0]; mask = np.zeros(N, bool); fm = np.zeros(S.n, bool); fm[feeds] = True
    for col, L in (("c_emb", S.M), ("h_emb", S.H)):
        a = S.col(col); rm = np.repeat(fm, L); CH = 50_000_000
        for i in range(0, len(a), CH):
            x = np.asarray(a[i:i + CH])[rm[i:i + CH]]; mask[x[x >= 0]] = True
        del rm
    u = np.flatnonzero(mask).astype(np.int64); np.save(path, u); return u


class Table:
    """int8 item-embedding table on GPU; optionally compact (only `used` rows) with a remap vector."""

    def __init__(self, split, dev="cuda", used=None):
        em = Split(split).emb(); N = em.shape[0]; CH = 4_000_000; self.remap = None
        if used is None:
            self.E = torch.empty(em.shape, dtype=torch.int8, device=dev)
            for a in range(0, N, CH):
                self.E[a:a + CH] = torch.from_numpy(np.array(em[a:a + CH])).to(dev)
        else:
            self.remap = torch.full((N,), -1, dtype=torch.int32, device=dev)
            self.remap[torch.from_numpy(used).to(dev)] = torch.arange(len(used), dtype=torch.int32, device=dev)
            self.E = torch.empty((len(used), 128), dtype=torch.int8, device=dev)
            for a in range(0, N, CH):
                lo, hi = np.searchsorted(used, [a, min(N, a + CH)])
                if hi > lo:
                    self.E[lo:hi] = torch.from_numpy(np.array(em[a:a + CH])[used[lo:hi] - a]).to(dev)

    def to_gpu(self, b, dev="cuda"):
        g = {k: v.to(dev, non_blocking=True) for k, v in b.items() if k not in ("rows", "fid")}
        cm, hm = g["cm"], g["hm"]
        ce = g.pop("ce").long(); he = g.pop("he").long()
        if self.remap is not None:
            ce = torch.where(ce >= 0, self.remap[ce.clamp(min=0)].long(), ce); he = torch.where(he >= 0, self.remap[he.clamp(min=0)].long(), he)
        g["c_ok"] = cm & (ce >= 0); g["h_ok"] = hm & (he >= 0)
        g["C"] = self.E[ce.clamp(min=0)].float() * g["c_ok"][..., None]
        g["H"] = self.E[he.clamp(min=0)].float() * g["h_ok"][..., None]
        g["U"] = g["U"].float()
        if "ca" in g: g["ca"] = g["ca"].float()
        g["cc"] = g["cc"].long() * cm; g["hc"] = g["hc"].long() * hm
        g["et"] = g["et"].long().clamp(0, 15) * hm; g["es"] = g["es"].long().clamp(0, 31) * hm
        if "y" in g: g["y"] = g["y"].float() * cm
        if "pos" in g:
            g["pos"] = g["pos"].long(); g["last"] = g["last"].long()
        return g
