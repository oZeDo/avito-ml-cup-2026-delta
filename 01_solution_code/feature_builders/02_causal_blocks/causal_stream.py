"""Strictly causal (point-in-time) tabular feature blocks: uk_c, oc_c, fs_c, tm_c.

Design: instead of mutating streaming state, everything is stored as *time-indexed posting lists*.
All feeds of train -> val -> test are put into one chronological stream (rank r = position after a stable sort by
timestamp).  Every source fact is stored in a per-item list sorted by the rank of the feed that revealed it.
A query feed F (timestamp t_F, lag) may only read list prefixes with rank < thr(F) = #{G : ts_G < t_F - lag}
(strict: feeds with the same quantized timestamp are excluded).  Features are therefore causal by construction and
any feed can be queried independently (cheap parallelism, any subset of train).

  python causal_stream.py static                       one-off: concatenated raw arrays ($AVITO_CAUSAL_DIR/_static)
  python causal_stream.py prep  [--idx NAME] [--splits train,val,test] [--from_ts T] [--end_ts T]     (~100 s for the full stream)
  python causal_stream.py uk|oc|fs --split val|test|train [--idx NAME] [--out NAME] [--train_lag_days X]
                                   [--all | --feeds file.npy --days 11,12,13] [--compact]
        (fs writes both fs_c and tm_c; train needs --all or a feed selection; --compact stores only the selected feeds' rows)
  python causal_stream.py eval  [--out NAME] [--blocks uk_c,oc_c,fs_c,tm_c]         single-feature val NDCG (both signs) + coverage
  python causal_stream.py evaltrain --train_lag_days X --day D                      lag 0 vs lag X on the same train feeds
  python causal_stream.py cmp   --split val|train --a NAME --b NAME [--until_ts T]  leak test: bit-compare two streams' outputs

Output: $AVITO_CAUSAL_DIR/[OUT/]{train,val,test}[_lagX]/{block}.npy float16 [rows, nf] aligned with the split's candidate rows
        (compact: rows of feeds in {block}_feeds.npy only, cache order), {block}_names.json, {block}_feeds.npy (bool per feed), {block}_meta.json.

Sources:  histories of all stream feeds (first appearance of (user_id, item_id, event_type) only; user_id 0 is never merged),
          candidate lists of all stream feeds, pos/target of TRAIN feeds only (val targets are never read).
Lag:      val/test rows always use lag 0; train rows use --train_lag_days (all sources, not only labels, are cut at t_F - lag).
Windows:  label windows and dense-history windows (it_*_{1,3,7}d, ih_{1,3,7}d) end at t_lab = min(t_F - lag, end of train), so that
          "the last 24h of available train data" means the same thing for train, val and test rows; lab_stale_d = (t_F - t_lab) in days.
"""
import os, sys, time, json, argparse

os.environ.setdefault("NUMBA_NUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np
import numba
from numba import njit, prange

_FB_RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "01_raw_to_cache")
if _FB_RAW not in sys.path:
    sys.path.insert(0, _FB_RAW)
from common import Split  # noqa: E402

ROOT = os.environ.get("AVITO_CAUSAL_DIR", os.environ.get("AVITO_CAUS", "./cache_causal"))
STATIC = ROOT + "/_static"
NI = 1 << 27
SPLITS = ("train", "val", "test")
DAY = 86400
TRAIN_DAY0 = 20702      # (min train ts + 3h) // 86400 -> day offset 0 = 06.09
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def peak_rss():
    try:
        import ctypes, ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = wt.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
        ctypes.windll.psapi.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return f"peak working set {c.PeakWorkingSetSize / 2**30:.2f} GB, peak commit {c.PeakPagefileUsage / 2**30:.2f} GB"
    except Exception as ex:
        return f"n/a ({ex})"


def omm(path, dtype, shape):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def ld(path):
    return np.load(path, mmap_mode="r")


def prime(*paths):
    """sequential read to warm the OS file cache before random access through a memmap"""
    for p in paths:
        with open(p, "rb", buffering=0) as f:
            while f.read(64 << 20): pass


# ----------------------------------------------------------------------------------------------------------------------
# static: concatenated raw arrays over (train, val, test) in cache order; gf = global feed id
# ----------------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _flags(pos, tgt, off, flag):
    """train rows: 2 = click, 1 = seen-and-skipped (pos < last clicked pos, target 0), 3 = below last click, 0 = feed w/o click"""
    for f in range(len(off) - 1):
        pm = -1
        for r in range(off[f], off[f + 1]):
            if tgt[r] == 1 and pos[r] > pm: pm = pos[r]
        if pm < 0: continue
        for r in range(off[f], off[f + 1]):
            if tgt[r] == 1: flag[r] = 2
            elif pos[r] < pm: flag[r] = 1
            else: flag[r] = 3


def build_static():
    os.makedirs(STATIC, exist_ok=True)
    Ss = [Split(s) for s in SPLITS]
    np.save(f"{STATIC}/g_ts.npy", np.concatenate([np.asarray(S.col("ts")) for S in Ss]).astype(np.int64))
    np.save(f"{STATIC}/g_uid.npy", np.concatenate([np.asarray(S.col("user_id")) for S in Ss]).astype(np.int32))
    np.save(f"{STATIC}/g_nf.npy", np.array([S.n for S in Ss], np.int64))
    for nm, key in (("HA_off", "H"), ("CA_off", "M")):
        ln = np.concatenate([np.asarray(S.col(key)) for S in Ss]).astype(np.int64)
        off = np.zeros(len(ln) + 1, np.int64); np.cumsum(ln, out=off[1:]); np.save(f"{STATIC}/{nm}.npy", off)
    for nm, key, dt in (("ha_item", "h_item", np.int32), ("ha_et", "h_et", np.int8), ("ha_es", "h_es", np.int8),
                        ("ca_item", "c_item", np.int32), ("ca_cat", "c_cat", np.int8)):
        tot = sum(len(S.col(key)) for S in Ss); mm = omm(f"{STATIC}/{nm}.npy", dt, (tot,)); p = 0
        for S in Ss:
            a = S.col(key)
            for i in range(0, len(a), 50_000_000):
                b = np.asarray(a[i:i + 50_000_000]); mm[p:p + len(b)] = b; p += len(b)
        mm.flush(); del mm; log("static", nm, tot)
    R = Ss[0]; nc = sum(int(S.c_off[-1]) for S in Ss)
    fl = omm(f"{STATIC}/ca_flag.npy", np.int8, (nc,)); fl[:] = 0
    _flags(R.col("c_pos"), R.col("c_target"), R.c_off, fl)   # TRAIN ONLY; val/test flags stay 0
    fl.flush(); log("static flags", np.bincount(np.asarray(fl[:int(R.c_off[-1])]), minlength=4))


# ----------------------------------------------------------------------------------------------------------------------
# stream index
# ----------------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _hslot(key, mask):
    return ((key * 2654435761) >> 12) & mask


@njit(parallel=True, cache=True)
def _dedup_keep(grp_off, grp_rank, s_gf, HA_off, ha_item, ha_et, keep, dh_len):
    """keep[row] = 1 for the first appearance (in stream order) of (user, item, event_type); groups = users (anon feeds are singletons)"""
    ng = len(grp_off) - 1; nchunk = 2048 if ng > 200000 else 8
    for c in prange(nchunk):
        g0 = ng * c // nchunk; g1 = ng * (c + 1) // nchunk; mx = 1
        for g in range(g0, g1):
            tot = 0
            for i in range(grp_off[g], grp_off[g + 1]):
                gf = s_gf[grp_rank[i]]; tot += HA_off[gf + 1] - HA_off[gf]
            if tot > mx: mx = tot
        size = 64
        while size < 2 * mx: size *= 2
        mask = size - 1; tab = np.full(size, -1, np.int64); used = np.empty(mx, np.int64)
        for g in range(g0, g1):
            nu = 0
            for i in range(grp_off[g], grp_off[g + 1]):
                r = grp_rank[i]; gf = s_gf[r]; k = 0
                for row in range(HA_off[gf], HA_off[gf + 1]):
                    key = np.int64(ha_item[row]) * 16 + ha_et[row]; h = _hslot(key, mask)
                    while tab[h] != -1 and tab[h] != key: h = (h + 1) & mask
                    if tab[h] == -1:
                        tab[h] = key; used[nu] = h; nu += 1; keep[row] = True; k += 1
                dh_len[r] = k
            for j in range(nu): tab[used[j]] = -1


@njit(cache=True)
def _layout(grp_off, grp_rank, dh_len, dh_start, dh_bend, nxt):
    """user-contiguous timeline blocks: newest feed's new events first.  nxt[r] = user's next later feed (rank) or -1"""
    cur = 0
    for g in range(len(grp_off) - 1):
        a = grp_off[g]; b = grp_off[g + 1]
        for i in range(b - 1, a - 1, -1):
            r = grp_rank[i]; dh_start[r] = cur; cur += dh_len[r]
            nxt[r] = grp_rank[i + 1] if i + 1 < b else -1
        for i in range(a, b): dh_bend[grp_rank[i]] = cur
    return cur


@njit(parallel=True, cache=True)
def _fill_dh(s_gf, HA_off, ha_item, ha_et, ha_es, keep, dh_start, dh_item, dh_meta):
    for r in prange(len(s_gf)):
        gf = s_gf[r]; k = dh_start[r]
        for row in range(HA_off[gf], HA_off[gf + 1]):
            if keep[row]:
                dh_item[k] = ha_item[row]; es = ha_es[row]
                if es > 5: es = 5
                if es < 0: es = 0
                dh_meta[k] = (ha_et[row] - 1) * 6 + es; k += 1


@njit(cache=True)
def _cls(code):
    """2-bit event class: 0 = view from source 1, 1 = view from source 2, 2 = other view / type 10, 3 = deep (types 2..9)"""
    et = code // 6 + 1; es = code % 6
    if et == 1:
        if es == 1: return 0
        if es == 2: return 1
        return 2
    if et == 10: return 2
    return 3


@njit(cache=True)
def _count(items, off):
    for i in range(len(items)): off[items[i] + 1] += 1


@njit(cache=True)
def _cumsum_u32(off):
    s = 0
    for i in range(len(off)):
        s += off[i]; off[i] = s
    return s


@njit(cache=True)
def _post_hist(dh_start, dh_len, dh_item, dh_meta, cur, post):
    """history posting lists; entry = rank << 10 | pos_in_segment << 2 | cls (sorted by rank inside an item)"""
    for r in range(len(dh_start)):
        st = dh_start[r]
        for k in range(dh_len[r]):
            it = dh_item[st + k]; p = cur[it]; cur[it] = p + 1
            post[p] = (np.int64(r) << 10) | (k << 2) | _cls(dh_meta[st + k])


@njit(cache=True)
def _count_cand(s_gf, CA_off, ca_item, ca_flag, oc, ok, osk):
    for r in range(len(s_gf)):
        gf = s_gf[r]
        for row in range(CA_off[gf], CA_off[gf + 1]):
            it = ca_item[row]; oc[it + 1] += 1; f = ca_flag[row]
            if f == 2: ok[it + 1] += 1
            elif f == 1: osk[it + 1] += 1


@njit(cache=True)
def _post_cand(s_gf, CA_off, ca_item, ca_flag, oc, ok, osk, pc, pk, ps):
    """candidate posting lists: pc = all appearances (rank << 2 | flag), pk = train clicks (rank), ps = train seen-and-skipped (rank)"""
    for r in range(len(s_gf)):
        gf = s_gf[r]
        for row in range(CA_off[gf], CA_off[gf + 1]):
            it = ca_item[row]; f = ca_flag[row]
            p = oc[it]; oc[it] = p + 1; pc[p] = (np.int64(r) << 2) | f
            if f == 2:
                p = ok[it]; ok[it] = p + 1; pk[p] = r
            elif f == 1:
                p = osk[it]; osk[it] = p + 1; ps[p] = r


@njit(cache=True)
def _unshift(off):
    for i in range(len(off) - 1, 0, -1): off[i] = off[i - 1]
    off[0] = 0


def build_index(name, splits, from_ts, end_ts, gap_from=0, gap_to=0):
    d = f"{ROOT}/_idx_{name}"; os.makedirs(d, exist_ok=True)
    g_ts = np.load(f"{STATIC}/g_ts.npy"); g_uid = np.load(f"{STATIC}/g_uid.npy"); nf = np.load(f"{STATIC}/g_nf.npy")
    HA_off = np.load(f"{STATIC}/HA_off.npy"); CA_off = np.load(f"{STATIC}/CA_off.npy")
    base = np.concatenate([[0], np.cumsum(nf)])
    m = np.zeros(len(g_ts), bool)
    for i, s in enumerate(SPLITS):
        if s in splits: m[base[i]:base[i + 1]] = True
    m &= (g_ts >= from_ts) & (g_ts < end_ts)
    if gap_to > gap_from: m &= ~((g_ts >= gap_from) & (g_ts < gap_to))     # drop a time window (e.g. the last train days: val then sees a test-like stale archive)
    gfs = np.flatnonzero(m); o = np.argsort(g_ts[gfs], kind="stable"); s_gf = gfs[o].astype(np.int64)
    s_ts = g_ts[s_gf]; s_uid = g_uid[s_gf]; NS = len(s_gf)
    assert NS < (1 << 22)
    np.save(f"{d}/s_gf.npy", s_gf); np.save(f"{d}/s_ts.npy", s_ts); np.save(f"{d}/s_uid.npy", s_uid)
    json.dump(dict(splits=list(splits), from_ts=int(from_ts), end_ts=int(end_ts), NS=int(NS)), open(f"{d}/meta.json", "w"))
    log("stream feeds", NS)
    # user embeddings by rank
    ue = omm(f"{d}/s_uemb.npy", np.int8, (NS, 128))
    for i, s in enumerate(SPLITS):
        sel = np.flatnonzero((s_gf >= base[i]) & (s_gf < base[i + 1]))
        src = Split(s).col("user_emb")
        for a in range(0, len(sel), 400_000):
            ss = sel[a:a + 400_000]; ue[ss] = src[np.sort(s_gf[ss] - base[i])][np.argsort(np.argsort(s_gf[ss] - base[i]))]
    nr = np.empty(NS, np.float32)
    for a in range(0, NS, 500_000):
        x = np.asarray(ue[a:a + 500_000]).astype(np.float32); n2 = np.sqrt((x * x).sum(1)); nr[a:a + 500_000] = np.where(n2 > 0, 1.0 / np.maximum(n2, 1e-9), 0.0)
    np.save(f"{d}/s_inorm.npy", nr); ue.flush(); del ue
    # user groups (uid != 0); anonymous feeds are singleton groups
    o = np.lexsort((np.arange(NS), s_uid)); u = s_uid[o]
    newg = np.ones(NS, bool); newg[1:] = (u[1:] != u[:-1]) | (u[1:] == 0)
    grp_off = np.concatenate([np.flatnonzero(newg), [NS]]).astype(np.int64); grp_rank = o.astype(np.int64)
    grp_uid = u[grp_off[:-1]]
    np.save(f"{d}/grp_off.npy", grp_off); np.save(f"{d}/grp_rank.npy", grp_rank); np.save(f"{d}/grp_uid.npy", grp_uid)
    log("groups", len(grp_off) - 1)
    # dedup
    ha_item = ld(f"{STATIC}/ha_item.npy"); ha_et = ld(f"{STATIC}/ha_et.npy"); ha_es = ld(f"{STATIC}/ha_es.npy")
    prime(f"{STATIC}/ha_item.npy", f"{STATIC}/ha_et.npy")
    keep = omm(f"{d}/_keep.tmp.npy", np.bool_, (len(ha_item),)); dh_len = np.zeros(NS, np.int64)   # file-backed: no commit charge
    _dedup_keep(grp_off, grp_rank, s_gf, HA_off, ha_item, ha_et, keep, dh_len)
    dh_start = np.zeros(NS, np.int64); dh_bend = np.zeros(NS, np.int64); nxt = np.zeros(NS, np.int64)
    NE = _layout(grp_off, grp_rank, dh_len, dh_start, dh_bend, nxt)
    raw = int((HA_off[s_gf + 1] - HA_off[s_gf]).sum())
    log("dedup events", NE, "of raw", raw, f"({NE / max(raw, 1):.3f})")
    np.save(f"{d}/dh_start.npy", dh_start); np.save(f"{d}/dh_len.npy", dh_len); np.save(f"{d}/dh_bend.npy", dh_bend); np.save(f"{d}/nxt.npy", nxt)
    dh_item = omm(f"{d}/dh_item.npy", np.int32, (NE,)); dh_meta = omm(f"{d}/dh_meta.npy", np.int8, (NE,))
    _fill_dh(s_gf, HA_off, ha_item, ha_et, ha_es, keep, dh_start, dh_item, dh_meta)
    del keep; os.remove(f"{d}/_keep.tmp.npy"); dh_item.flush(); dh_meta.flush(); log("dh filled")
    # history postings
    off = omm(f"{d}/ph_off.npy", np.uint32, (NI + 1,)); _count(dh_item, off); _cumsum_u32(off)
    ph = omm(f"{d}/ph.npy", np.uint32, (NE,)); _post_hist(dh_start, dh_len, dh_item, dh_meta, off, ph); _unshift(off)
    off.flush(); ph.flush(); del ph, off, dh_item, dh_meta; log("hist postings")
    # candidate postings
    ca_item = ld(f"{STATIC}/ca_item.npy"); ca_flag = ld(f"{STATIC}/ca_flag.npy"); prime(f"{STATIC}/ca_item.npy", f"{STATIC}/ca_flag.npy")
    oc = omm(f"{d}/pc_off.npy", np.uint32, (NI + 1,)); ok = omm(f"{d}/pk_off.npy", np.uint32, (NI + 1,)); osk = omm(f"{d}/ps_off.npy", np.uint32, (NI + 1,))
    _count_cand(s_gf, CA_off, ca_item, ca_flag, oc, ok, osk)
    nc = _cumsum_u32(oc); nk = _cumsum_u32(ok); nsk = _cumsum_u32(osk)
    pc = omm(f"{d}/pc.npy", np.uint32, (nc,)); pk = omm(f"{d}/pk.npy", np.int32, (max(nk, 1),)); ps = omm(f"{d}/ps.npy", np.int32, (max(nsk, 1),))
    _post_cand(s_gf, CA_off, ca_item, ca_flag, oc, ok, osk, pc, pk, ps)
    for a in (oc, ok, osk): _unshift(a)
    oc.flush(); ok.flush(); osk.flush(); pc.flush(); pk.flush(); ps.flush()
    log("cand postings: all", nc, "clicks", nk, "skips", nsk, "-> index done", d)


class Index:
    def __init__(self, name):
        self.d = f"{ROOT}/_idx_{name}"; self.meta = json.load(open(f"{self.d}/meta.json")); self._c = {}

    def __getattr__(self, k):
        if k.startswith("_"): raise AttributeError(k)
        c = self.__dict__["_c"]
        if k not in c:
            p = f"{self.d}/{k}.npy"
            c[k] = ld(p) if os.path.getsize(p) > 64_000_000 else np.load(p)
        return c[k]


# ----------------------------------------------------------------------------------------------------------------------
# shared numba helpers
# ----------------------------------------------------------------------------------------------------------------------
@njit(inline="always")
def _lb(arr, a, b, v):
    """first i in [a, b) with arr[i] >= v"""
    while a < b:
        m = (a + b) >> 1
        if np.int64(arr[m]) < v: a = m + 1
        else: b = m
    return a


@njit(inline="always")
def _topk_mean(sims, n, k):
    """mean of the k largest of sims[:n] (k <= 8)"""
    top = np.full(8, -9.0, np.float32)
    for i in range(n):
        v = sims[i]
        if v > top[k - 1]:
            j = k - 1
            while j > 0 and top[j - 1] < v:
                top[j] = top[j - 1]; j -= 1
            top[j] = v
    s = 0.0; c = 0
    for j in range(k):
        if top[j] > -8.0: s += top[j]; c += 1
    return s / c if c > 0 else np.nan


# ----------------------------------------------------------------------------------------------------------------------
# uk_c : behavioural user-vector features
# ----------------------------------------------------------------------------------------------------------------------
UK_NAMES = (["uk_h_n", "uk_h_mean", "uk_h_max", "uk_h_top5", "uk_h_cent", "uk_h_kern", "uk_h_cnt50"]
            + [f"uk_h{c}_{k}" for c in ("v1", "v2", "vo", "d") for k in ("n", "mean", "max")] + ["uk_hd_cent"]
            + ["uk_c_n", "uk_c_mean", "uk_c_max", "uk_c_top3", "uk_c_cent"]
            + ["uk_s_n", "uk_s_mean", "uk_s_max", "uk_s_top5", "uk_s_cent"]
            + ["uk_kctr10", "uk_kctr04", "uk_c_m_s", "uk_cent_c_m_s", "uk_h_m_s", "uk_cent_h_m_s"])
NUK = len(UK_NAMES)


@njit(inline="always")
def _scan_users(post, a, e, L, shift, uf, s_uid, s_uemb, s_inorm, uu, wc, cen, cend, sims, cls):
    """walk the most recent <= L entries of post[a:e) (excluding the query user's own feeds); cos with uu, centroids"""
    n = 0; i = e - 1; lim = e - L - 64
    for k in range(128): cen[k] = 0.0; cend[k] = 0.0
    while i >= a and n < L and i >= lim:
        ent = np.int64(post[i]); i -= 1
        r = ent >> shift; c = (ent & 3) if shift > 0 else 0
        if uf != 0 and s_uid[r] == uf: continue
        inr = s_inorm[r]; w = wc[c]; s = np.float32(0.0)
        for k in range(128):
            vf = np.float32(s_uemb[r, k]) * inr
            s += uu[k] * vf; cen[k] += w * vf
        if c == 3:
            for k in range(128): cend[k] += np.float32(s_uemb[r, k]) * inr
        sims[n] = s; cls[n] = c; n += 1
    return n


@njit(inline="always")
def _cent_cos(uu, cen):
    d = 0.0; q = 0.0
    for k in range(128): d += uu[k] * cen[k]; q += cen[k] * cen[k]
    return d / np.sqrt(q) if q > 1e-12 else np.nan


@njit(parallel=True, cache=True)
def uk_kernel(q_sel, q_off, q_item, q_thr, q_uid, q_uemb, ph_off, ph, pk_off, pk, ps_off, ps, s_uid, s_uemb, s_inorm, LH, LC, LS, out):
    nq = len(q_thr); LM = max(LH, max(LC, LS))
    wh = np.array([1.0, 1.0, 1.0, 2.0], np.float32); w1 = np.ones(4, np.float32)
    for qi in prange(nq):
        if not q_sel[qi]: continue
        thr = q_thr[qi]; uf = q_uid[qi]
        uu = np.empty(128, np.float32); q = 0.0
        for k in range(128):
            v = np.float32(q_uemb[qi, k]); uu[k] = v; q += v * v
        inv = np.float32(1.0 / np.sqrt(q)) if q > 0 else np.float32(0.0)
        for k in range(128): uu[k] *= inv
        cen = np.empty(128, np.float32); cend = np.empty(128, np.float32); sims = np.empty(LM, np.float32); cls = np.empty(LM, np.int64)
        cn = np.zeros(4); cs = np.zeros(4); cm = np.zeros(4)
        for j in range(q_off[qi], q_off[qi + 1]):
            x = q_item[j]
            for k in range(NUK): out[j, k] = np.nan
            # ---- users with the item in their history
            a = np.int64(ph_off[x]); e = _lb(ph, a, np.int64(ph_off[x + 1]), thr << 10); nh = e - a
            n = _scan_users(ph, a, e, LH, 10, uf, s_uid, s_uemb, s_inorm, uu, wh, cen, cend, sims, cls)
            out[j, 0] = np.log1p(nh); h_mean = np.nan; h_cent = np.nan
            for c in range(4): out[j, 7 + 3 * c] = 0.0
            out[j, 6] = 0.0
            if n > 0:
                sm = 0.0; mx = -9.0; kr = 0.0; c50 = 0
                for c in range(4): cn[c] = 0.0; cs[c] = 0.0; cm[c] = -9.0
                for i in range(n):
                    s = sims[i]; sm += s; kr += np.exp((s - 1.0) * 10.0); c = cls[i]
                    if s > mx: mx = s
                    if s > 0.5: c50 += 1
                    cn[c] += 1; cs[c] += s
                    if s > cm[c]: cm[c] = s
                h_mean = sm / n; h_cent = _cent_cos(uu, cen)
                out[j, 1] = h_mean; out[j, 2] = mx; out[j, 3] = _topk_mean(sims, n, 5); out[j, 4] = h_cent
                out[j, 5] = np.log(kr * (max(nh, n) / n) + 1e-6); out[j, 6] = c50
                for c in range(4):
                    out[j, 7 + 3 * c] = cn[c]
                    if cn[c] > 0: out[j, 8 + 3 * c] = cs[c] / cn[c]; out[j, 9 + 3 * c] = cm[c]
                if cn[3] > 0: out[j, 19] = _cent_cos(uu, cend)
            # ---- users who clicked the item in train
            a = np.int64(pk_off[x]); e = _lb(pk, a, np.int64(pk_off[x + 1]), thr); nc = e - a
            n = _scan_users(pk, a, e, LC, 0, uf, s_uid, s_uemb, s_inorm, uu, w1, cen, cend, sims, cls)
            out[j, 20] = np.log1p(nc); c_mean = np.nan; c_cent = np.nan; kc10 = 0.0; kc04 = 0.0
            if n > 0:
                sm = 0.0; mx = -9.0
                for i in range(n):
                    s = sims[i]; sm += s; kc10 += np.exp((s - 1.0) * 10.0); kc04 += np.exp((s - 1.0) * 25.0)
                    if s > mx: mx = s
                sc = max(nc, n) / n; kc10 *= sc; kc04 *= sc
                c_mean = sm / n; c_cent = _cent_cos(uu, cen)
                out[j, 21] = c_mean; out[j, 22] = mx; out[j, 23] = _topk_mean(sims, n, 3); out[j, 24] = c_cent
            # ---- users who saw and skipped the item in train
            a = np.int64(ps_off[x]); e = _lb(ps, a, np.int64(ps_off[x + 1]), thr); nsk = e - a
            n = _scan_users(ps, a, e, LS, 0, uf, s_uid, s_uemb, s_inorm, uu, w1, cen, cend, sims, cls)
            out[j, 25] = np.log1p(nsk); s_mean = np.nan; s_cent = np.nan; ks10 = 0.0; ks04 = 0.0
            if n > 0:
                sm = 0.0; mx = -9.0
                for i in range(n):
                    s = sims[i]; sm += s; ks10 += np.exp((s - 1.0) * 10.0); ks04 += np.exp((s - 1.0) * 25.0)
                    if s > mx: mx = s
                sc = max(nsk, n) / n; ks10 *= sc; ks04 *= sc
                s_mean = sm / n; s_cent = _cent_cos(uu, cen)
                out[j, 26] = s_mean; out[j, 27] = mx; out[j, 28] = _topk_mean(sims, n, 5); out[j, 29] = s_cent
            # ---- kernel CTR among similar users that saw the item, contrasts
            if nc + nsk > 0:
                out[j, 30] = (kc10 + 0.036 * 2e-3) / (kc10 + ks10 + 2e-3)
                out[j, 31] = (kc04 + 0.036 * 1e-5) / (kc04 + ks04 + 1e-5)
            out[j, 32] = c_mean - s_mean; out[j, 33] = c_cent - s_cent; out[j, 34] = h_mean - s_mean; out[j, 35] = h_cent - s_cent


# ----------------------------------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------------------------------
OC_NAMES = ([f"oc_{w}_{k}" for w in ("all", "d", "w3", "fwd") for k in ("sum", "nsum", "nmax")]
            + ["oc_all_rec", "oc_d_rec", "oc_aa", "oc_bm25", "oc_cmax", "oc_csum", "oc_nz", "oc_nzshare", "oc_first", "oc_n3", "oc_n10",
               "oc_qdeep", "oc_occ", "oc_used", "oc_tdeep", "oc_hlen"])
NOC = len(OC_NAMES)


@njit(parallel=True, cache=True)
def oc_kernel(q_sel, q_off, q_item, q_thr, q_uid, q_hoff, q_hitem, q_het, ph_off, ph, dh_item, dh_meta, dh_start, dh_bend, nxt, s_uid, W, max_occ, out):
    """ID co-occurrence: occurrences of candidate X in OTHER users' deduplicated timelines (most recent max_occ before thr);
    items within +-W events of the occurrence that are also in the query feed's history are accumulated per history slot."""
    nq = len(q_thr); mask = 1023
    wcls = np.array([1.0, 1.0, 1.0, 2.0], np.float32)
    for qi in prange(nq):
        if not q_sel[qi]: continue
        thr = q_thr[qi]; uf = q_uid[qi]; thr10 = thr << 10
        tab_k = np.full(1024, -1, np.int64); tab_v = np.zeros(1024, np.int64)
        slot_item = np.empty(256, np.int64); slot_deep = np.zeros(256, np.bool_); pop = np.empty(256, np.float64); m = 0
        for r in range(q_hoff[qi], q_hoff[qi + 1]):
            x = np.int64(q_hitem[r]); h = _hslot(x, mask)
            while tab_k[h] != -1 and tab_k[h] != x: h = (h + 1) & mask
            if tab_k[h] == -1:
                tab_k[h] = x; tab_v[h] = m; slot_item[m] = x; m += 1
            et = q_het[r]
            if et != 1 and et != 10: slot_deep[tab_v[h]] = True
        for s in range(m):
            x = slot_item[s]; a = np.int64(ph_off[x]); pop[s] = _lb(ph, a, np.int64(ph_off[x + 1]), thr10) - a
        acc = np.zeros((4, 256), np.float64)
        for j in range(q_off[qi], q_off[qi + 1]):
            x = np.int64(q_item[j])
            for k in range(NOC): out[j, k] = 0.0
            out[j, 20] = np.nan; out[j, 27] = m
            a = np.int64(ph_off[x]); e = _lb(ph, a, np.int64(ph_off[x + 1]), thr10); nx = e - a
            out[j, 24] = np.log1p(nx)
            if m == 0 or nx == 0: continue
            for w in range(4):
                for s in range(m): acc[w, s] = 0.0
            used = 0; tdeep = 0; i = e - 1; lo_i = max(a, e - max_occ)
            while i >= lo_i:
                ent = np.int64(ph[i]); i -= 1
                r = ent >> 10
                if uf != 0 and s_uid[r] == uf: continue
                used += 1; cx = ent & 3
                if cx == 3: tdeep += 1
                ev = dh_start[r] + ((ent >> 2) & 255)
                lo = dh_start[r]; h2 = nxt[r]
                while h2 >= 0 and h2 < thr and ev - lo < W:      # bridge into the same user's later feeds that are still < thr
                    lo = dh_start[h2]; h2 = nxt[h2]
                w0 = max(lo, ev - W); w1 = min(dh_bend[r], ev + W + 1); wx = wcls[cx]
                for e2 in range(w0, w1):
                    y = np.int64(dh_item[e2])
                    if y == x: continue
                    h = _hslot(y, mask)
                    while tab_k[h] != -1 and tab_k[h] != y: h = (h + 1) & mask
                    if tab_k[h] == -1: continue
                    s = tab_v[h]; d = e2 - ev; ad = abs(d); base = wx * wcls[_cls(dh_meta[e2])]
                    acc[0, s] += base; acc[1, s] += base / ad
                    if ad <= 3: acc[2, s] += 1.0
                    if d > 0: acc[3, s] += base / np.sqrt(ad)
            scale = nx / max(used, 1)
            out[j, 25] = np.log1p(used); out[j, 26] = tdeep / max(used, 1)
            nz = 0; first = -1; n3 = 0.0; n10 = 0.0; qdeep = 0.0; aa = 0.0; bm = 0.0; cmax = 0.0; csum = 0.0
            for w in range(4):
                ssum = 0.0; nsum = 0.0; nmax = 0.0; rec = 0.0
                for s in range(m):
                    v = acc[w, s]
                    if v > 0:
                        v *= scale; nv = 100.0 * v / np.sqrt((nx + 5.0) * (pop[s] + 5.0))
                        ssum += v; nsum += nv; rec += nv * np.exp(-s / 15.0)
                        if nv > nmax: nmax = nv
                        if w == 0:
                            nz += 1
                            if first < 0: first = s
                            if s < 3: n3 += nv
                            if s < 10: n10 += nv
                            if slot_deep[s]: qdeep += nv
                            aa += v / np.log(pop[s] + 3.0)
                            bm += max(0.0, np.log((thr + 1.0) / (pop[s] + 1.0))) * v / (v + 1.2)
                            c = 100.0 * v / (pop[s] + 5.0); csum += c
                            if c > cmax: cmax = c
                out[j, w * 3] = np.log1p(ssum); out[j, w * 3 + 1] = nsum; out[j, w * 3 + 2] = nmax
                if w == 0: out[j, 12] = rec
                if w == 1: out[j, 13] = rec
            out[j, 14] = np.log1p(aa); out[j, 15] = bm; out[j, 16] = cmax; out[j, 17] = np.log1p(csum)
            out[j, 18] = nz; out[j, 19] = nz / m
            if first >= 0: out[j, 20] = first
            out[j, 21] = n3; out[j, 22] = n10; out[j, 23] = qdeep


# ----------------------------------------------------------------------------------------------------------------------
# fs_c / tm_c : counters and time features
# ----------------------------------------------------------------------------------------------------------------------
FS_NAMES = (["it_imp_all", "it_imp_7d", "it_imp_3d", "it_imp_1d", "it_clk_all", "it_clk_7d", "it_clk_3d", "it_clk_1d", "it_skip_all", "it_skip_7d",
             "it_ctr_all", "it_ctr_7d", "it_ctr_3d", "it_ctrs_all", "it_ctrs_7d", "it_imp_3d_share", "lab_stale_d",
             "ih_all", "ih_7d", "ih_3d", "ih_1d"] + [f"ih_et{k}" for k in range(8)] + [f"ih_es{k}" for k in (1, 2, 3, 4, 5)]
            + ["ih_deep_share", "ih_per_imp",
               "up_nfeeds_any", "up_dt_any_h", "up_nfeeds_tr", "up_imp_tr", "up_clk_tr", "up_ctr_tr", "up_cat_imp", "up_cat_clk", "up_cat_ctr",
               "up_it_cnt", "up_it_dt_h", "up_it_flag", "u_known"])
NFS = len(FS_NAMES)
TM_NAMES = ["tm_c_n", "tm_vt_n1d", "tm_vt_n3d", "tm_c_first_d", "tm_c_last_h", "tm_c_span_d", "tm_h_first_d", "tm_h_last_h", "tm_h_span_d",
            "tm_any_first_d", "tm_c_rate", "tm_h_rate", "tm_vt_n", "tm_hvt_n"]
NTM = len(TM_NAMES)
P0 = 0.022   # train share of clicks among candidates
P1 = 0.036   # train share of clicks among seen (click + skipped-above-last-click)


@njit(parallel=True, cache=True)
def fs_kernel(q_sel, q_off, q_item, q_cat, q_ts, q_thr, q_thrtr, q_tl, q_th, q_stale, q_uid, q_grp,
              pc_off, pc, pk_off, pk, ps_off, ps, ph_off, ph, dh_start, dh_meta, s_ts, s_uid, s_gf, grp_off, grp_rank,
              CA_off, ca_item, ca_cat, ca_flag, n_gf_train, ns_train, LW, LF, out, otm):
    nq = len(q_thr); mask = 1023
    etg = np.array([0, 0, 1, 2, 3, 4, 4, 5, 6, 6, 7], np.int64)
    for qi in prange(nq):
        if not q_sel[qi]: continue
        thr = q_thr[qi]; ttr = q_thrtr[qi]; uf = q_uid[qi]; t = q_ts[qi]; g = q_grp[qi]
        r0 = q_off[qi]; M = q_off[qi + 1] - r0
        # ---- the user's own past feeds (uid != 0), strictly before thr
        np_any = 0; dt_any = np.nan; nf_tr = 0; imp = 0.0; clk = 0.0
        cat_imp = np.zeros(64); cat_clk = np.zeros(64)
        it_cnt = np.zeros(M); it_last = np.full(M, -1, np.int64); it_flag = np.full(M, -1, np.int64)
        if g >= 0:
            a = grp_off[g]; b = grp_off[g + 1]; e = _lb(grp_rank, a, b, thr); np_any = e - a
            nf_tr = _lb(grp_rank, a, b, ttr) - a
            if np_any > 0:
                dt_any = (t - s_ts[grp_rank[e - 1]]) / 3600.0
                tab_k = np.full(1024, -1, np.int64); tab_v = np.zeros(1024, np.int64)
                for jj in range(M):
                    x = np.int64(q_item[r0 + jj]); h = _hslot(x, mask)
                    while tab_k[h] != -1 and tab_k[h] != x: h = (h + 1) & mask
                    tab_k[h] = x; tab_v[h] = jj
                for i in range(max(a, e - LF), e):
                    r = grp_rank[i]; gf = s_gf[r]; tr = gf < n_gf_train
                    for row in range(CA_off[gf], CA_off[gf + 1]):
                        f = ca_flag[row]
                        if tr:
                            imp += 1; c = ca_cat[row]; cat_imp[c] += 1
                            if f == 2: clk += 1; cat_clk[c] += 1
                        y = np.int64(ca_item[row]); h = _hslot(y, mask)
                        while tab_k[h] != -1 and tab_k[h] != y: h = (h + 1) & mask
                        if tab_k[h] == y:
                            jj = tab_v[h]; it_cnt[jj] += 1; it_last[jj] = s_ts[r]; it_flag[jj] = f if tr else 0
        gcnt = np.zeros(8); ecnt = np.zeros(6)
        for j in range(r0, r0 + M):
            x = q_item[j]; jj = j - r0
            for k in range(NFS): out[j, k] = np.nan
            for k in range(NTM): otm[j, k] = np.nan
            # ---- train impressions / clicks / skips (label windows end at t_lab = min(t_ref, end of train))
            a = np.int64(pc_off[x]); b = np.int64(pc_off[x + 1])
            e_any = _lb(pc, a, b, thr << 2); e_tr = _lb(pc, a, e_any, ttr << 2)
            imp_all = e_tr - a
            imp_7 = e_tr - _lb(pc, a, e_tr, q_tl[qi, 2] << 2); imp_3 = e_tr - _lb(pc, a, e_tr, q_tl[qi, 1] << 2); imp_1 = e_tr - _lb(pc, a, e_tr, q_tl[qi, 0] << 2)
            ka = np.int64(pk_off[x]); ke = _lb(pk, ka, np.int64(pk_off[x + 1]), thr); clk_all = ke - ka
            clk_7 = ke - _lb(pk, ka, ke, q_tl[qi, 2]); clk_3 = ke - _lb(pk, ka, ke, q_tl[qi, 1]); clk_1 = ke - _lb(pk, ka, ke, q_tl[qi, 0])
            sa = np.int64(ps_off[x]); se = _lb(ps, sa, np.int64(ps_off[x + 1]), thr); sk_all = se - sa; sk_7 = se - _lb(ps, sa, se, q_tl[qi, 2])
            out[j, 0] = np.log1p(imp_all); out[j, 1] = np.log1p(imp_7); out[j, 2] = np.log1p(imp_3); out[j, 3] = np.log1p(imp_1)
            out[j, 4] = np.log1p(clk_all); out[j, 5] = np.log1p(clk_7); out[j, 6] = np.log1p(clk_3); out[j, 7] = np.log1p(clk_1)
            out[j, 8] = np.log1p(sk_all); out[j, 9] = np.log1p(sk_7)
            out[j, 10] = (clk_all + 5 * P0) / (imp_all + 5.0); out[j, 11] = (clk_7 + 5 * P0) / (imp_7 + 5.0); out[j, 12] = (clk_3 + 5 * P0) / (imp_3 + 5.0)
            out[j, 13] = (clk_all + 2 * P1) / (clk_all + sk_all + 2.0); out[j, 14] = (clk_7 + 2 * P1) / (clk_7 + sk_7 + 2.0)
            out[j, 15] = imp_3 / (imp_all + 1.0); out[j, 16] = q_stale[qi]
            # ---- popularity in histories (first-appearance events of all stream feeds before thr)
            ha = np.int64(ph_off[x]); he = _lb(ph, ha, np.int64(ph_off[x + 1]), thr << 10); nh = he - ha
            out[j, 17] = np.log1p(nh)
            he_tr = _lb(ph, ha, he, ttr << 10)      # windows over the dense TRAIN stream, ending at t_lab (same anchoring as the label windows)
            out[j, 18] = np.log1p(he_tr - _lb(ph, ha, he_tr, q_tl[qi, 2] << 10)); out[j, 19] = np.log1p(he_tr - _lb(ph, ha, he_tr, q_tl[qi, 1] << 10))
            out[j, 20] = np.log1p(he_tr - _lb(ph, ha, he_tr, q_tl[qi, 0] << 10))
            if nh > 0:
                for k in range(8): gcnt[k] = 0.0
                for k in range(6): ecnt[k] = 0.0
                n = 0; i = he - 1; lim = max(ha, he - LW)
                while i >= lim:
                    ent = np.int64(ph[i]); i -= 1; r = ent >> 10
                    if uf != 0 and s_uid[r] == uf: continue
                    code = dh_meta[dh_start[r] + ((ent >> 2) & 255)]
                    gcnt[etg[code // 6 + 1]] += 1; ecnt[code % 6] += 1; n += 1
                if n > 0:
                    for k in range(8): out[j, 21 + k] = gcnt[k] / n
                    for k in range(5): out[j, 29 + k] = ecnt[k + 1] / n
                    out[j, 34] = 1.0 - (gcnt[0] + gcnt[7]) / n
            out[j, 35] = np.log((nh + 1.0) / (e_any - a + 1.0))
            # ---- user past
            out[j, 36] = np.log1p(np_any); out[j, 37] = np.log1p(dt_any) if np_any > 0 else np.nan
            out[j, 38] = np.log1p(nf_tr); out[j, 39] = np.log1p(imp); out[j, 40] = np.log1p(clk); out[j, 41] = (clk + 20 * P0) / (imp + 20.0)
            c = q_cat[j]
            out[j, 42] = np.log1p(cat_imp[c]); out[j, 43] = np.log1p(cat_clk[c]); out[j, 44] = (cat_clk[c] + 10 * P0) / (cat_imp[c] + 10.0)
            out[j, 45] = it_cnt[jj]
            if it_cnt[jj] > 0: out[j, 46] = np.log1p((t - it_last[jj]) / 3600.0); out[j, 47] = it_flag[jj]
            out[j, 48] = 1.0 if uf != 0 else 0.0
            # ---- time features
            nca = e_any - a
            otm[j, 0] = np.log1p(nca)                # [1], [2]: appearances in the sparse post-train (val/test) stream in the last 1d / 3d before t_F
            otm[j, 1] = np.log1p(e_any - _lb(pc, e_tr, e_any, q_th[qi, 0] << 2)); otm[j, 2] = np.log1p(e_any - _lb(pc, e_tr, e_any, q_th[qi, 1] << 2))
            age_c = -1.0; age_h = -1.0
            if nca > 0:
                tf = s_ts[np.int64(pc[a]) >> 2]; tl = s_ts[np.int64(pc[e_any - 1]) >> 2]; age_c = (t - tf) / 86400.0
                otm[j, 3] = age_c; otm[j, 4] = np.log1p((t - tl) / 3600.0); otm[j, 5] = (tl - tf) / 86400.0
                otm[j, 10] = np.log1p(nca / (age_c + 0.25))
            if nh > 0:
                tf = s_ts[np.int64(ph[ha]) >> 10]; tl = s_ts[np.int64(ph[he - 1]) >> 10]; age_h = (t - tf) / 86400.0
                otm[j, 6] = age_h; otm[j, 7] = np.log1p((t - tl) / 3600.0); otm[j, 8] = (tl - tf) / 86400.0
                otm[j, 11] = np.log1p(nh / (age_h + 0.25))
            if nca > 0 or nh > 0: otm[j, 9] = max(age_c, age_h)
            otm[j, 12] = np.log1p(e_any - e_tr); otm[j, 13] = np.log1p(he - he_tr)


def limit_ws(gb):
    """hard cap on the working set (mapped index pages are trimmed to the standby list instead of squeezing other jobs)"""
    try:
        import ctypes, ctypes.wintypes as wt
        k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = wt.HANDLE
        k.SetProcessWorkingSetSizeEx.argtypes = [wt.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wt.DWORD]
        ok = k.SetProcessWorkingSetSizeEx(k.GetCurrentProcess(), 64 << 20, int(gb * 2**30), 0x4 | 0x2)  # HARDWS_MAX_ENABLE | HARDWS_MIN_DISABLE
        log("working-set hard cap", gb, "GB:", "ok" if ok else "failed")
    except Exception as ex:
        log("working-set cap n/a", ex)


def out_dir(out, split, lag_days):
    d = f"{ROOT}/{out + '/' if out else ''}{split}{'_lag%g' % lag_days if (split == 'train' and lag_days > 0) else ''}"
    os.makedirs(d, exist_ok=True); return d


class Writer:
    """float16 output.  full: [all candidate rows of the split, nf] (+ {block}_feeds.npy = computed feeds);
    compact: only the rows of the selected feeds, in cache order (row mask = np.repeat(feeds_mask, M))"""

    def __init__(self, d, block, names, S, sel, args):
        self.S = S; self.sel = sel; self.p = f"{d}/{block}"; self.compact = bool(args.compact); nf = len(names)
        self._w = 0
        json.dump(list(names), open(self.p + "_names.json", "w"))
        json.dump(dict(compact=self.compact, idx=args.idx, train_lag_days=args.train_lag_days, LH=args.LH, LC=args.LC, LS=args.LS, W=args.W,
                       max_occ=args.max_occ, LW=args.LW, LF=args.LF), open(self.p + "_meta.json", "w"))
        if self.compact:
            self.coff = np.zeros(S.n + 1, np.int64); np.cumsum(S.M * sel, out=self.coff[1:])
            self.mm = omm(self.p + ".npy", np.float16, (int(self.coff[-1]), nf)); self.done = sel.copy()
        elif os.path.exists(self.p + ".npy") and os.path.exists(self.p + "_feeds.npy"):
            self.mm = np.load(self.p + ".npy", mmap_mode="r+"); assert self.mm.shape == (int(S.c_off[-1]), nf), self.mm.shape
            self.done = np.load(self.p + "_feeds.npy")
        else:
            self.mm = omm(self.p + ".npy", np.float16, (int(S.c_off[-1]), nf)); self.done = np.zeros(S.n, bool)

    def put(self, fa, fb, buf):
        rs = np.repeat(self.sel[fa:fb], self.S.M[fa:fb])
        if self.compact: self.mm[self.coff[fa]:self.coff[fb]] = buf[rs].astype(np.float16)
        else:
            self.mm[int(self.S.c_off[fa]):int(self.S.c_off[fb])][rs] = buf[rs].astype(np.float16); self.done[fa:fb] |= self.sel[fa:fb]
        self._w += buf.size * 2
        if self._w > 300e6: self.mm.flush(); self._w = 0     # keep dirty mapped pages from piling up in RAM

    def close(self):
        self.mm.flush(); np.save(self.p + "_feeds.npy", self.done)


def read_feeds(d, block, S, feeds):
    """rows of the given feeds (sorted feed indices) from a full or compact block file"""
    mm = np.load(f"{d}/{block}.npy", mmap_mode="r"); done = np.load(f"{d}/{block}_feeds.npy")
    mp = f"{d}/{block}_meta.json"; compact = os.path.exists(mp) and json.load(open(mp)).get("compact", False)
    assert done[feeds].all()
    if compact:
        off = np.zeros(S.n + 1, np.int64); np.cumsum(S.M * done, out=off[1:])
    else: off = S.c_off
    if len(feeds) == S.n and not compact: return np.asarray(mm)
    return np.concatenate([np.asarray(mm[off[f]:off[f + 1]]) for f in feeds]) if len(feeds) else np.zeros((0, mm.shape[1]), np.float16)


def feed_selection(S, args):
    sel = np.zeros(S.n, bool)
    if (S.name != "train" and not args.feeds and not args.days) or args.all: sel[:] = True
    if args.feeds: sel[np.load(args.feeds)] = True
    if args.days:
        ts = np.asarray(S.col("ts")).astype(np.int64); day = (ts + 3 * 3600) // DAY - TRAIN_DAY0
        for dd in args.days.split(","): sel |= day == int(dd)
    return sel


def run_block(block, args):
    I = Index(args.idx); S = Split(args.split); lag = int(args.train_lag_days * DAY) if S.name == "train" else 0
    ts = np.asarray(S.col("ts")).astype(np.int64); uid = np.asarray(S.col("user_id")).astype(np.int64)
    s_ts = np.asarray(I.s_ts); thr = np.searchsorted(s_ts, ts - lag, "left").astype(np.int64)
    sel = feed_selection(S, args); d = out_dir(args.out, S.name, args.train_lag_days)
    c_item = S.col("c_item"); CH = args.chunk
    log(block, S.name, "feeds", int(sel.sum()), "rows", int(S.M[sel].sum()), "lag", lag, "->", d)
    need = {"uk": ("ph", "ph_off", "pk", "pk_off", "ps", "ps_off", "s_uemb"), "oc": ("ph", "ph_off", "dh_item", "dh_meta"),
            "fs": ("pc", "pc_off", "pk", "pk_off", "ps", "ps_off", "ph", "ph_off", "dh_meta")}[block]
    prime(*[f"{I.d}/{k}.npy" for k in need]); log("index primed")
    if block == "uk":
        wr = Writer(d, "uk_c", UK_NAMES, S, sel, args); uemb = S.col("user_emb")
        s_uid = np.asarray(I.s_uid).astype(np.int64); s_inorm = np.asarray(I.s_inorm)
        for fa in range(0, S.n, CH):
            fb = min(S.n, fa + CH)
            if not sel[fa:fb].any(): continue
            r0, r1 = int(S.c_off[fa]), int(S.c_off[fb]); buf = np.zeros((r1 - r0, NUK), np.float32)
            uk_kernel(sel[fa:fb], S.c_off[fa:fb + 1] - r0, np.asarray(c_item[r0:r1]), thr[fa:fb], uid[fa:fb], np.asarray(uemb[fa:fb]),
                      I.ph_off, I.ph, I.pk_off, I.pk, I.ps_off, I.ps, s_uid, I.s_uemb, s_inorm, args.LH, args.LC, args.LS, buf)
            wr.put(fa, fb, buf); log("  uk", S.name, fb, "/", S.n)
        wr.close()
    elif block == "oc":
        wr = Writer(d, "oc_c", OC_NAMES, S, sel, args); h_item = S.col("h_item"); h_et = S.col("h_et")
        s_uid = np.asarray(I.s_uid).astype(np.int64)
        dh_start = np.asarray(I.dh_start); dh_bend = np.asarray(I.dh_bend); nxt = np.asarray(I.nxt)
        for fa in range(0, S.n, CH):
            fb = min(S.n, fa + CH)
            if not sel[fa:fb].any(): continue
            r0, r1 = int(S.c_off[fa]), int(S.c_off[fb]); h0, h1 = int(S.h_off[fa]), int(S.h_off[fb]); buf = np.zeros((r1 - r0, NOC), np.float32)
            oc_kernel(sel[fa:fb], S.c_off[fa:fb + 1] - r0, np.asarray(c_item[r0:r1]), thr[fa:fb], uid[fa:fb], S.h_off[fa:fb + 1] - h0,
                      np.asarray(h_item[h0:h1]), np.asarray(h_et[h0:h1]), I.ph_off, I.ph, I.dh_item, I.dh_meta, dh_start, dh_bend, nxt, s_uid, args.W, args.max_occ, buf)
            wr.put(fa, fb, buf); log("  oc", S.name, fb, "/", S.n)
        wr.close()
    elif block == "fs":
        wr = Writer(d, "fs_c", FS_NAMES, S, sel, args); wt = Writer(d, "tm_c", TM_NAMES, S, sel, args); c_cat = S.col("c_cat")
        nf = np.load(f"{STATIC}/g_nf.npy"); n_gf_train = int(nf[0]); s_gf = np.asarray(I.s_gf); ns_train = int((s_gf < n_gf_train).sum())
        assert ns_train == 0 or (s_gf[:ns_train] < n_gf_train).all()
        t_end = int(s_ts[ns_train - 1]) if ns_train else -(1 << 40)
        t_ref = ts - lag; t_lab = np.minimum(t_ref, t_end + 1); thr_tr = np.minimum(thr, ns_train)
        tl = np.stack([np.searchsorted(s_ts, t_lab - w * DAY, "left") for w in (1, 3, 7)], 1).astype(np.int64)
        th = np.stack([np.searchsorted(s_ts, t_ref - w * DAY, "left") for w in (1, 3, 7)], 1).astype(np.int64)
        stale = ((ts - t_lab) / DAY).astype(np.float32)
        grp_uid = np.asarray(I.grp_uid).astype(np.int64); n0 = int((grp_uid == 0).sum()); gu = grp_uid[n0:]
        p = np.searchsorted(gu, uid); okg = (uid != 0) & (p < len(gu)); okg[okg] = gu[p[okg]] == uid[okg]; q_grp = np.where(okg, p + n0, -1).astype(np.int64)
        s_uid = np.asarray(I.s_uid).astype(np.int64); dh_start = np.asarray(I.dh_start); grp_off = np.asarray(I.grp_off); grp_rank = np.asarray(I.grp_rank)
        CA_off = np.load(f"{STATIC}/CA_off.npy"); ca_item = ld(f"{STATIC}/ca_item.npy"); ca_cat = ld(f"{STATIC}/ca_cat.npy"); ca_flag = ld(f"{STATIC}/ca_flag.npy")
        for fa in range(0, S.n, CH):
            fb = min(S.n, fa + CH)
            if not sel[fa:fb].any(): continue
            r0, r1 = int(S.c_off[fa]), int(S.c_off[fb]); buf = np.zeros((r1 - r0, NFS), np.float32); bt = np.zeros((r1 - r0, NTM), np.float32)
            fs_kernel(sel[fa:fb], S.c_off[fa:fb + 1] - r0, np.asarray(c_item[r0:r1]), np.asarray(c_cat[r0:r1]), ts[fa:fb], thr[fa:fb], thr_tr[fa:fb],
                      tl[fa:fb], th[fa:fb], stale[fa:fb], uid[fa:fb], q_grp[fa:fb], I.pc_off, I.pc, I.pk_off, I.pk, I.ps_off, I.ps, I.ph_off, I.ph,
                      dh_start, I.dh_meta, s_ts, s_uid, s_gf, grp_off, grp_rank, CA_off, ca_item, ca_cat, ca_flag, n_gf_train, ns_train, args.LW, args.LF, buf, bt)
            wr.put(fa, fb, buf); wt.put(fa, fb, bt); log("  fs", S.name, fb, "/", S.n)
        wr.close(); wt.close()
    log(block, S.name, "done")


# ----------------------------------------------------------------------------------------------------------------------
# evaluation / leak test
# ----------------------------------------------------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def _ndcg(target, score, tie, off):
    """mean NDCG over feeds; NaN scores go last; ties broken by a fixed random key (so 'no signal' = random order)"""
    n = len(off) - 1; res = np.zeros(n)
    for i in prange(n):
        a = off[i]; b = off[i + 1]; m = b - a
        s = np.empty(m); k = 0
        for j in range(a, b):
            v = score[j]
            s[j - a] = v if not np.isnan(v) else -1e30
            k += target[j]
        if k == 0: res[i] = 1.0; continue
        key = np.empty(m)
        o = np.argsort(tie[a:b])           # random order first, then stable sort by score desc
        ss = -s[o]; o2 = np.argsort(ss, kind="mergesort")
        dcg = 0.0; idcg = 0.0
        for p in range(m):
            if target[a + o[o2[p]]] == 1: dcg += 1.0 / np.log2(p + 2.0)
        for p in range(k): idcg += 1.0 / np.log2(p + 2.0)
        res[i] = dcg / idcg
    return res.mean()


def evaluate(args):
    V = Split("val"); tgt = np.asarray(V.col("c_target")); tie = np.random.default_rng(0).random(len(tgt))
    print(f"random order: {_ndcg(tgt, np.zeros(len(tgt)), tie, V.c_off):.4f}")
    pre = f"{ROOT}/{args.out + '/' if args.out else ''}"; trn = "train" + (("_lag%g" % args.train_lag_days) if args.train_lag_days > 0 else "")
    R = Split("train"); rts = np.asarray(R.col("ts")).astype(np.int64); rday = (rts + 3 * 3600) // DAY - TRAIN_DAY0
    for b in args.blocks.split(","):
        if not os.path.exists(f"{pre}val/{b}.npy"): continue
        names = json.load(open(f"{pre}val/{b}_names.json")); X = {"val": np.load(f"{pre}val/{b}.npy", mmap_mode="r")}
        if os.path.exists(f"{pre}test/{b}.npy"): X["test"] = np.load(f"{pre}test/{b}.npy", mmap_mode="r")
        if os.path.exists(f"{pre}{trn}/{b}.npy"):
            done = np.load(f"{pre}{trn}/{b}_feeds.npy"); rng = np.random.default_rng(1)
            for tag, m in (("tr_d0-3", done & (rday <= 3)), ("tr_d4-8", done & (rday >= 4) & (rday <= 8)), ("tr_d11-13", done & (rday >= 11) & (rday <= 13))):
                f = np.flatnonzero(m)
                if len(f): X[tag] = read_feeds(f"{pre}{trn}", b, R, np.sort(rng.choice(f, min(6000, len(f)), replace=False)))
        print(f"\n== {b} ==   NDCG(+x) NDCG(-x) | share of rows finite & non-zero: " + " ".join(f"{k:>9s}" for k in X))
        for i, nm in enumerate(names):
            x = np.asarray(X["val"][:, i]).astype(np.float64); cov = []
            for k, a in X.items():
                c = np.asarray(a[:, i]).astype(np.float32); cov.append(f"{(np.isfinite(c) & (c != 0)).mean():9.3f}")
            print(f"{nm:16s} {_ndcg(tgt, x, tie, V.c_off):.4f}  {_ndcg(tgt, -x, tie, V.c_off):.4f} | " + " ".join(cov))


def evaluate_train(args):
    """staleness check on TRAIN feeds of one day: single-feature NDCG (train targets) at lag 0 vs --train_lag_days X on the same feeds"""
    R = Split("train"); rts = np.asarray(R.col("ts")).astype(np.int64); rday = (rts + 3 * 3600) // DAY - TRAIN_DAY0
    d0 = out_dir(args.out, "train", 0); dl = out_dir(args.out, "train", args.train_lag_days); rng = np.random.default_rng(2)
    for b in args.blocks.split(","):
        if not (os.path.exists(f"{d0}/{b}.npy") and os.path.exists(f"{dl}/{b}.npy")): continue
        f = np.flatnonzero(np.load(f"{d0}/{b}_feeds.npy") & np.load(f"{dl}/{b}_feeds.npy") & (rday == args.day))
        f = np.sort(rng.choice(f, min(args.nfeeds, len(f)), replace=False)); names = json.load(open(f"{d0}/{b}_names.json"))
        A = read_feeds(d0, b, R, f); B = read_feeds(dl, b, R, f)
        tgt = np.concatenate([np.asarray(R.col("c_target")[R.c_off[i]:R.c_off[i + 1]]) for i in f])
        off = np.zeros(len(f) + 1, np.int64); np.cumsum(R.M[f], out=off[1:]); tie = rng.random(len(tgt))
        print(f"\n== {b} == train day {args.day}, {len(f)} feeds, random order {_ndcg(tgt, np.zeros(len(tgt)), tie, off):.4f}")
        print(f"{'feature':16s} lag0:+x     -x   cover | lag{args.train_lag_days:g}:+x     -x   cover")
        for i, nm in enumerate(names):
            r = []
            for X in (A, B):
                x = np.asarray(X[:, i]).astype(np.float64); c = np.asarray(X[:, i]).astype(np.float32)
                r.append(f"{_ndcg(tgt, x, tie, off):.4f} {_ndcg(tgt, -x, tie, off):.4f} {(np.isfinite(c) & (c != 0)).mean():6.3f}")
            print(f"{nm:16s} " + " | ".join(r))


def compare(args):
    """leak test: features of the same feeds computed from two different streams must be bit-identical"""
    S = Split(args.split); ts = np.asarray(S.col("ts")).astype(np.int64)
    da = out_dir(args.a, S.name, args.train_lag_days); db = out_dir(args.b, S.name, args.train_lag_days)
    for b in args.blocks.split(","):
        if not (os.path.exists(f"{da}/{b}.npy") and os.path.exists(f"{db}/{b}.npy")): print(b, "missing"); continue
        both = np.load(f"{da}/{b}_feeds.npy") & np.load(f"{db}/{b}_feeds.npy")
        for tag, m in (("feeds before until_ts (must match)", both & (ts < args.until_ts)), ("later feeds (expected to differ)", both & (ts >= args.until_ts))):
            f = np.flatnonzero(m); ncell = 0; nd = 0; nrd = 0; nrow = 0
            for a0 in range(0, len(f), 20000):
                A = read_feeds(da, b, S, f[a0:a0 + 20000]).view(np.uint16); B = read_feeds(db, b, S, f[a0:a0 + 20000]).view(np.uint16)
                neq = A != B; ncell += neq.size; nd += int(neq.sum()); nrd += int(neq.any(1).sum()); nrow += len(A)
            if len(f): print(f"{S.name} {b}: {tag}: feeds {len(f)}, rows {nrow}, differing cells {nd} of {ncell}, rows with any diff {nrd}"
                             + (f" -> {'BIT-IDENTICAL' if nd == 0 else 'DIFFERENT'}" if tag.startswith("feeds") else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--idx", default="full"); ap.add_argument("--out", default="")
    ap.add_argument("--splits", default="train,val,test"); ap.add_argument("--from_ts", type=int, default=0); ap.add_argument("--end_ts", type=int, default=1 << 40)
    ap.add_argument("--gap_from", type=int, default=0); ap.add_argument("--gap_to", type=int, default=0)
    ap.add_argument("--split", default="val"); ap.add_argument("--train_lag_days", type=float, default=0.0)
    ap.add_argument("--feeds", default=""); ap.add_argument("--days", default=""); ap.add_argument("--all", action="store_true")
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--LH", type=int, default=64); ap.add_argument("--LC", type=int, default=32); ap.add_argument("--LS", type=int, default=48)
    ap.add_argument("--blocks", default="uk_c,oc_c,fs_c,tm_c"); ap.add_argument("--a", default=""); ap.add_argument("--b", default=""); ap.add_argument("--until_ts", type=int, default=1 << 40); ap.add_argument("--compact", action="store_true")
    ap.add_argument("--day", type=int, default=13); ap.add_argument("--nfeeds", type=int, default=15000)
    ap.add_argument("--W", type=int, default=256); ap.add_argument("--max_occ", type=int, default=1000)
    ap.add_argument("--LW", type=int, default=128); ap.add_argument("--LF", type=int, default=50); ap.add_argument("--max_ws_gb", type=float, default=6.5)
    args = ap.parse_args()
    numba.set_num_threads(min(int(os.environ.get("CAUSAL_THREADS", 8)), numba.config.NUMBA_NUM_THREADS)); numba.set_parallel_chunksize(4)
    if args.max_ws_gb > 0: limit_ws(args.max_ws_gb)
    if args.cmd == "static": build_static()
    elif args.cmd == "prep": build_index(args.idx, args.splits.split(","), args.from_ts, args.end_ts, args.gap_from, args.gap_to)
    elif args.cmd in ("uk", "oc", "fs"): run_block(args.cmd, args)
    elif args.cmd == "eval": evaluate(args)
    elif args.cmd == "evaltrain": evaluate_train(args)
    elif args.cmd == "cmp": compare(args)
    log("peak RSS GB:", peak_rss())
