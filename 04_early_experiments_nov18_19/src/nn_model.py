"""Listwise ranker: candidates cross-attend to user history, self-attend to each other."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

NEG = -2.0
ETG = torch.tensor([0, 0, 1, 2, 3, 4, 4, 5, 6, 6, 7])
N_SIM = 27


def sim_features(Cn, Hn, c_ok, h_ok, cc, hc, et, U, Craw_norm):
    """Hand-crafted similarity features computed on GPU. Cn [B,M,D], Hn [B,H,D] normalized."""
    B, M, _ = Cn.shape; H = Hn.shape[1]
    sim = torch.einsum("bmd,bhd->bmh", Cn, Hn)
    hk = h_ok[:, None, :]

    def mx(mask):
        v = sim.masked_fill(~mask, NEG).max(-1).values
        return torch.where(v <= NEG + 0.5, torch.full_like(v, -1.0), v)

    Hc = h_ok.sum(1).float().clamp(min=1)[:, None]
    f = [mx(hk), (sim * hk).sum(-1) / Hc]
    k = min(10, H); top = sim.masked_fill(~hk, NEG).topk(k, dim=-1).values.clamp(min=0)
    f += [top[..., :min(3, k)].mean(-1), top.mean(-1)]
    for L in (5, 20):
        mk = h_ok.clone(); mk[:, L:] = False; f.append(mx(mk[:, None, :]))
    w = torch.exp(-torch.arange(H, device=sim.device).float() / 20.0)[None, :] * h_ok
    f.append((sim * w[:, None, :]).sum(-1) / w.sum(-1).clamp(min=1e-6)[:, None])
    g = ETG.to(et.device)[et.clamp(max=10)]
    for e in range(8):
        f.append(mx((h_ok & (g == e))[:, None, :]))
    same = (cc[:, :, None] == hc[:, None, :]) & hk
    sc = same.sum(-1).float()
    f += [torch.log1p(sc) / 5.5, sc / Hc, torch.log1p(same[:, :, :20].sum(-1).float()) / 3.0, mx(same)]
    deep = h_ok & (g >= 1) & (g <= 6)
    f += [mx(same & deep[:, None, :]), torch.log1p((same & deep[:, None, :]).sum(-1).float()) / 5.5]
    for th in (0.9, 0.75):
        f.append(torch.log1p(((sim > th) & hk).sum(-1).float()) / 5.5)
    Un = F.normalize(U, dim=-1)
    f += [torch.einsum("bmd,bd->bm", Cn, Un), Craw_norm / 300.0]
    # in-feed context of the main sims
    cm = c_ok.float(); n = cm.sum(1, keepdim=True).clamp(min=1)
    for v in (f[0], f[-2]):
        mu = (v * cm).sum(1, keepdim=True) / n; sd = (((v - mu) ** 2 * cm).sum(1, keepdim=True) / n).sqrt()
        f.append((v - mu) / (sd + 1e-3))
    out = torch.stack(f, dim=-1)
    return out, sim


class CandLayer(nn.Module):
    def __init__(self, d, heads, drop, ff=2):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d); self.n3 = nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.self_ = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ff * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mem, cpad, mpad):
        h = self.n1(x); x = x + self.drop(self.cross(h, mem, mem, key_padding_mask=mpad, need_weights=False)[0])
        h = self.n2(x); x = x + self.drop(self.self_(h, h, h, key_padding_mask=cpad, need_weights=False)[0])
        return x + self.drop(self.ff(self.n3(x)))


class Ranker(nn.Module):
    def __init__(self, d=160, heads=4, hist_layers=1, cand_layers=3, drop=0.1, n_extra=0, id_dim=0):
        super().__init__()
        self.d = d
        self.item_proj = nn.Linear(128, d); self.user_proj = nn.Linear(128, d)
        self.cat_emb = nn.Embedding(64, d); self.et_emb = nn.Embedding(16, d); self.es_emb = nn.Embedding(32, d)
        self.hpos_emb = nn.Embedding(257, d)
        self.num = nn.Sequential(nn.Linear(5 + N_SIM + n_extra, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.fbins = nn.Parameter(torch.linspace(0, 1, 32), requires_grad=False)
        self.f_emb = nn.Linear(5 * 32, d)
        self.ctx = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.hist = nn.TransformerEncoder(enc, hist_layers, enable_nested_tensor=False) if hist_layers else None
        self.layers = nn.ModuleList([CandLayer(d, heads, drop) for _ in range(cand_layers)])
        self.norm_c = nn.LayerNorm(d); self.norm_h = nn.LayerNorm(d); self.norm_o = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.aux = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        self.id_proj = nn.Linear(id_dim + 1, d) if id_dim > 0 else None
        self.pos_bias = nn.Embedding(301, 1); self.last_bias = nn.Embedding(2, 1)
        nn.init.zeros_(self.pos_bias.weight); nn.init.zeros_(self.last_bias.weight)
        if self.id_proj is not None:
            nn.init.zeros_(self.id_proj.weight); nn.init.zeros_(self.id_proj.bias)

    def forward(self, b, use_bias=False, return_aux=False):
        Cv, Hv, U = b["C"], b["H"], b["U"]            # float raw embeddings
        c_ok, h_ok, cm, hm = b["c_ok"], b["h_ok"], b["cm"], b["hm"]
        cn = Cv.norm(dim=-1)
        Cn = Cv / cn.clamp(min=1e-6)[..., None]; Hn = F.normalize(Hv, dim=-1); Un = F.normalize(U, dim=-1)
        with torch.no_grad():
            sf, _ = sim_features(Cn, Hn, c_ok, h_ok, b["cc"], b["hc"], b["et"], U, cn)
        f = b["f"]                                       # [B,M,5]
        fb = torch.exp(-((f[..., None] - self.fbins) * 16) ** 2).flatten(-2)
        num_in = torch.cat([f, sf] + ([b["x"]] if "x" in b else []), dim=-1)
        x = self.item_proj(Cn) + self.cat_emb(b["cc"]) + self.num(num_in) + self.f_emb(fb)
        if self.id_proj is not None:
            x = x + self.id_proj(torch.cat([b["Ci"], b["ci_ok"][..., None].float()], dim=-1))
        x = self.norm_c(x)
        B, H = hm.shape
        hpos = torch.arange(H, device=hm.device)[None, :].expand(B, H)
        h = self.item_proj(Hn) + self.cat_emb(b["hc"]) + self.et_emb(b["et"]) + self.es_emb(b["es"]) + self.hpos_emb(hpos)
        if self.id_proj is not None:
            h = h + self.id_proj(torch.cat([b["Hi"], b["hi_ok"][..., None].float()], dim=-1))
        ctx = torch.stack([torch.log1p(cm.sum(1).float()) / 5.7, torch.log1p(hm.sum(1).float()) / 5.5, b["hour"] / 24.0], dim=-1)
        u = self.user_proj(Un) + self.ctx(ctx)
        mem = self.norm_h(torch.cat([u[:, None, :], h], dim=1))
        mpad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=hm.device), ~hm], dim=1)
        if self.hist is not None:
            mem = self.hist(mem, src_key_padding_mask=mpad)
        cpad = ~cm
        for layer in self.layers:
            x = layer(x, mem, cpad, mpad)
        xo = self.norm_o(x)
        s = self.out(xo).squeeze(-1)
        if use_bias:
            s = s + self.pos_bias(b["pos"]).squeeze(-1) + self.last_bias(b["last"]).squeeze(-1)
        if return_aux:
            return s, self.aux(xo)
        return s


def list_loss(s, y, cm):
    """Listwise softmax CE averaged over positives of each feed, then over feeds."""
    s = s.float().masked_fill(~cm, -1e4)
    lp = F.log_softmax(s, dim=1)
    npos = y.sum(1).clamp(min=1)
    return (-(lp * y).sum(1) / npos).mean()


def ndcg_batch(s, y, cm):
    """Per-feed NDCG (ties negligible for float scores)."""
    s = s.float().masked_fill(~cm, -1e9)
    order = s.argsort(dim=1, descending=True)
    ys = y.gather(1, order)
    disc = 1.0 / torch.log2(torch.arange(s.shape[1], device=s.device).float() + 2)
    dcg = (ys * disc).sum(1)
    k = y.sum(1).long()
    cd = torch.cat([torch.zeros(1, device=s.device), disc.cumsum(0)])
    return dcg / cd[k].clamp(min=1e-9)


def aux_pos_loss(r, pos, cm, taus=(5.0, 30.0)):
    """ListNet towards the production ranking: target distribution ~ exp(-rank/tau) for each head."""
    big = torch.where(cm, pos.float(), torch.full_like(pos, 10000, dtype=torch.float))
    rank = big.argsort(dim=1).argsort(dim=1).float()            # dense rank within feed (pos may have gaps)
    loss = 0
    for k, tau in enumerate(taus):
        tgt = torch.softmax((-rank / tau).masked_fill(~cm, -1e4), dim=1)
        lp = F.log_softmax(r[..., k].float().masked_fill(~cm, -1e4), dim=1)
        loss = loss - (tgt * lp).sum(1).mean()
    return loss / len(taus)


N_ID_SIM = 9


def id_sim_features(Ci, Hi, ci_ok, hi_ok, cm):
    """Similarity features in the item2vec (ID / collaborative) space. Ci, Hi are L2-normalized (zero when missing)."""
    sim = torch.einsum("bmd,bhd->bmh", Ci, Hi); hk = hi_ok[:, None, :]
    H = Hi.shape[1]

    def mx(mask):
        v = sim.masked_fill(~mask, NEG).max(-1).values
        return torch.where((v <= NEG + 0.5) | ~ci_ok, torch.full_like(v, -1.0), v)

    Hc = hi_ok.sum(1).float().clamp(min=1)[:, None]
    f = [mx(hk), (sim * hk).sum(-1) / Hc]
    k = min(3, H); f.append(sim.masked_fill(~hk, NEG).topk(k, dim=-1).values.clamp(min=0).mean(-1))
    for L in (5, 20):
        mk = hi_ok.clone(); mk[:, L:] = False; f.append(mx(mk[:, None, :]))
    w = torch.exp(-torch.arange(H, device=sim.device).float() / 20.0)[None, :] * hi_ok
    f.append((sim * w[:, None, :]).sum(-1) / w.sum(-1).clamp(min=1e-6)[:, None])
    f.append((torch.log1p(hi_ok.sum(1).float()) / 5.5)[:, None].expand_as(f[0]))
    f.append(ci_ok.float())
    c = cm.float(); n = c.sum(1, keepdim=True).clamp(min=1); v = f[0]
    mu = (v * c).sum(1, keepdim=True) / n; sd = (((v - mu) ** 2 * c).sum(1, keepdim=True) / n).sqrt()
    f.append((v - mu) / (sd + 1e-3))
    return torch.stack(f, dim=-1)
