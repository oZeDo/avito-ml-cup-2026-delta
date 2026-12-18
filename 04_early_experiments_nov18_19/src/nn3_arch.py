"""v3 architecture blocks on top of the v2 ranker: richer similarity features (recency / event-source aware),
in-feed + in-category order statistics, DIN-style target attention, DCNv2 head. Every block is switchable."""
import torch, torch.nn as nn, torch.nn.functional as F
from nn_model import sim_features, N_SIM, CandLayer, NEG

N_SIMX = 10
N_F2X = 12; N_F2 = N_F2X * 6 + 2


def sim_extra(sim, h_ok, es):
    """Extra similarity features: max over the last 1/3/10 events, max per event source 0..4, recency of the best match."""
    H = sim.shape[2]; hp = torch.arange(H, device=sim.device)[None, :]

    def mx(mask):
        v = sim.masked_fill(~mask[:, None, :], NEG).max(-1).values
        return torch.where(v <= NEG + 0.5, torch.full_like(v, -1.0), v)

    f = [mx(h_ok & (hp < L)) for L in (1, 3, 10)] + [mx(h_ok & (es == k)) for k in range(5)]
    sm = sim.masked_fill(~h_ok[:, None, :], NEG); best = sm.argmax(-1).float()
    f.append(torch.log1p(best) / 5.5)
    f.append((sm.topk(min(2, H), dim=-1).values.clamp(min=-1)[..., -1]))          # second best match
    return torch.stack(f, dim=-1)


N_LM = 26


def sim_feats_lm(sim, Cf, Uf, h_ok, et, es):
    """Similarity features in a LEARNED metric, differentiable (no square roots or divisions that can give NaN gradients):
    max / mean / top-3 / top-10 / recency-weighted similarity to the history, max over the last 1 / 3 / 5 / 10 / 20 events,
    max per event group (8) and per event source 0..4, second best match, cosine to the user vector."""
    H = sim.shape[2]; hk = h_ok[:, None, :]; hp = torch.arange(H, device=sim.device)[None, :]

    def mx(mask):
        v = sim.masked_fill(~mask, NEG).max(-1).values
        return torch.where(v <= NEG + 0.5, torch.full_like(v, -1.0), v)

    Hc = h_ok.sum(1).float().clamp(min=1)[:, None]
    f = [mx(hk), (sim * hk).sum(-1) / Hc]
    k = min(10, H); top = sim.masked_fill(~hk, NEG).topk(k, dim=-1).values.clamp(min=-1)
    f += [top[..., :min(3, k)].mean(-1), top.mean(-1), top[..., min(1, k - 1)]]
    w = torch.exp(-torch.arange(H, device=sim.device).float() / 20.0)[None, :] * h_ok
    f.append((sim * w[:, None, :]).sum(-1) / w.sum(-1).clamp(min=1e-6)[:, None])
    f += [mx((h_ok & (hp < L))[:, None, :]) for L in (1, 3, 5, 10, 20)]
    from nn_model import ETG
    g = ETG.to(et.device)[et.clamp(max=10)]
    f += [mx((h_ok & (g == e))[:, None, :]) for e in range(8)]
    f += [mx((h_ok & (es == q))[:, None, :]) for q in range(5)]
    f += [torch.einsum("bmd,bd->bm", Cf, Uf), torch.einsum("bmd,bd->bm", Cf, Uf) * 0.0 + (h_ok.sum(1).float()[:, None] > 0).float()]
    return torch.stack(f, dim=-1)


class FeedStats(nn.Module):
    """Order statistics of K per-candidate features inside the feed and inside (feed, category):
    percentile rank, gap to the leader, gap to the runner-up, variance-smoothed z, gap to the category mean, rank in category."""

    def __init__(self, k=N_F2X):
        super().__init__()
        self.register_buffer("gvar", torch.ones(k)); self.register_buffer("inited", torch.zeros(()))

    @torch.no_grad()
    def forward(self, X, cm, cc):
        X = X.float(); B, M, K = X.shape; c = cm.float(); n = c.sum(1).clamp(min=1)[:, None, None]
        c3 = c[..., None]
        mean = (X * c3).sum(1, keepdim=True) / n; var = (((X - mean) ** 2) * c3).sum(1, keepdim=True) / n
        if self.training:
            bv = var.mean(0).flatten()
            if self.inited.item() == 0: self.gvar.copy_(bv); self.inited.fill_(1.0)
            else: self.gvar.lerp_(bv, 0.01)
        zs = (X - mean) / torch.sqrt(((n - 1) * var + 10.0 * self.gvar) / (n + 9.0) + 1e-8)
        top = X.masked_fill(~cm[..., None], -1e4).topk(min(2, M), dim=1).values
        d1 = X - top[:, :1]; d2 = X - top[:, -1:]
        lt = X[:, None, :, :] < X[:, :, None, :]                                  # [B, i, j, K]: x_j < x_i
        same = (cc[:, :, None] == cc[:, None, :]) & cm[:, None, :]                # [B, i, j]
        r_all = ((lt & cm[:, None, :, None]).sum(2).float() + 0.5) / n
        ncat = same.sum(2).float().clamp(min=1)[..., None]
        r_cat = ((lt & same[..., None]).sum(2).float() + 0.5) / ncat
        cmean = torch.einsum("bij,bjk->bik", same.float(), X) / ncat
        out = torch.cat([r_all, d1, d2, zs, X - cmean, r_cat, ncat / n, torch.log1p(ncat) / 5.7], dim=-1)
        return out * c3


class TargetAttn(nn.Module):
    """DIN-style target attention on raw cosine similarity with (event type, event source, same category, recency) biases."""

    def __init__(self, d, nh=8, dv=32):
        super().__init__()
        self.nh = nh; self.dv = dv
        self.w = nn.Parameter(torch.tensor([4.0, 8.0, 16.0, 32.0, 4.0, 8.0, 16.0, 32.0][:nh]))
        self.decay = nn.Parameter(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.5, 2.0][:nh]))
        self.b_et = nn.Embedding(16, nh); self.b_es = nn.Embedding(32, nh); self.b_same = nn.Parameter(torch.zeros(nh))
        nn.init.zeros_(self.b_et.weight); nn.init.zeros_(self.b_es.weight)
        self.hv = nn.Linear(128, nh * dv); self.cv = nn.Linear(128, nh * dv)
        self.out = nn.Sequential(nn.Linear(2 * nh * dv + 2 * nh, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, sim, Cn, Hn, h_ok, et, es, same):
        B, M, H = sim.shape; nh, dv = self.nh, self.dv
        t = torch.log1p(torch.arange(H, device=sim.device).float())
        logit = sim[..., None] * self.w + (self.b_et(et) + self.b_es(es))[:, None] + same[..., None].float() * self.b_same - self.decay * t[None, None, :, None]
        attn = torch.softmax(logit.masked_fill(~h_ok[:, None, :, None], -1e4), dim=2) * h_ok[:, None, :, None]
        ssoft = (attn * sim[..., None]).sum(2)
        pooled = torch.einsum("bmhn,bhnv->bmnv", attn, self.hv(Hn).view(B, H, nh, dv))
        prod = pooled * self.cv(Cn).view(B, M, nh, dv)
        return self.out(torch.cat([pooled.flatten(2), prod.flatten(2), ssoft, prod.sum(-1)], dim=-1))


class DCNHead(nn.Module):
    """Low-rank DCNv2 cross network in parallel with a deep MLP; output layer starts at zero (pure residual to the base score)."""

    def __init__(self, d_in, r=32, layers=3, drop=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.U = nn.ModuleList([nn.Linear(d_in, r, bias=False) for _ in range(layers)]); self.V = nn.ModuleList([nn.Linear(r, d_in) for _ in range(layers)])
        self.deep = nn.Sequential(nn.Linear(d_in, d_in), nn.GELU(), nn.Dropout(drop), nn.Linear(d_in, d_in // 2), nn.GELU())
        self.out = nn.Linear(d_in + d_in // 2, 1); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x0):
        x0 = self.norm(x0); x = x0
        for U, V in zip(self.U, self.V):
            x = x0 * V(U(x)) + x
        return self.out(torch.cat([x, self.deep(x0)], dim=-1)).squeeze(-1)


class RankerV3(nn.Module):
    def __init__(self, d=160, heads=4, hist_layers=1, cand_layers=3, drop=0.1, simx=0, feat2=0, ta=0, dcn=0, norm=0, caus=0, aux_layer=0, aux_n=2, rtok=0, auxp=0,
                 htok=0, ta2=0, ta2_freeze=0, crank=0, cbins=0, cdeep=0, chead=0, ta2k=1, ta2nl=0, ta2f=0):
        super().__init__()
        self.htok = htok; self.ta2 = ta2; self.ta2_freeze = ta2_freeze; self.ta2k = ta2k if ta2 else 0; self.ta2nl = ta2nl; self.ta2f = ta2f if ta2 else 0
        self.crank = crank; self.cbins = cbins; self.chead = chead     # richer encodings of the causal tabular block (all off by default)
        self.aux_layer = aux_layer                             # 0: aux head on the last candidate layer; k: on the output of layer k (1-based)
        self.d = d; self.simx = simx; self.feat2 = feat2; self.ta = ta; self.dcn = dcn; self.use_norm = norm; self.caus = caus
        if caus:                                               # causal tabular features: signed log, global + in-feed standardisation, missing flags
            import numpy as np
            from nn3_data import CAUS_STATS
            st = np.load(CAUS_STATS); assert st.shape == (2, caus)
            self.register_buffer("c_mu", torch.tensor(st[0], dtype=torch.float32)); self.register_buffer("c_sd", torch.tensor(st[1], dtype=torch.float32))
            kin = (4 if crank else 3) * caus                   # crank: + percentile rank of every feature inside the feed
            if cdeep: self.cnum = nn.Sequential(nn.Linear(kin, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, d))
            else: self.cnum = nn.Sequential(nn.Linear(kin, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            nn.init.zeros_(self.cnum[-1].weight); nn.init.zeros_(self.cnum[-1].bias)
            if cbins:                                          # radial-basis expansion of the standardised value and of the in-feed z-score
                self.register_buffer("c_centers", torch.linspace(-3.0, 3.0, cbins)); self.c_gamma = (cbins - 1) / 6.0
                self.c_rbf = nn.Linear(2 * caus * cbins, d); nn.init.zeros_(self.c_rbf.weight); nn.init.zeros_(self.c_rbf.bias)
            if chead:                                          # direct path from the tabular block to the click logit (bypasses the transformer)
                self.c_hw = nn.Sequential(nn.Linear(kin, 256), nn.GELU(), nn.Linear(256, 1)); nn.init.zeros_(self.c_hw[2].weight); nn.init.zeros_(self.c_hw[2].bias)
        self.item_proj = nn.Linear(128, d); self.user_proj = nn.Linear(128, d)
        self.cat_emb = nn.Embedding(64, d); self.et_emb = nn.Embedding(16, d); self.es_emb = nn.Embedding(32, d)
        self.hpos_emb = nn.Embedding(257, d)
        n_num = 5 + N_SIM + (N_SIMX if simx else 0) + (N_F2 if feat2 else 0)
        self.num = nn.Sequential(nn.Linear(n_num, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.fbins = nn.Parameter(torch.linspace(0, 1, 32), requires_grad=False)
        self.f_emb = nn.Linear(5 * 32, d)
        self.rtok = rtok; self.auxp = auxp
        if rtok == 2:                                          # stronger conditioning on the feed type: a domain embedding on every candidate token
            self.r_emb = nn.Embedding(2, d); nn.init.zeros_(self.r_emb.weight)            # and a separate click head for randomized pools
            self.out_r = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if auxp:                                               # pointwise production-rank head BEFORE any candidate self-attention: it cannot recognise
            self.auxp_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))     # a shuffled pool, so it stays alive on val / test
            self.auxp_in = nn.Linear(2, d); nn.init.zeros_(self.auxp_in.weight); nn.init.zeros_(self.auxp_in.bias)
            self.auxp_out = nn.Linear(2, 1); nn.init.zeros_(self.auxp_out.weight); nn.init.zeros_(self.auxp_out.bias)
        self.ctx = nn.Sequential(nn.Linear((4 if norm else 3) + (1 if rtok in (1, 2) else 0), d), nn.GELU(), nn.Linear(d, d))
        if htok:                                               # flag of history-task pseudo-feeds: additive vectors, zero init (an existing checkpoint loads unchanged)
            self.h_u = nn.Embedding(2, d); self.h_c = nn.Embedding(2, d); nn.init.zeros_(self.h_u.weight); nn.init.zeros_(self.h_c.weight)
        if ta2:                                                # second target attention on a LEARNED similarity: cosine of v + 0.1 * B(A v), A: 128 -> ta2,
            self.mA = nn.Linear(128, ta2, bias=False); nn.init.orthogonal_(self.mA.weight)             # B = 0 at the start, i.e. exactly the raw cosine
            self.mB = nn.Linear(ta2, 128, bias=False); nn.init.zeros_(self.mB.weight)
            self.tattn2 = TargetAttn(d); nn.init.zeros_(self.tattn2.out[2].weight); nn.init.zeros_(self.tattn2.out[2].bias)
            if ta2f:                                           # the hand-made similarity features recomputed in the learned metric (with gradients)
                self.num2 = nn.Sequential(nn.Linear(N_LM, 2 * d), nn.GELU(), nn.Linear(2 * d, d)); nn.init.zeros_(self.num2[2].weight); nn.init.zeros_(self.num2[2].bias)
            if ta2k > 1:                                       # ta2k independent learned metrics, each with its own target attention (names differ from
                self.mAx = nn.ModuleList([nn.Linear(128, ta2, bias=False) for _ in range(ta2k - 1)])     # the first one, so a ta2k = 1 checkpoint loads unchanged)
                self.mBx = nn.ModuleList([nn.Linear(ta2, 128, bias=False) for _ in range(ta2k - 1)])
                self.tattn2x = nn.ModuleList([TargetAttn(d) for _ in range(ta2k - 1)])
                for A, Bm, T in zip(self.mAx, self.mBx, self.tattn2x):
                    nn.init.orthogonal_(A.weight); nn.init.zeros_(Bm.weight); nn.init.zeros_(T.out[2].weight); nn.init.zeros_(T.out[2].bias)
        if rtok == 3:                                          # checkpoint-compatible variant: additive feed-type embeddings (zero init) on the user token and candidates
            self.r_u = nn.Embedding(2, d); self.r_c = nn.Embedding(2, d); nn.init.zeros_(self.r_u.weight); nn.init.zeros_(self.r_c.weight)
        if feat2: self.fstats = FeedStats()
        if ta: self.tattn = TargetAttn(d)
        if norm: self.hnorm = nn.Linear(1, d)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.hist = nn.TransformerEncoder(enc, hist_layers, enable_nested_tensor=False) if hist_layers else None
        self.layers = nn.ModuleList([CandLayer(d, heads, drop) for _ in range(cand_layers)])
        self.norm_c = nn.LayerNorm(d); self.norm_h = nn.LayerNorm(d); self.norm_o = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.aux = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, aux_n))
        if aux_layer: self.norm_a = nn.LayerNorm(d)
        if dcn: self.dcn_head = DCNHead(2 * d, drop=drop)

    def _nl(self, z):                                          # ta2nl: GELU between the two maps of a learned metric
        return F.gelu(z) if self.ta2nl else z

    def forward(self, b):
        Cv, Hv, U = b["C"], b["H"], b["U"]
        c_ok, h_ok, cm, hm = b["c_ok"], b["h_ok"], b["cm"], b["hm"]
        cn = Cv.norm(dim=-1); hn = Hv.norm(dim=-1)
        Cn = Cv / cn.clamp(min=1e-6)[..., None]; Hn = Hv / hn.clamp(min=1e-6)[..., None]; Un = F.normalize(U, dim=-1)
        f = b["f"]
        with torch.no_grad():
            sf, sim = sim_features(Cn, Hn, c_ok, h_ok, b["cc"], b["hc"], b["et"], U, cn)
            nums = [f, sf]
            if self.simx:
                sx = sim_extra(sim, h_ok, b["es"]); nums.append(sx)
            if self.feat2:
                last3 = sx[..., 1] if self.simx else sf[..., 4]
                X = torch.stack([f[..., 0], f[..., 1], f[..., 2], f[..., 3], f[..., 4], torch.log1p(f[..., 4] / (f[..., 3] + 0.02)) / 4.0,
                                 f[..., 0] * f[..., 2], sf[..., 0], sf[..., 2], sf[..., 23], sf[..., 6], last3], dim=-1)
                nums.append(self.fstats(X, cm, b["cc"]))
            same = (b["cc"][:, :, None] == b["hc"][:, None, :]) & h_ok[:, None, :] if self.ta else None
        fb = torch.exp(-((f[..., None] - self.fbins) * 16) ** 2).flatten(-2)
        xnum = self.num(torch.cat(nums, dim=-1))
        x = self.item_proj(Cn) + self.cat_emb(b["cc"]) + xnum + self.f_emb(fb)
        if self.ta:
            x = x + self.tattn(sim, Cn, Hn, h_ok, b["et"], b["es"], same)
        if self.ta2:
            with torch.autocast("cuda", enabled=False):
                Cf = Cn.float(); Hf = Hn.float()
                if not self.ta2_freeze:                        # ta2_freeze = control: the same second attention on the plain cosine
                    Cf = Cf + 0.1 * self.mB(self._nl(self.mA(Cf))); Hf = Hf + 0.1 * self.mB(self._nl(self.mA(Hf)))
                Cf = Cf * torch.rsqrt((Cf * Cf).sum(-1, keepdim=True) + 1e-8); Hf = Hf * torch.rsqrt((Hf * Hf).sum(-1, keepdim=True) + 1e-8)
                sim2 = torch.einsum("bmd,bhd->bmh", Cf, Hf)
                if self.ta2f:
                    Uf = Un.float()
                    if not self.ta2_freeze: Uf = Uf + 0.1 * self.mB(self._nl(self.mA(Uf)))
                    x = x + self.num2(sim_feats_lm(sim2, Cf, Uf, h_ok, b["et"], b["es"])).to(x.dtype)
            same2 = same if same is not None else (b["cc"][:, :, None] == b["hc"][:, None, :]) & h_ok[:, None, :]
            x = x + self.tattn2(sim2, Cn, Hn, h_ok, b["et"], b["es"], same2)
            for k in range(self.ta2k - 1):
                with torch.autocast("cuda", enabled=False):
                    Cf = Cn.float(); Hf = Hn.float()
                    Cf = Cf + 0.1 * self.mBx[k](self._nl(self.mAx[k](Cf))); Hf = Hf + 0.1 * self.mBx[k](self._nl(self.mAx[k](Hf)))
                    Cf = Cf * torch.rsqrt((Cf * Cf).sum(-1, keepdim=True) + 1e-8); Hf = Hf * torch.rsqrt((Hf * Hf).sum(-1, keepdim=True) + 1e-8)
                    simk = torch.einsum("bmd,bhd->bmh", Cf, Hf)
                x = x + self.tattn2x[k](simk, Cn, Hn, h_ok, b["et"], b["es"], same2)
        if self.caus and "ca" in b:                            # history-task pseudo-feeds carry no causal block: the branch is skipped for them
            with torch.no_grad():
                ca = b["ca"]; bad = ~torch.isfinite(ca); ca = torch.where(bad, torch.zeros_like(ca), ca)
                t = ((torch.sign(ca) * torch.log1p(ca.abs()) - self.c_mu) / self.c_sd).clamp(-8, 8).masked_fill(bad, 0.0)
                w = (cm[..., None] & ~bad).float(); n = w.sum(1, keepdim=True).clamp(min=1)
                mu = (t * w).sum(1, keepdim=True) / n; sd = torch.sqrt((((t - mu) ** 2) * w).sum(1, keepdim=True) / n)
                zf = ((t - mu) / (sd + 0.05)).clamp(-6, 6) * w
                cin = torch.cat([t, zf, bad.float()], dim=-1) * cm[..., None]
                if self.crank:                                 # rank among the feed's candidates that have the value: 0 = smallest, 1 = largest, centred
                    rk = torch.where(w > 0, t, torch.full_like(t, 1e4)).argsort(dim=1).argsort(dim=1).float() / (n - 1).clamp(min=1)
                    cin = torch.cat([cin, (rk.clamp(max=1.0) - 0.5) * w], dim=-1)
            x = x + self.cnum(cin)
            if self.cbins:
                with torch.no_grad():
                    rb = torch.exp(-((torch.cat([t, zf], dim=-1)[..., None] - self.c_centers) * self.c_gamma) ** 2) * torch.cat([w, w], dim=-1)[..., None]
                x = x + self.c_rbf(rb.flatten(-2))
            c_side = self.c_hw(cin).squeeze(-1) if self.chead else None
        else: c_side = None
        if self.rtok == 2: x = x + self.r_emb(b["rf"].long())[:, None, :]
        if self.rtok == 3: x = x + self.r_c(b["rf"].long())[:, None, :]
        hflag = (b["pre"] > 0.5).long() if (self.htok and "pre" in b) else None
        if hflag is not None: x = x + self.h_c(hflag)[:, None, :]
        ap = None
        if self.auxp:                                          # trained on ordered feeds only; its (detached) output feeds the tokens and the click logit
            ap = self.auxp_head(x); apd = ap.detach().float(); apd = apd - (apd * cm[..., None]).sum(1, keepdim=True) / cm.sum(1).clamp(min=1)[:, None, None]
            x = x + self.auxp_in(apd)
        x = self.norm_c(x)
        B, H = hm.shape
        hpos = torch.arange(H, device=hm.device)[None, :].expand(B, H)
        h = self.item_proj(Hn) + self.cat_emb(b["hc"]) + self.et_emb(b["et"]) + self.es_emb(b["es"]) + self.hpos_emb(hpos)
        ctx = [torch.log1p(cm.sum(1).float()) / 5.7, torch.log1p(hm.sum(1).float()) / 5.5, b["hour"] / 24.0]
        if self.use_norm:
            h = h + self.hnorm((torch.log1p(hn) / 6.0)[..., None]); ctx.append(torch.log1p(U.norm(dim=-1)) / 6.0)
        if self.rtok in (1, 2): ctx.append(b["rf"].float())                 # explicit feed type: 1 = randomized pool (val / test / flagged train feeds)
        u = self.user_proj(Un) + self.ctx(torch.stack(ctx, dim=-1))
        if self.rtok == 3: u = u + self.r_u(b["rf"].long())
        if hflag is not None: u = u + self.h_u(hflag)
        mem = self.norm_h(torch.cat([u[:, None, :], h], dim=1))
        mpad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=hm.device), ~hm], dim=1)
        if self.hist is not None:
            mem = self.hist(mem, src_key_padding_mask=mpad)
        cpad = ~cm
        xa = None
        for li, layer in enumerate(self.layers):
            x = layer(x, mem, cpad, mpad)
            if self.aux_layer == li + 1: xa = self.norm_a(x)
        xo = self.norm_o(x)
        s = self.out(xo).squeeze(-1)
        if c_side is not None: s = s + c_side
        if self.rtok == 2: s = torch.where(b["rf"][:, None], self.out_r(xo).squeeze(-1), s)
        if self.dcn:
            s = s + self.dcn_head(torch.cat([xo, xnum], dim=-1))
        r = self.aux(xo if xa is None else xa)
        if self.auxp: s = s + self.auxp_out(apd).squeeze(-1); r = torch.cat([r, ap], dim=-1)       # aux columns: [set-aware tau5, tau30, pointwise tau5, tau30]
        return s, r
