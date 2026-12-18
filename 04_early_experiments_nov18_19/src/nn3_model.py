"""v3 ranker family. Arch 'v2' reproduces the old Ranker (no bias inside the model); losses and position-bias live here too."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from nn_model import sim_features, N_SIM, CandLayer


class Ranker3(nn.Module):
    def __init__(self, d=160, heads=4, hist_layers=1, cand_layers=3, drop=0.1):
        super().__init__()
        self.d = d
        self.item_proj = nn.Linear(128, d); self.user_proj = nn.Linear(128, d)
        self.cat_emb = nn.Embedding(64, d); self.et_emb = nn.Embedding(16, d); self.es_emb = nn.Embedding(32, d)
        self.hpos_emb = nn.Embedding(257, d)
        self.num = nn.Sequential(nn.Linear(5 + N_SIM, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.fbins = nn.Parameter(torch.linspace(0, 1, 32), requires_grad=False)
        self.f_emb = nn.Linear(5 * 32, d)
        self.ctx = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.hist = nn.TransformerEncoder(enc, hist_layers, enable_nested_tensor=False) if hist_layers else None
        self.layers = nn.ModuleList([CandLayer(d, heads, drop) for _ in range(cand_layers)])
        self.norm_c = nn.LayerNorm(d); self.norm_h = nn.LayerNorm(d); self.norm_o = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.aux = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, b):
        Cv, Hv, U = b["C"], b["H"], b["U"]
        c_ok, h_ok, cm, hm = b["c_ok"], b["h_ok"], b["cm"], b["hm"]
        cn = Cv.norm(dim=-1)
        Cn = Cv / cn.clamp(min=1e-6)[..., None]; Hn = F.normalize(Hv, dim=-1); Un = F.normalize(U, dim=-1)
        with torch.no_grad():
            sf, _ = sim_features(Cn, Hn, c_ok, h_ok, b["cc"], b["hc"], b["et"], U, cn)
        f = b["f"]
        fb = torch.exp(-((f[..., None] - self.fbins) * 16) ** 2).flatten(-2)
        x = self.item_proj(Cn) + self.cat_emb(b["cc"]) + self.num(torch.cat([f, sf], dim=-1)) + self.f_emb(fb)
        x = self.norm_c(x)
        B, H = hm.shape
        hpos = torch.arange(H, device=hm.device)[None, :].expand(B, H)
        h = self.item_proj(Hn) + self.cat_emb(b["hc"]) + self.et_emb(b["et"]) + self.es_emb(b["es"]) + self.hpos_emb(hpos)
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
        return self.out(xo).squeeze(-1), self.aux(xo)


class PosBias(nn.Module):
    """Train-only additive logit bias. mode 1: emb(pos)+emb(is_last) (old v2); 2: emb(pos); 3: smooth MLP(log1p(pos)); 0: none."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode in (1, 2):
            self.pos_bias = nn.Embedding(301, 1); nn.init.zeros_(self.pos_bias.weight)
        if mode == 1:
            self.last_bias = nn.Embedding(2, 1); nn.init.zeros_(self.last_bias.weight)
        if mode in (3, 4):
            self.mlp = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1)); nn.init.zeros_(self.mlp[2].weight); nn.init.zeros_(self.mlp[2].bias)
        if mode == 4:                                          # separate examination curve for randomized feeds (flat except the very top there)
            self.mlp_r = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1)); nn.init.zeros_(self.mlp_r[2].weight); nn.init.zeros_(self.mlp_r[2].bias)

    def forward(self, b):
        if self.mode == 0: return 0.0
        if self.mode == 3: return self.mlp((torch.log1p(b["pos"].float()) / 5.7)[..., None]).squeeze(-1)
        if self.mode == 4:
            x = (torch.log1p(b["pos"].float()) / 5.7)[..., None]
            return torch.where(b["rf"][:, None], self.mlp_r(x).squeeze(-1), self.mlp(x).squeeze(-1))
        s = self.pos_bias(b["pos"]).squeeze(-1)
        if self.mode == 1: s = s + self.last_bias(b["last"]).squeeze(-1)
        return s


def neg_weights(b, w_below):
    """Weights of negatives: 1 above the feed's deepest click (seen and skipped), w_below under it. 0 for positives / padding."""
    y, cm = b["y"], b["cm"]; w = (cm & (y < 0.5)).float()
    if w_below != 1.0 and "pos" in b:
        pmax = torch.where(y > 0.5, b["pos"], torch.full_like(b["pos"], -1)).max(1, keepdim=True).values
        w = w * torch.where(b["pos"] > pmax, w_below, 1.0)
    return w


def rank_loss(s, z, y, cm, wneg, mode="ce", lam=0.0):
    """Per-feed losses. s: bias-free scores (current ranks for LambdaLoss), z: training logits, wneg: negative weights.
    mode 'ce'  : softmax CE over the whole feed, mean over positives (positives compete with each other);
    mode 'mce' : each positive against itself + (weighted) negatives only.
    lam > 0 adds NDCG-weighted pairwise logistic loss (LambdaLoss, sum over (pos, neg) pairs of |dG| / IDCG)."""
    z = z.float(); npos = y.sum(1).clamp(min=1)
    if mode == "ce":
        lp = F.log_softmax(z.masked_fill(~cm, -1e4), dim=1)
        l_list = -(lp * y).sum(1) / npos
    else:
        zn = torch.where(wneg > 0, z + torch.log(wneg.clamp(min=1e-12)), torch.full_like(z, -1e4))
        den = torch.logaddexp(z, torch.logsumexp(zn, dim=1, keepdim=True))
        l_list = ((den - z) * y).sum(1) / npos
    if lam <= 0:
        return l_list, torch.zeros_like(l_list)
    with torch.no_grad():
        rank = s.float().masked_fill(~cm, -1e9).argsort(dim=1, descending=True).argsort(dim=1).float()
        G = 1.0 / torch.log2(rank + 2.0)
        disc = 1.0 / torch.log2(torch.arange(z.shape[1], device=z.device).float() + 2)
        idcg = torch.cat([torch.zeros(1, device=z.device), disc.cumsum(0)])[y.sum(1).long()].clamp(min=1e-9)
        w = y[:, :, None] * wneg[:, None, :] * (G[:, :, None] - G[:, None, :]).abs()
    l_lam = (w * F.softplus(-(z[:, :, None] - z[:, None, :]))).sum((1, 2)) / idcg
    return l_list, l_lam


def aux_pos_loss_x(r, pos, cm):
    """Production-rank distillation with far-range targets. Heads: 0/1 ListNet tau 5 / 30 (as before), 2 ListNet tau 100,
    3 reversed ListNet (deepest positions, tau 50), 4 Huber regression of log1p(pos) / log1p(300) (absolute position)."""
    big = torch.where(cm, pos.float(), torch.full_like(pos, 10000, dtype=torch.float))
    rank = big.argsort(dim=1).argsort(dim=1).float(); n = cm.sum(1, keepdim=True).float()

    def listnet(k, logit):
        tgt = torch.softmax(logit.masked_fill(~cm, -1e4), dim=1)
        lp = F.log_softmax(r[..., k].float().masked_fill(~cm, -1e4), dim=1)
        return -(tgt * lp).sum(1).mean()

    near = (listnet(0, -rank / 5.0) + listnet(1, -rank / 30.0)) / 2
    far = (listnet(2, -rank / 100.0) + listnet(3, (rank - n) / 50.0)) / 2
    tgt = torch.log1p(pos.clamp(min=0).float()) / math.log1p(300.0)
    hub = (F.huber_loss(r[..., 4].float(), tgt, reduction="none", delta=0.2) * cm).sum() / cm.sum()
    return near + 0.5 * far + 5.0 * hub


def aux_pos_loss_m(r, pos, cm, keep, taus=(5.0, 30.0)):
    """Production-rank distillation (ListNet, as nn_model.aux_pos_loss) averaged over the feeds with keep = True only
    (ordered feeds; on randomized feeds the displayed position is noise)."""
    big = torch.where(cm, pos.float(), torch.full_like(pos, 10000, dtype=torch.float)); rank = big.argsort(dim=1).argsort(dim=1).float(); loss = 0
    for k, tau in enumerate(taus):
        tgt = torch.softmax((-rank / tau).masked_fill(~cm, -1e4), dim=1); lp = F.log_softmax(r[..., k].float().masked_fill(~cm, -1e4), dim=1)
        loss = loss - (tgt * lp).sum(1)
    w = keep.float(); return (loss * w).sum() / w.sum().clamp(min=1) / len(taus)
