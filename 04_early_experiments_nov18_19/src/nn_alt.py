"""Second network topology (expert replies 3 / second expert): no transformer self-attention over candidates.
  history   : multi-scale 1D convolutions (kernels 3 and 7 over the event order) on top of the event tokens;
  candidates: one cross-attention to the encoded history + DIN target attention, then Set-Competition layers: every layer
              compares the candidate's hidden vector with the feed's max / second max / mean and with the max inside its
              own category, and passes the differences through a gated MLP;
  tabular highway: a narrow gated MLP without LayerNorm from the raw numeric inputs (and their in-feed gaps to the leader /
              runner-up) straight to the click logit;
  heads     : click + production-position distillation (aux), same interface as RankerV3.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from nn_model import sim_features, N_SIM
from nn3_arch import sim_extra, N_SIMX, TargetAttn


class SetComp(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        self.norm = nn.LayerNorm(d); self.gate = nn.Linear(6 * d, d)
        self.mlp = nn.Sequential(nn.Linear(6 * d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d)); self.drop = nn.Dropout(drop)

    def forward(self, x, cm, cc, u):
        h = self.norm(x) * cm[..., None]; B, M, d = h.shape; neg = -1e4            # moderate sentinel: padded rows must never overflow (bf16)
        hm = h.masked_fill(~cm[..., None], neg); top = hm.topk(min(2, M), dim=1).values; mx = top[:, :1]; mx2 = top[:, -1:]
        mx2 = torch.where(mx2 <= neg / 2, mx, mx2)                                # single-candidate feeds: runner-up = leader
        mean = h.sum(1, keepdim=True) / cm.sum(1).clamp(min=1)[:, None, None].to(h.dtype)
        cmax = torch.full((B, 64, d), neg, dtype=h.dtype, device=h.device).scatter_reduce(1, cc[..., None].expand(B, M, d), hm, "amax", include_self=True)
        catmax = cmax.gather(1, cc[..., None].expand(B, M, d))
        z = torch.cat([h, h - mx, h - mx2, h - mean, h - catmax, u[:, None, :].expand(B, M, d)], dim=-1) * cm[..., None]
        return (x + self.drop(torch.sigmoid(self.gate(z)) * self.mlp(z))) * cm[..., None]


class AltRanker(nn.Module):
    def __init__(self, d=160, heads=4, layers=3, drop=0.1, caus=0, hw=128):
        super().__init__()
        self.d = d; self.caus = caus
        self.item_proj = nn.Linear(128, d); self.user_proj = nn.Linear(128, d)
        self.cat_emb = nn.Embedding(64, d); self.et_emb = nn.Embedding(16, d); self.es_emb = nn.Embedding(32, d); self.hpos_emb = nn.Embedding(257, d)
        n_num = 5 + N_SIM + N_SIMX
        self.num = nn.Sequential(nn.Linear(n_num, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.fbins = nn.Parameter(torch.linspace(0, 1, 32), requires_grad=False); self.f_emb = nn.Linear(5 * 32, d)
        self.ctx = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.tattn = TargetAttn(d)
        self.norm_h0 = nn.LayerNorm(d); self.conv3 = nn.Conv1d(d, d, 3, padding=1); self.conv7 = nn.Conv1d(d, d, 7, padding=3)
        self.hmix = nn.Sequential(nn.Linear(3 * d, d), nn.GELU()); self.norm_h = nn.LayerNorm(d)
        self.norm_c = nn.LayerNorm(d); self.xattn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True); self.xdrop = nn.Dropout(drop)
        self.upool = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.layers = nn.ModuleList([SetComp(d, drop) for _ in range(layers)])
        self.norm_o = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)); self.aux = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        n_hw = 3 * n_num                                           # raw value, gap to the feed leader, gap to the runner-up
        if caus:
            import numpy as np
            from nn3_data import CAUS_STATS
            st = np.load(CAUS_STATS); assert st.shape == (2, caus)
            self.register_buffer("c_mu", torch.tensor(st[0], dtype=torch.float32)); self.register_buffer("c_sd", torch.tensor(st[1], dtype=torch.float32))
            self.cnum = nn.Sequential(nn.Linear(3 * caus, 2 * d), nn.GELU(), nn.Linear(2 * d, d)); nn.init.zeros_(self.cnum[2].weight); nn.init.zeros_(self.cnum[2].bias)
            self.chw = nn.Sequential(nn.Linear(3 * caus, hw), nn.GELU(), nn.Dropout(0.2), nn.Linear(hw, 1)); nn.init.zeros_(self.chw[3].weight); nn.init.zeros_(self.chw[3].bias)
        self.hw_gate = nn.Linear(n_hw, hw); self.hw = nn.Sequential(nn.Linear(n_hw, hw), nn.GELU(), nn.Dropout(0.2))
        self.hw_out = nn.Linear(hw, 1); nn.init.zeros_(self.hw_out.weight); nn.init.zeros_(self.hw_out.bias)

    def forward(self, b):
        Cv, Hv, U = b["C"], b["H"], b["U"]; c_ok, h_ok, cm, hm = b["c_ok"], b["h_ok"], b["cm"], b["hm"]
        cn = Cv.norm(dim=-1); Cn = Cv / cn.clamp(min=1e-6)[..., None]; Hn = F.normalize(Hv, dim=-1); Un = F.normalize(U, dim=-1); f = b["f"]
        with torch.no_grad():
            sf, sim = sim_features(Cn, Hn, c_ok, h_ok, b["cc"], b["hc"], b["et"], U, cn); sx = sim_extra(sim, h_ok, b["es"])
            nums = torch.cat([f, sf, sx], dim=-1)
            top = nums.masked_fill(~cm[..., None], -1e4).topk(min(2, nums.shape[1]), dim=1).values
            t1 = top[:, :1]; t2 = torch.where(top[:, -1:] <= -5e3, t1, top[:, -1:])
            hw_in = torch.cat([nums, nums - t1, nums - t2], dim=-1) * cm[..., None]
            same = (b["cc"][:, :, None] == b["hc"][:, None, :]) & h_ok[:, None, :]
        fb = torch.exp(-((f[..., None] - self.fbins) * 16) ** 2).flatten(-2)
        x = self.item_proj(Cn) + self.cat_emb(b["cc"]) + self.num(nums) + self.f_emb(fb) + self.tattn(sim, Cn, Hn, h_ok, b["et"], b["es"], same)
        s_hw = 0.0
        if self.caus:
            with torch.no_grad():
                ca = b["ca"]; bad = ~torch.isfinite(ca); ca = torch.where(bad, torch.zeros_like(ca), ca)
                t = ((torch.sign(ca) * torch.log1p(ca.abs()) - self.c_mu) / self.c_sd).clamp(-8, 8).masked_fill(bad, 0.0)
                w = (cm[..., None] & ~bad).float(); n = w.sum(1, keepdim=True).clamp(min=1)
                mu = (t * w).sum(1, keepdim=True) / n; sd = torch.sqrt((((t - mu) ** 2) * w).sum(1, keepdim=True) / n)
                cin = torch.cat([t, ((t - mu) / (sd + 0.05)).clamp(-6, 6) * w, bad.float()], dim=-1) * cm[..., None]
            x = x + self.cnum(cin); s_hw = self.chw(cin).squeeze(-1)
        B, H = hm.shape; hpos = torch.arange(H, device=hm.device)[None, :].expand(B, H)
        h = self.norm_h0(self.item_proj(Hn) + self.cat_emb(b["hc"]) + self.et_emb(b["et"]) + self.es_emb(b["es"]) + self.hpos_emb(hpos)) * hm[..., None]
        ht = h.transpose(1, 2); h = self.norm_h(h + self.hmix(torch.cat([h, self.conv3(ht).transpose(1, 2), self.conv7(ht).transpose(1, 2)], dim=-1))) * hm[..., None]
        ctx = torch.stack([torch.log1p(cm.sum(1).float()) / 5.7, torch.log1p(hm.sum(1).float()) / 5.5, b["hour"] / 24.0], dim=-1)
        hmean = h.sum(1) / hm.sum(1).clamp(min=1)[:, None].to(h.dtype)
        u = self.upool(torch.cat([self.user_proj(Un) + self.ctx(ctx), hmean], dim=-1))
        mem = torch.cat([u[:, None, :], h], dim=1); mpad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=hm.device), ~hm], dim=1)
        xq = self.norm_c(x); x = x + self.xdrop(self.xattn(xq, mem, mem, key_padding_mask=mpad, need_weights=False)[0])
        for layer in self.layers: x = layer(x, cm, b["cc"], u)
        xo = self.norm_o(x)
        s = self.out(xo).squeeze(-1) + self.hw_out(torch.sigmoid(self.hw_gate(hw_in)) * self.hw(hw_in)).squeeze(-1) + s_hw
        return s, self.aux(xo)
