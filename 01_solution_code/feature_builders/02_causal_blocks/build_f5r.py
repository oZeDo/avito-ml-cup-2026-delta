#!/usr/bin/env python3
"""GPU/CPU builder for the 22-column `f5r` cross-feed trajectory sensor block.

Outputs float16 arrays `{name}.npy`, `{name}_names.json`, and `{name}_feeds.npy` aligned
with `uk_c_feeds.npy`:
  - `{cc}/val/{name}.npy`         : sensors = val + test feeds (Public-like coverage)
  - `{cc}/test/{name}.npy`        : sensors = val + test feeds (future window is test-only)
  - `{cc}/inval/val/{name}.npy`   : sensors = val only (Private-like P regime)
  - `{cc}/{tr_dir}/{name}.npy`    : sensors = thinned random train grid (`--rgrid 1` uses
                                    randomized `rf == 1` feeds only to match val/test!)

Zero target access (`target` is never read). All 17 future-window columns (`f5n_*`,
`f5l_d`, `f5max_d`, `f5min_d`, `f4n_d`, `f5_nlater`, `f5n_up_s`, `f5n_dt`, etc.) are
regularized via `PRV_DROP_17` during training and audited under `PrealOLD`/`P` regimes.

Example:
    python -B 01_solution_code/feature_builders/02_causal_blocks/build_f5r.py \
        --name f5r --rgrid 1 --p 0.02 --cc ./cache_causal --w ./work
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_FB_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_FB_ROOT / "01_raw_to_cache"), str(_FB_ROOT / "02_causal_blocks")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from common import Split  # noqa: E402

SH = 1 << 22
BASE_F5_NAMES = [
    "f5n_d",
    "f5n_dt",
    "f5n_rel",
    "f5p_d",
    "f5p_dt",
    "f5p_rel",
    "f5l_d",
    "f5l_dt",
    "f5max_d",
    "f5min_d",
    "f5_nlater",
    "f5_nearlier",
    "f5n_up_s",
    "f4n_d",
    "f5n_slope",
    "f5_atmin",
    "f5n_frommin",
    "f5n2_d",
    "fa_6h",
    "fa_24h",
    "fa_48h",
    "fa_total",
]


def _default_cc() -> str:
    return os.environ.get("AVITO_CAUSAL_DIR", os.environ.get("AVITO_CAUS", "./cache_causal"))


def _default_w() -> str:
    return os.environ.get("AVITO_WORK_DIR", os.environ.get("AVITO_WORK", "./work"))


def sens(
    q_item: torch.Tensor,
    q_ts: torch.Tensor,
    q5: torch.Tensor,
    q4: torch.Tensor,
    s_item: torch.Tensor,
    s_ts: torch.Tensor,
    s5: torch.Tensor,
    s4: torch.Tensor,
    feed_ts: torch.Tensor,
    fmin: float,
    names: list[str],
    col_idx: dict[str, int],
    kn: int,
    kp: int,
    dev: torch.device,
) -> torch.Tensor:
    """Compute next / previous / last appearance statistics among sensor feeds."""
    n = len(q_item)
    out = torch.full((n, len(names)), float("nan"), device=dev)
    kq = q_item * SH + q_ts
    q5 = q5.double()
    q4 = q4.double()
    sk, o = torch.sort(s_item * SH + s_ts)
    s5 = s5[o].double()
    s4 = s4[o].double()
    keep = torch.ones(len(sk), dtype=torch.bool, device=dev)
    keep[1:] = sk[1:] != sk[:-1]
    sk, s5, s4 = sk[keep], s5[keep], s4[keep]
    ns = len(sk)
    st = sk % SH
    si = sk // SH
    newi = torch.ones(ns, dtype=torch.bool, device=dev)
    newi[1:] = si[1:] != si[:-1]
    rank = torch.cumsum(newi.long(), 0) - 1
    smax = torch.flip(torch.cummax(torch.flip(s5 - rank * 10.0, [0]), 0).values, [0]) + rank * 10.0
    smin = torch.flip(torch.cummin(torch.flip(s5 + rank * 10.0, [0]), 0).values, [0]) - rank * 10.0
    b0 = torch.searchsorted(sk, q_item * SH)
    b1 = torch.searchsorted(sk, (q_item + 1) * SH)
    inx = torch.searchsorted(sk, kq, right=True)
    hn = inx < b1
    nx = inx.clamp(max=max(ns - 1, 0))
    ipv = torch.searchsorted(sk, kq, right=False) - 1
    hp = ipv >= b0
    pv = ipv.clamp(min=0)

    def put(name: str, val: torch.Tensor, mask: torch.Tensor) -> None:
        out[mask, col_idx[name]] = val[mask].float()

    dn = s5[nx] - q5
    dtn = (st[nx] - q_ts).double() / 3600.0
    put("f5n_d", dn, hn)
    put("f5n_dt", dtn, hn)
    put("f5n_rel", dn / (q5 + 0.02), hn)
    put("f5n_up_s", torch.sign(torch.round(dn * 1e5) / 1e5), hn)
    put("f4n_d", s4[nx] - q4, hn)
    put("f5n_slope", dn / dtn.clamp(min=0.05), hn)
    put("f5n_frommin", ((q5 <= fmin + 1e-6) & (s5[nx] > fmin + 1e-6)).double(), hn)
    put("f5n2_d", s5[(inx + 1).clamp(max=max(ns - 1, 0))] - q5, hn & (inx + 1 < b1))
    for k in range(2, kn + 1):
        ik = (inx + k - 1).clamp(max=max(ns - 1, 0))
        mk = hn & (inx + k - 1 < b1)
        put(f"f5n{k}_d", s5[ik] - q5, mk)
        put(f"f5n{k}_dt", (st[ik] - q_ts).double() / 3600.0, mk)
    for k in range(2, kp + 1):
        ik = (ipv - (k - 1)).clamp(min=0)
        mk = hp & (ipv - (k - 1) >= b0)
        put(f"f5p{k}_d", q5 - s5[ik], mk)
        put(f"f5p{k}_dt", (q_ts - st[ik]).double() / 3600.0, mk)
    dp = q5 - s5[pv]
    put("f5p_d", dp, hp)
    put("f5p_dt", (q_ts - st[pv]).double() / 3600.0, hp)
    put("f5p_rel", dp / (s5[pv] + 0.02), hp)
    lg = (b1 - 1).clamp(min=0)
    put("f5l_d", s5[lg] - q5, hn)
    put("f5l_dt", (st[lg] - q_ts).double() / 3600.0, hn)
    put("f5max_d", smax[nx] - q5, hn)
    put("f5min_d", smin[nx] - q5, hn)
    allm = torch.ones(n, dtype=torch.bool, device=dev)
    put("f5_nlater", torch.where(hn, b1 - inx, torch.zeros_like(inx)).double(), allm)
    put("f5_nearlier", torch.where(hp, ipv - b0 + 1, torch.zeros_like(ipv)).double(), allm)
    put("f5_atmin", (q5 <= fmin + 1e-6).double(), allm)
    tf, _ = torch.sort(feed_ts)

    def after(w: int) -> torch.Tensor:
        return (
            torch.searchsorted(tf, (q_ts + w).clamp(max=SH - 1), right=True)
            - torch.searchsorted(tf, q_ts, right=True)
        ).double()

    put("fa_6h", after(21600), allm)
    put("fa_24h", after(86400), allm)
    put("fa_48h", after(172800), allm)
    put("fa_total", after(SH), allm)
    return out


def rows_of(split_obj: Split, feeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m_arr = np.asarray(split_obj.M, dtype=np.int64)[feeds]
    n = int(m_arr.sum())
    st = np.concatenate([[0], np.cumsum(m_arr)])
    row_idx = np.repeat(split_obj.c_off[feeds], m_arr) + (np.arange(n, dtype=np.int64) - np.repeat(st[:-1], m_arr))
    feed_idx = np.repeat(feeds, m_arr)
    return row_idx, feed_idx


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the 22-col `f5r` cross-feed trajectory sensor block.")
    ap.add_argument("--name", default="f5r", help="Output block name (default: f5r).")
    ap.add_argument("--cc", default=_default_cc(), help="Causal cache root directory.")
    ap.add_argument("--w", default=_default_w(), help="Work directory containing `train_rand_feeds.npy`.")
    ap.add_argument("--p", type=float, default=0.02, help="Train sensor sampling rate (default: 0.02).")
    ap.add_argument("--chunk", type=int, default=3_000_000, help="Train rows per chunk.")
    ap.add_argument("--kn", type=int, default=1, help="Number of later appearances to describe.")
    ap.add_argument("--kp", type=int, default=1, help="Number of earlier appearances to describe.")
    ap.add_argument("--tr_dir", default="train_lag5", help="Train sub-directory under --cc containing uk_c_feeds.npy.")
    ap.add_argument("--rgrid", type=int, default=1, help="1: sample train sensors from randomized feeds only.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip_train", type=int, default=0, help="1: only build val/test/inval blocks.")
    ap.add_argument("--max_train_feeds", type=int, default=0, help="Optional cap on train feeds (for smoke tests).")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    names = list(BASE_F5_NAMES)
    names += [f"f5n{k}_{x}" for k in range(2, args.kn + 1) for x in ("d", "dt") if f"f5n{k}_{x}" not in names]
    names += [f"f5p{k}_{x}" for k in range(2, args.kp + 1) for x in ("d", "dt")]
    col_idx = {nm: i for i, nm in enumerate(names)}

    def to_t(x: np.ndarray, dt: type = np.int64) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(x).astype(dt)).to(dev)

    def save_blk(out_d: str, arr: np.ndarray) -> None:
        os.makedirs(out_d, exist_ok=True)
        np.save(os.path.join(out_d, f"{args.name}.npy"), arr.astype(np.float16))
        with open(os.path.join(out_d, f"{args.name}_names.json"), "w", encoding="utf-8") as fp:
            json.dump(names, fp)
        print(f"  {out_d}/{args.name}.npy {arr.shape} has-next={np.isfinite(arr[:, 0]).mean():.3f}", flush=True)

    sv, st = Split("val"), Split("test")
    ts0 = int(min(np.asarray(sv.col("ts")).min(), np.asarray(st.col("ts")).min()))
    split_tensors = {}
    for nm, sp in (("val", sv), ("test", st)):
        tsf = np.asarray(sp.col("ts"), dtype=np.int64) - ts0
        assert int(tsf.max()) < SH
        f_arr = np.asarray(sp.col("c_f"))
        split_tensors[nm] = (
            to_t(sp.col("c_item")),
            to_t(tsf[sp.feed_of_row()]),
            to_t(f_arr[:, 4], np.float32),
            to_t(f_arr[:, 3], np.float32),
            to_t(tsf),
        )
    fmin = float(min(split_tensors["val"][2].min(), split_tensors["test"][2].min()))

    def cat_vt(idx: int) -> torch.Tensor:
        return torch.cat([split_tensors["val"][idx], split_tensors["test"][idx]])

    val_arr = sens(*split_tensors["val"][:4], cat_vt(0), cat_vt(1), cat_vt(2), cat_vt(3), cat_vt(4), fmin, names, col_idx, args.kn, args.kp, dev).cpu().numpy()
    te_arr = sens(*split_tensors["test"][:4], cat_vt(0), cat_vt(1), cat_vt(2), cat_vt(3), cat_vt(4), fmin, names, col_idx, args.kn, args.kp, dev).cpu().numpy()
    save_blk(os.path.join(args.cc, "val"), val_arr)
    save_blk(os.path.join(args.cc, "test"), te_arr)

    inv_dir = os.path.join(args.cc, "inval", "val")
    os.makedirs(inv_dir, exist_ok=True)
    inval_arr = sens(*split_tensors["val"][:4], *split_tensors["val"][:4], split_tensors["val"][4], fmin, names, col_idx, args.kn, args.kp, dev).cpu().numpy()
    save_blk(inv_dir, inval_arr)

    del split_tensors, val_arr, te_arr, inval_arr
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"val / test / inval done in {time.time() - t0:.1f}s", flush=True)

    if args.skip_train:
        return 0

    sp_tr = Split("train")
    tsf = np.asarray(sp_tr.col("ts"), dtype=np.int64)
    tsf = tsf - int(tsf.min())
    assert int(tsf.max()) < SH
    rng = np.random.default_rng(5)
    if args.rgrid:
        rfl = np.load(os.path.join(args.w, "train_rand_feeds.npy")).astype(bool)
        g_mask = rfl & (rng.random(sp_tr.n) < args.p / max(float(rfl.mean()), 1e-6))
    else:
        g_mask = rng.random(sp_tr.n) < args.p
    g_feeds = np.flatnonzero(g_mask)

    tr_out_dir = os.path.join(args.cc, args.tr_dir)
    mask_path = os.path.join(tr_out_dir, "uk_c_feeds.npy")
    if os.path.isfile(mask_path):
        mask = np.load(mask_path).astype(bool)
    else:
        mask = np.ones(sp_tr.n, dtype=bool)
    qf = np.flatnonzero(mask)
    if args.max_train_feeds > 0 and len(qf) > args.max_train_feeds:
        qf = qf[: args.max_train_feeds]
        mask = np.zeros(sp_tr.n, dtype=bool)
        mask[qf] = True

    rq, fq = rows_of(sp_tr, qf)
    rs, fs_ = rows_of(sp_tr, g_feeds)
    citem = sp_tr.col("c_item")
    c_f = sp_tr.col("c_f")
    fs_arr = np.asarray(c_f[rs])
    sen_t = (to_t(citem[rs]), to_t(tsf[fs_]), to_t(fs_arr[:, 4], np.float32), to_t(fs_arr[:, 3], np.float32), to_t(tsf[g_feeds]))
    os.makedirs(tr_out_dir, exist_ok=True)
    out = np.lib.format.open_memmap(
        os.path.join(tr_out_dir, f"{args.name}.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(len(rq), len(names)),
    )
    cov = 0
    for s0 in range(0, len(rq), args.chunk):
        r_sl = rq[s0 : s0 + args.chunk]
        f_sl = fq[s0 : s0 + args.chunk]
        fq_arr = np.asarray(c_f[r_sl])
        blk = sens(
            to_t(citem[r_sl]),
            to_t(tsf[f_sl]),
            to_t(fq_arr[:, 4], np.float32),
            to_t(fq_arr[:, 3], np.float32),
            *sen_t,
            fmin,
            names,
            col_idx,
            args.kn,
            args.kp,
            dev,
        ).cpu().numpy()
        out[s0 : s0 + len(r_sl)] = blk.astype(np.float16)
        cov += int(np.isfinite(blk[:, 0]).sum())
        if (s0 // args.chunk) % 5 == 0:
            print(f"  train rows {s0 + len(r_sl):,} / {len(rq):,} ({time.time() - t0:.1f}s)", flush=True)
    out.flush()
    with open(os.path.join(tr_out_dir, f"{args.name}_names.json"), "w", encoding="utf-8") as fp:
        json.dump(names, fp)
    np.save(os.path.join(tr_out_dir, f"{args.name}_feeds.npy"), mask)
    print(
        f"{args.tr_dir}/{args.name}.npy {out.shape}: sensor_feeds={len(g_feeds):,} (p={args.p:.3f}), "
        f"has-next={cov / max(len(rq), 1):.3f}; done in {time.time() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
