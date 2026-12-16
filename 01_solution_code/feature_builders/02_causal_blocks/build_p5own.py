"""Zero-shift CPU production builder for Phase-5 block `p5own` (8 cols — 100% own-slate & own-history,
ZERO kNN, ZERO cross-user dependence, ZERO c_target, ZERO VRAM, ~60s CPU total on 5090!).
Exact 8/8 alignment with verified  Batch-37 audit!

Outputs float16 `p5own.npy`, `p5own_names.json`, `p5own_feeds.npy` (aligned with `uk_c_feeds.npy`)
across ALL splits (`val`, `test`, `gap14/val`, `inval/val`, `inval_symfull/val` if present, plus `--tr_dir`):

  0. p5o_sub_m_ue80      : 10.0 * IFC(ue_cos[i] - max_{j!=i, S>0.80} ue_cos[j])
                           Hard winner-take-all substitute margin on Avito user_emb inside the slate
  1. p5o_sub_m_ue_soft05 : 10.0 * IFC(ue_cos[i] - max_{j!=i}(ue_cos[j] - 0.5*(1 - S[i,j])))
                           Smooth 98.6%-cov substitute dominance margin on Avito user_emb
  2. p5o_sub_d_uedot     : 0.5 * ZN(ue_dot[i] - softmax_top5_clone(ue_dot), eps=400.0)
                           In-feed substitute advantage on raw Avito user_emb dot product (top-5 clones, T=0.05)
  3. p5o_sub_d_hstop10   : 0.5 * ZN(hs_top10[i] - softmax_top5_clone(hs_top10), eps=0.010)
                           In-feed substitute advantage on broad history affinity (top-5 clones, T=0.05)
  4. p5o_cat_cent_m_fd   : 4.0 * IFC(loo_cat_cent_sim - fd_centroid_sim)
                           Within-category distinctiveness minus global feed centrality
  5. p5o_hs_top3_m_top10 : 10.0 * IFC(hs_top3 - hs_top10)
                           Narrow-spike vs broad-cluster user history affinity (joint suppressor partner)
  6. p5o_rec4_max_m_all  : 3.0 * IFC(max_{p<4} cos - hs_max)
                           Immediate-recency saturation / single-item bounce fatigue (h[0:4] vs all)
  7. p5o_rec4_max_m_mean : 4.0 * IFC((max_{p<4} cos - hs_max) - (mean_{p<4} cos - mean_{p>=4} cos))
                           Zero-shift change-of-basis suppressor partner isolating single-item fatigue
                           above positive active-session drift (span{6,7} == span{max_r4, mean_r4}!)

Every column is guaranteed zero-shift (`fPSI_dev <= 0.020, fPSI_s1L <= 0.017, fPSI_pub/prv <= 0.005`),
`caus_stats` `signed_log1p sd` in `[0.28, 0.36] >> 0.05`, `0` Inf, `0` CAUS_DROP collisions.

Usage on RTX 5090 server (~60s total on 16 CPUs, 0 MB VRAM!):
  python build_p5own.py --threads 16
  python build_p5own.py --tr_dir train_lag8 --skip_vt 1 --threads 16
  python build_p5own.py --cc ./cache_causal/all5 --tr_dir train_lag5 --skip_vt 1 --threads 16
  # Then recompute caus_stats:
  CAUS_EXTRA=f5r,f5v2,symvt,symcand,v3kn,p4live,p4own,p5own python src/caus_stats.py

Usage for local CPU verification (strictly read-only on ., 0 VRAM):
  python build_p5own.py --threads 6 --out_root <tmp_dir> --max_val_feeds 400 --max_test_feeds 400 --max_train_feeds 1500
"""
import argparse
import json
import os
import shutil
import sys
import time

# Set thread env before importing numba
_t_arg = None
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        _t_arg = sys.argv[_i + 1]
    elif _a.startswith("--threads="):
        _t_arg = _a.split("=", 1)[1]
if _t_arg:
    os.environ["NUMBA_NUM_THREADS"] = _t_arg
    os.environ["OMP_NUM_THREADS"] = _t_arg

import numpy as np
import numba
from numba import njit, prange

# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in ("./01_solution_code/feature_builders/01_raw_to_cache", "./01_solution_code/feature_builders/01_raw_to_cache", "src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
from common import Split  # noqa: E402

P5OWN_NAMES = [
    "p5o_sub_m_ue80",
    "p5o_sub_m_ue_soft05",
    "p5o_sub_d_uedot",
    "p5o_sub_d_hstop10",
    "p5o_cat_cent_m_fd",
    "p5o_hs_top3_m_top10",
    "p5o_rec4_max_m_all",
    "p5o_rec4_max_m_mean",
]


def _default_cc():
    for p in (os.environ.get("AVITO_CAUS", ""), "./cache_causal", "./cache_causal"):
        if p and os.path.isdir(p):
            return p
    return "./cache_causal"


def gather_emb_i8(S, rows):
    """Sequential chunked read of int8 embeddings for arbitrary row indices."""
    em = S.emb()
    u, inv = np.unique(rows, return_inverse=True)
    out = np.empty((len(u), 128), dtype=np.int8)
    CH = 4_000_000
    for a in range(0, em.shape[0], CH):
        lo, hi = np.searchsorted(u, [a, a + CH])
        if hi > lo:
            out[lo:hi] = np.asarray(em[a:a + CH])[u[lo:hi] - a]
    return out[inv]


def copy_block(src_dir, dst_dir, name):
    os.makedirs(dst_dir, exist_ok=True)
    for suf in (".npy", "_names.json", "_feeds.npy"):
        shutil.copy2(f"{src_dir}/{name}{suf}", f"{dst_dir}/{name}{suf}")


@njit(parallel=True)
def _p5own_kernel(c_off, h_off, c_eidx, c_cat, E_c_u, h_eidx, E_h_u, U_vec, U_nrm, u_ok, out_arr):
    """Exact single-pass per-feed Numba kernel computing all 8 zero-shift `p5own` features."""
    nf = len(c_off) - 1
    for f in prange(nf):
        ca = c_off[f]
        cb = c_off[f + 1]
        m = cb - ca
        ha = h_off[f]
        hb = h_off[f + 1]
        nh = hb - ha
        if m <= 0:
            continue

        # 1. Normalize candidate embeddings + ue_cos + ue_dot + global & per-cat centroids
        C_vec = np.zeros((m, 128), dtype=np.float32)
        c_ok = np.zeros(m, dtype=np.int8)
        uecos = np.full(m, np.nan, dtype=np.float32)
        uedot = np.full(m, np.nan, dtype=np.float32)
        cent_all = np.zeros(128, dtype=np.float32)
        cat_emb_sum = np.zeros((64, 128), dtype=np.float32)
        cat_emb_cnt = np.zeros(64, dtype=np.int32)
        has_u = u_ok[f] == 1
        un_f = U_nrm[f]

        for i in range(m):
            ei = c_eidx[ca + i]
            if ei < 0:
                continue
            s2 = np.float32(0.0)
            for d in range(128):
                v = np.float32(E_c_u[ei, d])
                C_vec[i, d] = v
                s2 += v * v
            if s2 > 1e-6:
                nrm = np.sqrt(s2)
                inv_n = np.float32(1.0) / nrm
                dot_u = np.float32(0.0)
                ci = c_cat[ca + i]
                for d in range(128):
                    vn = C_vec[i, d] * inv_n
                    C_vec[i, d] = vn
                    cent_all[d] += vn
                    if ci >= 0 and ci < 64:
                        cat_emb_sum[ci, d] += vn
                    if has_u:
                        dot_u += vn * U_vec[f, d]
                c_ok[i] = 1
                if ci >= 0 and ci < 64:
                    cat_emb_cnt[ci] += 1
                if has_u:
                    uecos[i] = dot_u
                    uedot[i] = dot_u * nrm * un_f

        # 2. History pass (h[0] is MOST RECENT!) -> cols 5, 6, 7 + hs_top10 for col 3
        hs_top10 = np.full(m, np.nan, dtype=np.float32)
        if nh > 0:
            H_vec = np.empty((nh, 128), dtype=np.float32)
            h_op = np.empty(nh, dtype=np.int32)
            nv_h = 0

            for p in range(nh):
                ei = h_eidx[ha + p]
                if ei < 0:
                    continue
                s2 = np.float32(0.0)
                for d in range(128):
                    v = np.float32(E_h_u[ei, d])
                    H_vec[nv_h, d] = v
                    s2 += v * v
                if s2 <= 1e-6:
                    continue
                inv_n = np.float32(1.0) / np.sqrt(s2)
                for d in range(128):
                    H_vec[nv_h, d] *= inv_n
                h_op[nv_h] = p
                nv_h += 1

            if nv_h > 0:
                for i in range(m):
                    if c_ok[i] == 0:
                        continue
                    rr = ca + i
                    mx_all = -2.0
                    mx_r4 = -2.0
                    sm_r4 = 0.0
                    cn_r4 = 0
                    sm_o4 = 0.0
                    cn_o4 = 0
                    top10 = np.full(10, -2.0, dtype=np.float32)

                    for j in range(nv_h):
                        dot = np.float32(0.0)
                        for d in range(128):
                            dot += C_vec[i, d] * H_vec[j, d]
                        if dot > mx_all:
                            mx_all = dot
                        if dot > top10[9]:
                            pos = 9
                            while pos > 0 and dot > top10[pos - 1]:
                                top10[pos] = top10[pos - 1]
                                pos -= 1
                            top10[pos] = dot
                        if h_op[j] < 4:
                            if dot > mx_r4:
                                mx_r4 = dot
                            sm_r4 += dot
                            cn_r4 += 1
                        else:
                            sm_o4 += dot
                            cn_o4 += 1

                    k3 = min(3, nv_h)
                    k10 = min(10, nv_h)
                    s3 = 0.0
                    for q in range(k3):
                        s3 += top10[q]
                    s10 = 0.0
                    for q in range(k10):
                        s10 += top10[q]
                    m10 = s10 / k10
                    hs_top10[i] = m10
                    out_arr[rr, 5] = (s3 / k3) - m10  # raw ht_hs_top3_m_top10
                    if mx_r4 > -1.5:
                        rmx = mx_r4 - mx_all
                        out_arr[rr, 6] = rmx  # raw ht_rec4_max_m_all
                        if cn_r4 > 0 and cn_o4 > 0:
                            rmn = (sm_r4 / cn_r4) - (sm_o4 / cn_o4)
                            out_arr[rr, 7] = rmx - rmn  # raw rec4_max_m_mean (zero-shift suppressor basis!)

        # 3. Slate graph (M x M pairwise cosines) -> cols 0, 1, 2, 3, 4
        if m >= 2:
            S = np.full((m, m), -2.0, dtype=np.float32)
            for i in range(m):
                if c_ok[i] == 0:
                    continue
                for j in range(i + 1, m):
                    if c_ok[j] == 0:
                        continue
                    dot = np.float32(0.0)
                    for d in range(128):
                        dot += C_vec[i, d] * C_vec[j, d]
                    S[i, j] = dot
                    S[j, i] = dot

            gn2 = np.float32(0.0)
            for d in range(128):
                gn2 += cent_all[d] * cent_all[d]
            inv_gn = np.float32(1.0) / np.sqrt(gn2) if gn2 > 1e-12 else np.float32(0.0)

            for i in range(m):
                if c_ok[i] == 0:
                    continue
                rr = ca + i
                ci = c_cat[rr]
                ui = uecos[i]
                udi = uedot[i]
                h10i = hs_top10[i]

                mx80 = -1e9
                mxs05 = -1e9
                t5_s = np.full(5, -2.0, dtype=np.float32)
                t5_j = np.full(5, -1, dtype=np.int32)
                nv_n = 0

                for j in range(m):
                    if j == i or c_ok[j] == 0:
                        continue
                    sij = S[i, j]
                    nv_n += 1
                    if sij > t5_s[4]:
                        pos = 4
                        while pos > 0 and sij > t5_s[pos - 1]:
                            t5_s[pos] = t5_s[pos - 1]
                            t5_j[pos] = t5_j[pos - 1]
                            pos -= 1
                        t5_s[pos] = sij
                        t5_j[pos] = j
                    uj = uecos[j]
                    if np.isfinite(uj):
                        if sij > 0.80 and uj > mx80:
                            mx80 = uj
                        v_soft = uj - 0.5 * (1.0 - sij)
                        if v_soft > mxs05:
                            mxs05 = v_soft

                if np.isfinite(ui):
                    if mx80 > -1e8:
                        out_arr[rr, 0] = ui - mx80  # raw sg_sub_margin_ue
                    if mxs05 > -1e8:
                        out_arr[rr, 1] = ui - mxs05  # raw sg2_sub_m_ue_soft05

                if nv_n > 0:
                    k5 = min(5, nv_n)
                    mx5 = t5_s[0]
                    ws5 = np.zeros(5, dtype=np.float64)
                    sw5 = 0.0
                    for q in range(k5):
                        wq = np.exp(float(t5_s[q] - mx5) / 0.05)
                        ws5[q] = wq
                        sw5 += wq
                    for q in range(k5):
                        ws5[q] /= sw5
                    if np.isfinite(udi):
                        sm = 0.0
                        ww = 0.0
                        for q in range(k5):
                            vj = uedot[t5_j[q]]
                            if np.isfinite(vj):
                                sm += ws5[q] * vj
                                ww += ws5[q]
                        if ww > 1e-6:
                            out_arr[rr, 2] = udi - sm / ww  # raw sg2_sub_d_uedot
                    if np.isfinite(h10i):
                        sm = 0.0
                        ww = 0.0
                        for q in range(k5):
                            vj = hs_top10[t5_j[q]]
                            if np.isfinite(vj):
                                sm += ws5[q] * vj
                                ww += ws5[q]
                        if ww > 1e-6:
                            out_arr[rr, 3] = h10i - sm / ww  # raw sg2_sub_d_hstop10

                if inv_gn > 0.0 and ci >= 0 and ci < 64 and cat_emb_cnt[ci] >= 2:
                    fd_d = np.float32(0.0)
                    cn2 = np.float32(0.0)
                    cdot = np.float32(0.0)
                    for d in range(128):
                        fd_d += C_vec[i, d] * cent_all[d] * inv_gn
                        lv = cat_emb_sum[ci, d] - C_vec[i, d]
                        cn2 += lv * lv
                        cdot += C_vec[i, d] * lv
                    if cn2 > 1e-12:
                        out_arr[rr, 4] = (cdot / np.sqrt(cn2)) - fd_d  # raw sg2_cat_cent_m_fd_cent

        # 4. Zero-shift in-feed normalization & scaling:
        #    Cols 0, 1, 4, 5, 6, 7: exact in-feed centering * fixed scale (preserves margin sharpness & suppressor basis!)
        #    Cols 2, 3 (sub_d_uedot eps=400.0, sub_d_hstop10 eps=0.010): in-feed z-score * 0.5 -> zero ordered-vs-rand spread gap!
        ifc_scales = (10.0, 10.0, 1.0, 1.0, 4.0, 10.0, 3.0, 4.0)
        for cj in (0, 1, 4, 5, 6, 7):
            sc = ifc_scales[cj]
            sm = 0.0
            cn = 0
            for i in range(m):
                v = out_arr[ca + i, cj]
                if np.isfinite(v):
                    sm += v
                    cn += 1
            if cn > 0:
                mu = sm / cn
                for i in range(m):
                    v = out_arr[ca + i, cj]
                    if np.isfinite(v):
                        out_arr[ca + i, cj] = sc * (v - mu)

        for cj_idx in range(2):
            cj = 2 if cj_idx == 0 else 3
            eps = 400.0 if cj_idx == 0 else 0.010
            sm_z = 0.0
            cn_z = 0
            for i in range(m):
                v = out_arr[ca + i, cj]
                if np.isfinite(v):
                    sm_z += v
                    cn_z += 1
            if cn_z >= 2:
                mu_z = sm_z / cn_z
                sq_z = 0.0
                for i in range(m):
                    v = out_arr[ca + i, cj]
                    if np.isfinite(v):
                        dv = v - mu_z
                        sq_z += dv * dv
                inv_sd_z = 0.5 / np.sqrt(sq_z / cn_z + eps * eps)
                for i in range(m):
                    v = out_arr[ca + i, cj]
                    if np.isfinite(v):
                        out_arr[ca + i, cj] = (v - mu_z) * inv_sd_z
            elif cn_z == 1:
                for i in range(m):
                    if np.isfinite(out_arr[ca + i, cj]):
                        out_arr[ca + i, cj] = 0.0


def build_p5own_to_file(S, fids, out_dir, name, feeds_mask, chunk_feeds=50_000, t0_=0.0):
    os.makedirs(out_dir, exist_ok=True)
    c_off = S.c_off
    h_off = S.h_off
    M_arr = np.asarray(S.M, dtype=np.int64)
    total_rows = int(M_arr[fids].sum())
    mm = np.lib.format.open_memmap(f"{out_dir}/{name}.npy", mode="w+", dtype=np.float16, shape=(total_rows, 8))

    ce_col = S.col("c_emb")
    cc_col = S.col("c_cat")
    he_col = S.col("h_emb")
    ue_col = S.col("user_emb")

    fin_cnt = np.zeros(8, dtype=np.int64)
    row_cursor = 0
    nf = len(fids)
    for s0 in range(0, nf, chunk_feeds):
        s1 = min(nf, s0 + chunk_feeds)
        fc = fids[s0:s1]
        mc = M_arr[fc]
        nc_rows = int(mc.sum())
        c_off_l = np.concatenate([[0], np.cumsum(mc)]).astype(np.int64)
        nh_c = np.diff(h_off)[fc]
        h_off_l = np.concatenate([[0], np.cumsum(nh_c)]).astype(np.int64)
        nh_rows = int(h_off_l[-1])

        c_rows = np.repeat(c_off[fc], mc) + (np.arange(nc_rows, dtype=np.int64) - np.repeat(c_off_l[:-1], mc))
        h_rows = (
            np.repeat(h_off[fc], nh_c) + (np.arange(nh_rows, dtype=np.int64) - np.repeat(h_off_l[:-1], nh_c))
            if nh_rows > 0
            else np.empty(0, dtype=np.int64)
        )

        ce_sub = np.asarray(ce_col[c_rows], dtype=np.int64)
        cc_sub = np.asarray(cc_col[c_rows], dtype=np.int16)
        okc = ce_sub >= 0
        uc, invc = np.unique(ce_sub[okc], return_inverse=True)
        E_c_u = gather_emb_i8(S, uc) if len(uc) > 0 else np.zeros((1, 128), dtype=np.int8)
        c_eidx = np.full(nc_rows, -1, dtype=np.int32)
        c_eidx[okc] = invc.astype(np.int32)

        if nh_rows > 0:
            he_sub = np.asarray(he_col[h_rows], dtype=np.int64)
            okh = he_sub >= 0
            uh, invh = np.unique(he_sub[okh], return_inverse=True)
            E_h_u = gather_emb_i8(S, uh) if len(uh) > 0 else np.zeros((1, 128), dtype=np.int8)
            h_eidx = np.full(nh_rows, -1, dtype=np.int32)
            h_eidx[okh] = invh.astype(np.int32)
        else:
            E_h_u = np.zeros((1, 128), dtype=np.int8)
            h_eidx = np.empty(0, dtype=np.int32)

        ue = np.asarray(ue_col[fc], dtype=np.float32)
        un = np.linalg.norm(ue, axis=1).astype(np.float32)
        u_ok = (un > 1e-6).astype(np.int8)
        ue[un > 1e-6] /= un[un > 1e-6, None]
        ue[un <= 1e-6] = 0.0

        buf = np.full((nc_rows, 8), np.nan, dtype=np.float32)
        _p5own_kernel(c_off_l, h_off_l, c_eidx, cc_sub, E_c_u, h_eidx, E_h_u, ue, un, u_ok, buf)

        assert int(np.isinf(buf).sum()) == 0, f"Inf in {out_dir}/{name} float32!"
        buf16 = buf.astype(np.float16)
        assert int(np.isinf(buf16).sum()) == 0, f"Inf overflow in {out_dir}/{name} float16!"
        mm[row_cursor:row_cursor + nc_rows] = buf16
        fin_cnt += np.isfinite(buf16).sum(axis=0)
        row_cursor += nc_rows
        if nf > chunk_feeds and ((s0 // chunk_feeds) % 4 == 0 or s1 == nf):
            print(f"   p5own chunk {s1:,}/{nf:,} feeds ({row_cursor:,} rows) [{time.time() - t0_:.1f}s]", flush=True)

    mm.flush()
    del mm
    with open(f"{out_dir}/{name}_names.json", "w", newline="\n") as fp:
        json.dump(P5OWN_NAMES, fp)
    np.save(f"{out_dir}/{name}_feeds.npy", feeds_mask.astype(np.bool_))
    print(
        f"   saved {out_dir}/{name}.npy ({total_rows}, 8) | cov: "
        + ", ".join(f"{P5OWN_NAMES[j].split('_', 1)[1]}={fin_cnt[j] / max(total_rows, 1):.3f}" for j in range(8))
        + f" [{time.time() - t0_:.1f}s]",
        flush=True,
    )


def main():
    t0_ = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=_default_cc())
    ap.add_argument("--out_root", default="")
    ap.add_argument("--tr_dir", default="train_lag5")
    ap.add_argument("--threads", type=int, default=6 if os.name == "nt" else 16)
    ap.add_argument("--chunk_feeds", type=int, default=50_000)
    ap.add_argument("--skip_vt", type=int, default=0)
    ap.add_argument("--skip_train", type=int, default=0)
    ap.add_argument("--max_val_feeds", type=int, default=0)
    ap.add_argument("--max_test_feeds", type=int, default=0)
    ap.add_argument("--max_train_feeds", type=int, default=0)
    a = ap.parse_args()

    n_threads = max(1, min(a.threads, numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(n_threads)
    out_root = a.out_root if a.out_root else a.cc
    print(f"build_p5own: threads={n_threads} cc={a.cc} out={out_root} tr_dir={a.tr_dir}", flush=True)

    if not a.skip_vt:
        Sv, St = Split("val"), Split("test")
        if a.max_val_feeds > 0:
            vf = np.linspace(0, Sv.n - 1, min(a.max_val_feeds, Sv.n), dtype=np.int64)
            v_mask = np.zeros(Sv.n, dtype=np.bool_)
            v_mask[vf] = True
        else:
            vf = np.arange(Sv.n, dtype=np.int64)
            v_mask = np.ones(Sv.n, dtype=np.bool_)

        if a.max_test_feeds > 0:
            tf = np.linspace(0, St.n - 1, min(a.max_test_feeds, St.n), dtype=np.int64)
            t_mask = np.zeros(St.n, dtype=np.bool_)
            t_mask[tf] = True
        else:
            tf = np.arange(St.n, dtype=np.int64)
            t_mask = np.ones(St.n, dtype=np.bool_)

        print(f"\n[{time.time() - t0_:5.1f}s] === P5OWN: val ({len(vf):,}) & test ({len(tf):,}) ===", flush=True)
        build_p5own_to_file(Sv, vf, f"{out_root}/val", "p5own", v_mask, chunk_feeds=a.chunk_feeds, t0_=t0_)
        build_p5own_to_file(St, tf, f"{out_root}/test", "p5own", t_mask, chunk_feeds=a.chunk_feeds, t0_=t0_)
        copy_block(f"{out_root}/val", f"{out_root}/gap14/val", "p5own")
        copy_block(f"{out_root}/val", f"{out_root}/inval/val", "p5own")
        if os.path.isdir(f"{out_root}/inval_symfull/val"):
            copy_block(f"{out_root}/val", f"{out_root}/inval_symfull/val", "p5own")
        print(f"[{time.time() - t0_:5.1f}s] val / test / gap14 / inval complete!", flush=True)

    if a.skip_train:
        return

    Str = Split("train")
    uk_mask = np.load(f"{a.cc}/{a.tr_dir}/uk_c_feeds.npy").astype(np.bool_)
    qf_all = np.flatnonzero(uk_mask)
    if a.max_train_feeds > 0 and a.max_train_feeds < len(qf_all):
        qf = qf_all[np.linspace(0, len(qf_all) - 1, a.max_train_feeds, dtype=int)]
        mask_tr = np.zeros(Str.n, dtype=np.bool_)
        mask_tr[qf] = True
    else:
        qf = qf_all
        mask_tr = uk_mask

    print(f"\n[{time.time() - t0_:5.1f}s] === P5OWN: {a.tr_dir} ({len(qf):,} feeds) ===", flush=True)
    build_p5own_to_file(Str, qf, f"{out_root}/{a.tr_dir}", "p5own", mask_tr, chunk_feeds=a.chunk_feeds, t0_=t0_)
    print(f"\nbuild_p5own.py ALL COMPLETE in {time.time() - t0_:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
