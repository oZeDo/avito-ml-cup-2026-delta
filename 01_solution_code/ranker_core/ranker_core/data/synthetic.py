"""Fast (< 1.5s) realistic mini-Avito synthetic workspace generator for tests & smoke runs.

Builds a complete on-disk dataset matching the exact production directory layout,
file dtypes, block schemas (including exact ``BASE_CORE_BLOCKS + CAUS_246`` real
column names, ``F5V2_TRIO``, ``BD_ALWAYS_15``, ``CAUS_DROP_DEFAULT``), behavioral
manifold with ``manifest.json`` (``gamma=1.5``), extra features (``exact_i2i``),
distillation teacher logits, and PyArrow ``sample_submission.parquet``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..core.types import BASE_CORE_BLOCKS, BLOCK_DIMS, CAUS_246

# Exact production column names (117 base core kept after CAUS_DROP_DEFAULT + exact extra widths).
SYNTHETIC_BLOCK_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "uk_c": (
        "uk_h_n", "uk_h_mean", "uk_h_max", "uk_h_top5", "uk_h_cent", "uk_h_kern", "uk_h_cnt50",
        "uk_hv1_n", "uk_hv1_mean", "uk_hv1_max", "uk_hv2_n", "uk_hv2_mean", "uk_hv2_max",
        "uk_hvo_n", "uk_hvo_mean", "uk_hvo_max", "uk_hd_n", "uk_hd_mean", "uk_hd_max", "uk_hd_cent",
        "uk_c_n", "uk_c_mean", "uk_c_max", "uk_c_top3", "uk_c_cent",
        "uk_s_n", "uk_s_mean", "uk_s_max", "uk_s_top5", "uk_s_cent",
        "uk_kctr10", "uk_kctr04", "uk_c_m_s", "uk_cent_c_m_s", "uk_h_m_s", "uk_cent_h_m_s",
    ),
    "oc_c": (
        "oc_all_sum", "oc_all_nsum", "oc_all_nmax", "oc_d_sum", "oc_d_nsum", "oc_d_nmax",
        "oc_w3_sum", "oc_w3_nsum", "oc_w3_nmax", "oc_fwd_sum", "oc_fwd_nsum", "oc_fwd_nmax",
        "oc_all_rec", "oc_d_rec", "oc_aa", "oc_bm25", "oc_cmax", "oc_csum", "oc_nz",
        "oc_nzshare", "oc_first", "oc_n3", "oc_n10", "oc_qdeep", "oc_occ", "oc_used",
        "oc_tdeep", "oc_hlen",
    ),
    "fs_c": (
        "it_imp_all", "it_imp_7d", "it_imp_3d", "it_imp_1d",
        "it_clk_all", "it_clk_7d", "it_clk_3d", "it_clk_1d",
        "it_skip_all", "it_skip_7d", "it_ctr_all", "it_ctr_7d", "it_ctr_3d",
        "it_ctrs_all", "it_ctrs_7d", "it_imp_3d_share", "lab_stale_d",
        "ih_all", "ih_7d", "ih_3d", "ih_1d",
        "ih_et0", "ih_et1", "ih_et2", "ih_et3", "ih_et4", "ih_et5", "ih_et6", "ih_et7",
        "ih_es1", "ih_es2", "ih_es3", "ih_es4", "ih_es5",
        "ih_deep_share", "ih_per_imp",
        "up_nfeeds_any", "up_dt_any_h", "up_nfeeds_tr", "up_imp_tr", "up_clk_tr", "up_ctr_tr",
        "up_cat_imp", "up_cat_clk", "up_cat_ctr", "up_it_cnt", "up_it_dt_h", "up_it_flag", "u_known",
    ),
    "tm_c": (
        "tm_c_n", "tm_vt_n1d", "tm_vt_n3d", "tm_c_first_d", "tm_c_last_h", "tm_c_span_d",
        "tm_h_first_d", "tm_h_last_h", "tm_h_span_d", "tm_any_first_d",
        "tm_c_rate", "tm_h_rate", "tm_vt_n", "tm_hvt_n",
    ),
    "f5r": (
        "f5n_d", "f5n_dt", "f5n_rel", "f5p_d", "f5p_dt", "f5p_rel",
        "f5l_d", "f5l_dt", "f5max_d", "f5min_d",
        "f5_nlater", "f5_nearlier", "f5n_up_s", "f4n_d", "f5n_slope",
        "f5_atmin", "f5n_frommin", "f5n2_d", "fa_6h", "fa_24h", "fa_48h", "fa_total",
    ),
    "f5v2": (
        "f5v2_comb_sgn_nofut", "f5v2_comb_pd_nofut", "f5v2_tr_trend",
        "f5v2_stay_floor", "f5v2_leave_floor", "f5v2_eq_gt6", "f5v2_f5_ceil",
    ),
    "symvt": (
        "sym_any_all", "sym_clk_all", "sym_deep_all", "sym_top8_all", "sym_top32_all",
        "sym_loc_all", "sym_loc_top32", "sym_clk_ratio", "sym_deep_ratio",
        "sym_oc_cnt", "sym_oc_w", "sym_oc_aa", "sym_oc_max",
        "sym_uka_mx", "sym_uka_k10", "sym_uka_cent",
    ),
    "symcand": (
        "sc_dead_loc14k", "sc_dead_loc14k_allh", "sc_pers_ctr", "sc_cand_f2z_mean",
    ),
    "v3kn": (
        "v3kn_cos1_gap", "v3kn_cos32_gap", "v3kn_n90", "v3kn_lpos_c", "v3kn_top15_x10", "v3kn_limp",
        "v3kn_vt_cos1_gap", "v3kn_vt_cos32_gap", "v3kn_vt_n90", "v3kn_vt_f4", "v3kn_f1_tr", "v3kn_f3_tr",
    ),
    "p4live": (
        "p4l_dp2_ldeep", "p4l_ukcl_hmc_max", "p4l_ukcl_hmc_wcos",
        "p4l_ukcl_c_wcos", "p4l_fc2_cos32_gap", "p4l_sym_et9",
    ),
    "p4own": (
        "p4o_uh_cos_sc_top3", "p4o_uh_argmax_deep", "p4o_uh_cos_sc_m_dc",
        "p4o_fd_centroid_sim", "p4o_hs_max_et2", "p4o_hs_max_et3",
    ),
    "p5own": (
        "p5o_sub_m_ue80", "p5o_sub_m_ue_soft05", "p5o_sub_d_uedot", "p5o_sub_d_hstop10",
        "p5o_cat_cent_m_fd", "p5o_hs_top3_m_top10", "p5o_rec4_max_m_all", "p5o_rec4_max_m_mean",
    ),
    "p6zero": (
        "p6z_mk_h0_et1", "p6z_am_crun", "p6z_am_nxt_m_prv", "p6z_orth_cat_es0",
        "p6z_orth_glob_es0", "p6z_am_aft_m_bef", "p6z_cat_ctr_prior", "p6z_agree_f5_ue",
    ),
    "prehist": tuple(f"prehist_{i}" for i in range(BLOCK_DIMS["prehist"])),
    "seqar": tuple(f"seqar_{i}" for i in range(BLOCK_DIMS["seqar"])),
    "rf_split": tuple(f"rf_split_{i}" for i in range(BLOCK_DIMS["rf_split"])),
}


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(obj, fp, indent=2)


def _write_bin(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(arr).tofile(path)


def _write_split(
    *,
    cache_dir: Path,
    raw_dir: Path,
    split_name: str,
    n_feeds: int,
    day_range: Tuple[int, int],
    base_ts_utc: int,
    item_emb_pool: np.ndarray,
    rng: np.random.Generator,
    user_ids: np.ndarray,
    feed_id_start: int,
    has_target: bool,
    has_pos: bool,
) -> Dict[str, Any]:
    sdir = cache_dir / split_name
    sdir.mkdir(parents=True, exist_ok=True)
    n_items = int(item_emb_pool.shape[0])

    M = rng.integers(8, 25, size=n_feeds, dtype=np.int32)
    H = rng.integers(4, 20, size=n_feeds, dtype=np.int32)
    n_cands = int(M.sum())
    n_hist = int(H.sum())

    # Spread feeds evenly across day_range so all day buckets (d<=4, 5..9, 10..13, val d0/d1) are covered.
    d_lo, d_hi = day_range
    days = np.linspace(d_lo, d_hi, num=n_feeds, dtype=np.int64)
    hours = rng.integers(0, 24, size=n_feeds, dtype=np.int64)
    ts = (base_ts_utc + days * 86400 + hours * 3600 + rng.integers(0, 3600, size=n_feeds)).astype(np.int32)
    feed_id = np.arange(feed_id_start, feed_id_start + n_feeds, dtype=np.int32)
    user_emb = rng.integers(-64, 65, size=(n_feeds, 128), dtype=np.int8)

    c_item = rng.integers(0, n_items, size=n_cands, dtype=np.int32)
    c_emb = c_item.copy()
    c_cat = rng.integers(1, 32, size=n_cands, dtype=np.int8)
    c_f = rng.normal(0.0, 1.0, size=(n_cands, 5)).astype(np.float32)

    h_item = rng.integers(0, n_items, size=n_hist, dtype=np.int32)
    h_emb = h_item.copy()
    miss_h = rng.random(n_hist) < 0.10
    h_emb[miss_h] = -1
    h_cat = rng.integers(1, 32, size=n_hist, dtype=np.int8)
    h_et = rng.integers(0, 8, size=n_hist, dtype=np.int8)
    h_es = rng.integers(0, 6, size=n_hist, dtype=np.int8)

    c_off = np.zeros(n_feeds + 1, dtype=np.int64)
    np.cumsum(M, out=c_off[1:])

    c_target = None
    c_pos = None
    if has_target:
        c_target = np.zeros(n_cands, dtype=np.int8)
        for f in range(n_feeds):
            a, b = int(c_off[f]), int(c_off[f + 1])
            m = b - a
            if m <= 0:
                continue
            # Correlated synthetic click signal so smoke models can learn non-trivial NDCG.
            ce_f = item_emb_pool[c_emb[a:b]].astype(np.float32)
            ue_f = user_emb[f].astype(np.float32)
            logits = 0.6 * c_f[a:b, 0] + 0.0005 * (ce_f @ ue_f) + rng.normal(0.0, 0.5, size=m)
            n_pos = min(max(1, int(rng.integers(1, 4))), max(1, m - 2))
            top_idx = np.argsort(-logits)[:n_pos]
            c_target[a + top_idx] = 1

    if has_pos:
        c_pos = np.empty(n_cands, dtype=np.int16)
        for f in range(n_feeds):
            a, b = int(c_off[f]), int(c_off[f + 1])
            c_pos[a:b] = np.arange(b - a, dtype=np.int16)

    # Write flat binary columns matching production SplitStore schema.
    _write_json(sdir / "meta.json", {"feeds": int(n_feeds), "cands": n_cands, "hist": n_hist})
    _write_bin(sdir / "M.i32", M)
    _write_bin(sdir / "H.i32", H)
    _write_bin(sdir / "feed_id.i32", feed_id)
    _write_bin(sdir / "user_id.i32", user_ids.astype(np.int32))
    _write_bin(sdir / "ts.i32", ts)
    _write_bin(sdir / "user_emb.i8", user_emb)
    _write_bin(sdir / "c_item.i32", c_item)
    _write_bin(sdir / "c_emb.i32", c_emb)
    _write_bin(sdir / "c_cat.i8", c_cat)
    _write_bin(sdir / "c_f.f32", c_f)
    _write_bin(sdir / "h_item.i32", h_item)
    _write_bin(sdir / "h_emb.i32", h_emb)
    _write_bin(sdir / "h_cat.i8", h_cat)
    _write_bin(sdir / "h_et.i8", h_et)
    _write_bin(sdir / "h_es.i8", h_es)
    if c_target is not None:
        _write_bin(sdir / "c_target.i8", c_target)
    if c_pos is not None:
        _write_bin(sdir / "c_pos.i16", c_pos)

    # Write item_embeddings/data.memmap + data.meta
    emb_dir = raw_dir / split_name / "item_embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    _write_bin(emb_dir / "data.memmap", item_emb_pool)
    _write_json(
        emb_dir / "data.meta",
        {"dtype": "int8", "shape": [int(item_emb_pool.shape[0]), int(item_emb_pool.shape[1])], "order": "C"},
    )

    return {
        "M": M,
        "H": H,
        "c_off": c_off,
        "feed_id": feed_id,
        "c_item": c_item,
        "days": days,
        "n_cands": n_cands,
        "n_hist": n_hist,
    }


def _write_causal_dir(
    out_dir: Path,
    feed_mask: np.ndarray,
    n_rows: int,
    blocks: Tuple[str, ...],
    rng: np.random.Generator,
    scale_shift: float = 0.0,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for blk in blocks:
        cols = SYNTHETIC_BLOCK_COLUMNS[blk]
        _write_json(out_dir / f"{blk}_names.json", list(cols))
        np.save(out_dir / f"{blk}_feeds.npy", feed_mask.astype(np.bool_))
        arr = rng.normal(scale_shift, 1.0, size=(n_rows, len(cols))).astype(np.float32)
        if n_rows > 0 and len(cols) > 0:
            # Sprinkle ~3% realistic NaNs to test missingness handling.
            nan_mask = rng.random(arr.shape) < 0.03
            arr[nan_mask] = np.nan
        np.save(out_dir / f"{blk}.npy", arr)


def build_synthetic_workspace(
    root_dir: Union[str, Path],
    n_train: int = 96,
    n_val: int = 48,
    n_test: int = 48,
    seed: int = 42,
    include_causal: bool = True,
    include_beh: bool = True,
    include_extra: bool = True,
    include_teacher: bool = True,
) -> Dict[str, Any]:
    """Create a complete mini-Avito dataset on disk in ``< 1.5s`` for tests and smoke runs.

    Layout created under ``root_dir``:
      - ``cache/{train,val,test}/``
      - ``competition/{train,val,test}/item_embeddings/{data.memmap,data.meta}``
      - ``sample_submission.parquet``
      - ``work/{train_rand_feeds.npy, train_s1_feeds.npy, teacher.npy}``
      - ``cache_causal/{train_lag5, train_lag8, val, gap14/val, inval/val, test}``
      - ``cache_beh64_v2/{beh_*_{emb,items,deg}.npy, manifest.json (gamma=1.5)}``
      - ``exact_i2i/{exact_i2i_{train,train_lag5,val_L,val_G,val_P,val_PrealOLD,val_PrealGAP,test}.npy}``
    """
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    cache_dir = root / "cache"
    raw_dir = root / "competition"
    work_dir = root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(seed))
    n_items = max(512, int((n_train + n_val + n_test) * 4))
    item_emb_pool = rng.integers(-120, 121, size=(n_items, 128), dtype=np.int8)

    # Align base timestamp to 2026-09-06 00:00:00 MSK (UTC+3).
    base_ts_utc = 1788642000

    # Users: ~5% anonymous (0), plus deliberate repeat users in val & val-test overlap to test clean_val_mask.
    tr_users = rng.integers(1, max(20, n_train // 2), size=n_train, dtype=np.int32)
    tr_users[rng.random(n_train) < 0.05] = 0

    va_users = np.arange(10_000, 10_000 + n_val, dtype=np.int32)
    if n_val >= 6:
        va_users[0] = 0
        va_users[2] = va_users[1]  # duplicate user in val -> earlier feed excluded by clean_val_mask
    te_users = np.arange(20_000, 20_000 + n_test, dtype=np.int32)
    if n_val >= 6 and n_test >= 4:
        te_users[0] = 0
        te_users[1] = va_users[3]  # val user appearing in test -> excluded by clean_val_mask

    tr_info = _write_split(
        cache_dir=cache_dir,
        raw_dir=raw_dir,
        split_name="train",
        n_feeds=n_train,
        day_range=(0, 13),
        base_ts_utc=base_ts_utc,
        item_emb_pool=item_emb_pool,
        rng=rng,
        user_ids=tr_users,
        feed_id_start=1,
        has_target=True,
        has_pos=True,
    )
    va_info = _write_split(
        cache_dir=cache_dir,
        raw_dir=raw_dir,
        split_name="val",
        n_feeds=n_val,
        day_range=(14, 15),
        base_ts_utc=base_ts_utc,
        item_emb_pool=item_emb_pool,
        rng=rng,
        user_ids=va_users,
        feed_id_start=100_001,
        has_target=True,
        has_pos=False,
    )
    te_info = _write_split(
        cache_dir=cache_dir,
        raw_dir=raw_dir,
        split_name="test",
        n_feeds=n_test,
        day_range=(16, 18),
        base_ts_utc=base_ts_utc,
        item_emb_pool=item_emb_pool,
        rng=rng,
        user_ids=te_users,
        feed_id_start=200_001,
        has_target=False,
        has_pos=False,
    )

    # sample_submission.parquet matching test split candidate rows exactly.
    sub_path = root / "sample_submission.parquet"
    te_feed_of_row = np.repeat(te_info["feed_id"], te_info["M"]).astype(np.int32)
    tbl = pa.table(
        {
            "feed_id": pa.array(te_feed_of_row, type=pa.int32()),
            "item_id": pa.array(te_info["c_item"].astype(np.int32), type=pa.int32()),
            "score": pa.array(np.zeros(te_info["n_cands"], dtype=np.float32), type=pa.float32()),
        }
    )
    pq.write_table(tbl, sub_path)

    # work/ metadata: train_rand_feeds.npy, train_s1_feeds.npy, optional teacher.npy
    rand_mask = rng.random(n_train) < 0.25
    if n_train > 0 and not rand_mask.any():
        rand_mask[0] = True
    # Ensure at least a couple of randomized feeds on days >= 5.
    d5_idx = np.flatnonzero(tr_info["days"] >= 5)
    if len(d5_idx) >= 2:
        rand_mask[d5_idx[:2]] = True
    np.save(work_dir / "train_rand_feeds.npy", rand_mask.astype(np.bool_))

    s1_count = max(1, len(d5_idx) // 6) if len(d5_idx) > 0 else 0
    s1_feeds = np.sort(rng.choice(d5_idx, size=s1_count, replace=False)).astype(np.int64) if s1_count > 0 else np.zeros(0, dtype=np.int64)
    np.save(work_dir / "train_s1_feeds.npy", s1_feeds)

    teacher_path = work_dir / "teacher.npy"
    if include_teacher:
        teacher_logits = rng.normal(0.0, 1.5, size=tr_info["n_cands"]).astype(np.float32)
        if tr_info["n_cands"] > 10:
            teacher_logits[:3] = np.nan
        np.save(teacher_path, teacher_logits)

    # cache_causal/
    causal_root = root / "cache_causal"
    all_blocks: Tuple[str, ...] = BASE_CORE_BLOCKS + CAUS_246
    regime_roots: Dict[str, str] = {}
    if include_causal:
        tr_d5_mask = tr_info["days"] >= 5
        tr_d5_rows = int(np.where(tr_d5_mask, tr_info["M"], 0).sum())
        va_all_mask = np.ones(n_val, dtype=np.bool_)
        te_all_mask = np.ones(n_test, dtype=np.bool_)

        _write_causal_dir(causal_root / "train_lag5", tr_d5_mask, tr_d5_rows, all_blocks, rng, scale_shift=0.0)
        _write_causal_dir(causal_root / "train_lag8", tr_d5_mask, tr_d5_rows, all_blocks, rng, scale_shift=0.05)
        _write_causal_dir(causal_root / "val", va_all_mask, va_info["n_cands"], all_blocks, rng, scale_shift=0.0)
        _write_causal_dir(causal_root / "gap14" / "val", va_all_mask, va_info["n_cands"], all_blocks, rng, scale_shift=0.02)
        _write_causal_dir(causal_root / "inval" / "val", va_all_mask, va_info["n_cands"], all_blocks, rng, scale_shift=-0.02)
        _write_causal_dir(causal_root / "test", te_all_mask, te_info["n_cands"], all_blocks, rng, scale_shift=0.01)

        regime_roots = {
            "train": (causal_root / "train_lag5").as_posix(),
            "train_lag5": (causal_root / "train_lag5").as_posix(),
            "train_lag8": (causal_root / "train_lag8").as_posix(),
            "L": (causal_root / "val").as_posix(),
            "G": (causal_root / "gap14" / "val").as_posix(),
            "P": (causal_root / "inval" / "val").as_posix(),
            "PrealOLD": (causal_root / "inval" / "val").as_posix(),
            "PrealGAP": (causal_root / "inval" / "val").as_posix(),
            "test": (causal_root / "test").as_posix(),
        }

    # cache_beh64_v2/
    beh_dir = root / "cache_beh64_v2"
    if include_beh:
        beh_dir.mkdir(parents=True, exist_ok=True)
        beh_dim = 64
        manifest_regimes: Dict[str, Any] = {}
        for rname, cov in (
            ("beh_tr_d0_4", 0.55),
            ("beh_tr_d0_8", 0.70),
            ("beh_val_G", 0.80),
            ("beh_val_P", 0.75),
            ("beh_test", 0.85),
        ):
            n_b = max(16, int(round(n_items * cov)))
            items = np.sort(rng.choice(n_items, size=n_b, replace=False)).astype(np.int32)
            raw_v = rng.normal(0.0, 1.0, size=(n_b, beh_dim)).astype(np.float32)
            raw_v /= np.maximum(np.linalg.norm(raw_v, axis=-1, keepdims=True), 1e-6)
            emb_i8 = np.clip(np.rint(raw_v * 127.0), -127, 127).astype(np.int8)
            emb_i8[0] = 0  # exercise zero-norm OOV guard
            deg = rng.uniform(1.0, 40.0, size=n_b).astype(np.float16)
            np.save(beh_dir / f"{rname}_items.npy", items)
            np.save(beh_dir / f"{rname}_emb.npy", emb_i8)
            np.save(beh_dir / f"{rname}_deg.npy", deg)
            manifest_regimes[rname] = {
                "regime": rname,
                "dim": beh_dim,
                "gamma": 1.5,
                "ni": n_b,
                "zero_target_guarantee": True,
            }
        _write_json(beh_dir / "manifest.json", {"regimes": manifest_regimes})

    # exact_i2i/
    extra_dir = root / "exact_i2i"
    extra_dim = 16
    if include_extra:
        extra_dir.mkdir(parents=True, exist_ok=True)
        np.save(extra_dir / "exact_i2i_train.npy", rng.normal(0.0, 1.0, size=(tr_info["n_cands"], extra_dim)).astype(np.float32))
        tr_d5_mask = tr_info["days"] >= 5
        tr_d5_rows = int(np.where(tr_d5_mask, tr_info["M"], 0).sum())
        np.save(extra_dir / "exact_i2i_train_lag5.npy", rng.normal(0.0, 1.0, size=(tr_d5_rows, extra_dim)).astype(np.float32))
        np.save(extra_dir / "exact_i2i_train_lag5_feeds.npy", tr_d5_mask.astype(np.bool_))
        for reg in ("L", "G", "P", "PrealOLD", "PrealGAP"):
            np.save(
                extra_dir / f"exact_i2i_val_{reg}.npy",
                rng.normal(0.0, 1.0, size=(va_info["n_cands"], extra_dim)).astype(np.float32),
            )
        np.save(extra_dir / "exact_i2i_test.npy", rng.normal(0.0, 1.0, size=(te_info["n_cands"], extra_dim)).astype(np.float32))

    return {
        "root": root.as_posix(),
        "cache_dir": cache_dir.as_posix(),
        "raw_dir": raw_dir.as_posix(),
        "work_dir": work_dir.as_posix(),
        "sample_sub_path": sub_path.as_posix(),
        "causal_root": causal_root.as_posix(),
        "regime_roots": regime_roots,
        "beh_dir": beh_dir.as_posix(),
        "extra_dir": extra_dir.as_posix(),
        "extra_dim": extra_dim,
        "teacher_path": teacher_path.as_posix(),
        "n_train": int(n_train),
        "n_val": int(n_val),
        "n_test": int(n_test),
        "n_train_cands": int(tr_info["n_cands"]),
        "n_val_cands": int(va_info["n_cands"]),
        "n_test_cands": int(te_info["n_cands"]),
        "n_items": int(n_items),
        "blocks": list(all_blocks),
    }


def write_synthetic_extra_store(
    out_dir: Union[str, Path],
    *,
    n_train_rows: int,
    n_val_rows: int,
    n_test_rows: int,
    dim: int,
    seed: int = 42,
) -> Path:
    """Write unprefixed 7-regime synthetic ``.npy`` matrices ``(n_rows, dim)`` for an extra store."""
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    np.save(dst / "train.npy", rng.normal(0.0, 1.0, size=(int(n_train_rows), int(dim))).astype(np.float32))
    for reg in ("L", "G", "P", "PrealOLD", "PrealGAP"):
        np.save(
            dst / f"val_{reg}.npy",
            rng.normal(0.0, 1.0, size=(int(n_val_rows), int(dim))).astype(np.float32),
        )
    np.save(dst / "test.npy", rng.normal(0.0, 1.0, size=(int(n_test_rows), int(dim))).astype(np.float32))
    return dst


__all__ = [
    "SYNTHETIC_BLOCK_COLUMNS",
    "build_synthetic_workspace",
    "write_synthetic_extra_store",
]
