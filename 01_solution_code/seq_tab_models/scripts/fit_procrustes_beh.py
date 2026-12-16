"""Fit orthogonal Procrustes alignment Q in O(d) across all 5 behavioral regimes -> beh_tr_d0_8.

Zero mutations to `/dev/shm/cache_beh*` (read-only mmap access). Runs a strict 50/50
held-out common-item cosine gate and verifies `||Q^T Q - I||_max < 1e-5` before saving
compact `procrustes_q.npz` matrices for on-the-fly alignment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def _ensure_paths() -> Tuple[Path, Path]:
    seq_tab_root = Path(__file__).resolve().parents[1]
    seq_tab_parent = seq_tab_root.parent
    candidates = [
        Path(os.environ["RANKER_CORE_ROOT"]) if os.environ.get("RANKER_CORE_ROOT", "").strip() else None,
        seq_tab_parent / "ranker_core",
        seq_tab_parent / "avito" / "ranker_core",
        Path("/workspace/avito/ranker_core"),
        Path("/workspace/avito"),
    ]
    avito_repo: Optional[Path] = None
    for c in candidates:
        if c is not None and (c / "ranker_core" / "__init__.py").is_file():
            avito_repo = c
            break
    if avito_repo is None:
        raise ImportError("Unable to resolve ranker_core root for fit_procrustes_beh")
    for p in (str(seq_tab_parent), str(seq_tab_root), str(avito_repo)):
        if p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, str(seq_tab_parent))
    sys.path.insert(0, str(seq_tab_root))
    sys.path.insert(0, str(avito_repo))
    return seq_tab_root, avito_repo


SEQ_TAB_ROOT, AVITO_REPO = _ensure_paths()

BEH_TABLES: Tuple[str, ...] = (
    "beh_tr_d0_4",
    "beh_tr_d0_8",
    "beh_val_G",
    "beh_val_P",
    "beh_test",
)

_BEH_ROOT = os.environ.get("AVITO_BEH_ROOT", "/dev/shm")
DEFAULT_MS1_MANIFOLDS: Tuple[Tuple[str, str, int], ...] = (
    ("beh1", os.path.join(_BEH_ROOT, "cache_beh64_v2"), 64),
    ("beh2", os.path.join(_BEH_ROOT, "cache_beh_sppmi_w8_128d"), 128),
)


def _close_mmap(arr: Any) -> None:
    if isinstance(arr, np.memmap):
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


def _load_table_arrays(dir_path: Path, table_name: str, expected_dim: int) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    emb_path = dir_path / f"{table_name}_emb.npy"
    items_path = dir_path / f"{table_name}_items.npy"
    if not emb_path.is_file():
        raise FileNotFoundError(f"Missing behavioral table {emb_path}")
    emb = np.load(emb_path, mmap_mode="r")
    if emb.ndim != 2 or int(emb.shape[1]) != int(expected_dim):
        got_shape = tuple(emb.shape)
        _close_mmap(emb)
        raise ValueError(f"Table {emb_path} shape {got_shape} does not match expected_dim={expected_dim}")
    items = np.load(items_path, mmap_mode="r") if items_path.is_file() else None
    scale = (1.0 / 127.0) if emb.dtype == np.int8 else 1.0
    return emb, items, scale


def _solve_orthogonal_procrustes(x_tgt: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
    """Return exact orthogonal Procrustes matrix Q in O(d) minimizing ||X_tgt @ Q - X_ref||_F."""
    # Use float64 cross-covariance SVD over O(d) (including reflections det=-1 for eigh sign flips).
    cov = np.asarray(x_tgt, dtype=np.float64).T @ np.asarray(x_ref, dtype=np.float64)
    u, _, vt = np.linalg.svd(cov, full_matrices=True)
    q = (u @ vt).astype(np.float32)
    return np.ascontiguousarray(q)


def _ortho_error(q: np.ndarray) -> float:
    qf = np.asarray(q, dtype=np.float64)
    eye = np.eye(qf.shape[0], dtype=np.float64)
    return float(max(np.max(np.abs(qf.T @ qf - eye)), np.max(np.abs(qf @ qf.T - eye))))


def _l2_normalize_valid_pairs(
    ref_emb: np.ndarray,
    ref_scale: float,
    tgt_emb: np.ndarray,
    tgt_scale: float,
    idx_ref: np.ndarray,
    idx_tgt: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(tgt_emb[idx_tgt], dtype=np.float32) * np.float32(tgt_scale)
    xb = np.asarray(ref_emb[idx_ref], dtype=np.float32) * np.float32(ref_scale)
    na = np.linalg.norm(xa, axis=1, keepdims=True)
    nb = np.linalg.norm(xb, axis=1, keepdims=True)
    fin = np.isfinite(xa).all(axis=1) & np.isfinite(xb).all(axis=1) & (na[:, 0] > 1e-6) & (nb[:, 0] > 1e-6)
    xa = xa[fin] / na[fin]
    xb = xb[fin] / nb[fin]
    return xa, xb


def fit_manifold_procrustes(
    *,
    name: str,
    dir_path: Path,
    dim: int,
    ref_table: str = "beh_tr_d0_8",
    max_common: int = 100_000,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Fit O(d) Procrustes Q matrices aligning all 5 tables in ``dir_path`` to ``ref_table``."""
    ref_emb, ref_items, ref_scale = _load_table_arrays(dir_path, ref_table, dim)
    q_mats: Dict[str, np.ndarray] = {}
    metrics: Dict[str, Any] = {}
    rng = np.random.default_rng(int(seed))

    try:
        ref_ids_np = np.asarray(ref_items) if ref_items is not None else np.arange(ref_emb.shape[0], dtype=np.int64)
        valid_ref_id = ref_ids_np >= 0

        for t_idx, tname in enumerate(BEH_TABLES):
            if tname == ref_table:
                q_eye = np.eye(int(dim), dtype=np.float32)
                q_mats[tname] = q_eye
                metrics[tname] = {
                    "is_reference": True,
                    "n_common_total": int(np.sum(valid_ref_id)),
                    "n_fit": 0,
                    "n_eval": 0,
                    "raw_mean_cos": 1.0,
                    "aligned_mean_cos": 1.0,
                    "aligned_med_cos": 1.0,
                    "aligned_p10_cos": 1.0,
                    "aligned_p90_cos": 1.0,
                    "ortho_err": 0.0,
                }
                continue

            tgt_emb, tgt_items, tgt_scale = _load_table_arrays(dir_path, tname, dim)
            try:
                tgt_ids_np = np.asarray(tgt_items) if tgt_items is not None else np.arange(tgt_emb.shape[0], dtype=np.int64)
                common_ids, i_ref, i_tgt = np.intersect1d(ref_ids_np, tgt_ids_np, return_indices=True)
                keep_pos = common_ids >= 0
                i_ref = i_ref[keep_pos]
                i_tgt = i_tgt[keep_pos]
                n_common_total = int(i_ref.size)
                if n_common_total < 4:
                    raise RuntimeError(
                        f"Manifold {name!r} table {tname!r} vs {ref_table!r} has too few common items ({n_common_total} < 4)"
                    )

                perm_all = rng.permutation(n_common_total)
                if int(max_common) > 0 and n_common_total > int(max_common):
                    perm_all = perm_all[: int(max_common)]

                x_tgt_all, x_ref_all = _l2_normalize_valid_pairs(
                    ref_emb,
                    ref_scale,
                    tgt_emb,
                    tgt_scale,
                    i_ref[perm_all],
                    i_tgt[perm_all],
                )
                n_valid = int(x_tgt_all.shape[0])
                if n_valid < 4:
                    raise RuntimeError(
                        f"Manifold {name!r} table {tname!r} has only {n_valid} non-zero common embeddings"
                    )

                # Strict 50/50 split: fit on [:half], evaluate held-out cosine gate strictly on [half:].
                half = n_valid // 2
                x_fit_t, x_fit_r = x_tgt_all[:half], x_ref_all[:half]
                x_ev_t, x_ev_r = x_tgt_all[half:], x_ref_all[half:]

                q_mat = _solve_orthogonal_procrustes(x_fit_t, x_fit_r)
                ortho = _ortho_error(q_mat)
                if ortho >= 1e-5:
                    raise RuntimeError(
                        f"Orthogonality check failed for {name}/{tname}: ||Q^T Q - I||_max={ortho:.3e} >= 1e-5"
                    )

                raw_cos = np.sum(x_ev_t * x_ev_r, axis=1)
                al_cos = np.sum((x_ev_t @ q_mat) * x_ev_r, axis=1)

                q_mats[tname] = q_mat
                metrics[tname] = {
                    "is_reference": False,
                    "n_common_total": n_common_total,
                    "n_fit": int(x_fit_t.shape[0]),
                    "n_eval": int(x_ev_t.shape[0]),
                    "raw_mean_cos": float(np.mean(raw_cos)),
                    "raw_med_cos": float(np.median(raw_cos)),
                    "aligned_mean_cos": float(np.mean(al_cos)),
                    "aligned_med_cos": float(np.median(al_cos)),
                    "aligned_p10_cos": float(np.percentile(al_cos, 10)),
                    "aligned_p90_cos": float(np.percentile(al_cos, 90)),
                    "ortho_err": ortho,
                }
            finally:
                _close_mmap(tgt_emb)
                _close_mmap(tgt_items)
    finally:
        _close_mmap(ref_emb)
        _close_mmap(ref_items)

    return q_mats, metrics


def fit_and_save_procrustes(
    manifolds: Sequence[Tuple[str, str, int]],
    out_path: Path,
    *,
    ref_table: str = "beh_tr_d0_8",
    max_common: int = 100_000,
    seed: int = 42,
    min_med_cos: float = 0.0,
) -> Dict[str, Any]:
    """Fit Procrustes rotations across manifolds, run 50/50 cosine gate, and save ``out_path`` atomically."""
    save_dict: Dict[str, Any] = {}
    manifest_manifolds: List[Dict[str, Any]] = []
    gate_failures: List[str] = []

    for idx, (mname, dir_str, dim) in enumerate(manifolds):
        dpath = Path(dir_str)
        q_mats, metrics = fit_manifold_procrustes(
            name=mname,
            dir_path=dpath,
            dim=int(dim),
            ref_table=ref_table,
            max_common=int(max_common),
            seed=int(seed) + idx * 17,
        )
        for tname, qm in q_mats.items():
            save_dict[f"{mname}__{tname}__Q"] = np.asarray(qm, dtype=np.float32)
        save_dict[f"{mname}__dim"] = np.asarray(int(dim), dtype=np.int64)
        save_dict[f"{mname}__dir_name"] = np.asarray(dpath.name)

        for tname, rec in metrics.items():
            if not rec.get("is_reference", False) and float(min_med_cos) > 0.0:
                if float(rec["aligned_med_cos"]) < float(min_med_cos):
                    gate_failures.append(
                        f"{mname}/{tname}: aligned_med_cos={rec['aligned_med_cos']:.4f} < {min_med_cos:.4f}"
                    )

        manifest_manifolds.append(
            {
                "name": str(mname),
                "dir_path": str(dpath),
                "dir_name": dpath.name,
                "dim": int(dim),
                "tables": metrics,
            }
        )

    manifest = {
        "ref_table": str(ref_table),
        "max_common": int(max_common),
        "seed": int(seed),
        "min_med_cos": float(min_med_cos),
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
        "manifolds": manifest_manifolds,
    }
    save_dict["manifest_json"] = np.asarray(json.dumps(manifest, sort_keys=True))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_proc_", suffix=".npz", dir=str(out_path.parent))
    os.close(fd)
    try:
        np.savez(tmp_name, **save_dict)
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise

    return manifest


def _parse_manifold_arg(spec: str) -> Tuple[str, str, int]:
    if ":" not in spec:
        raise ValueError(f"--manifold must be 'name:dir_path:dim', got {spec!r}")
    name, rest = spec.split(":", 1)
    if ":" not in rest:
        raise ValueError(f"--manifold must be 'name:dir_path:dim', got {spec!r}")
    dir_path, dim_s = rest.rsplit(":", 1)
    return name.strip(), dir_path.strip(), int(dim_s)


def _resolve_manifolds(args: argparse.Namespace) -> List[Tuple[str, str, int]]:
    if args.manifold:
        return [_parse_manifold_arg(m) for m in args.manifold]
    if args.config:
        with open(args.config, "r", encoding="utf-8") as fp:
            cfg = json.load(fp)
        bms = cfg.get("beh_manifolds") or []
        out = [(str(bm["name"]), str(bm["dir_path"]), int(bm["dim"])) for bm in bms if str(bm.get("dir_path", "")).strip()]
        if out:
            return out
    return list(DEFAULT_MS1_MANIFOLDS)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fit O(d) Procrustes behavioral alignment matrices -> beh_tr_d0_8")
    ap.add_argument("--config", default="", help="Optional ExperimentConfig JSON to read beh_manifolds from")
    ap.add_argument("--manifold", action="append", default=[], help="Explicit 'name:dir_path:dim' (repeatable)")
    ap.add_argument("--ref-table", default="beh_tr_d0_8")
    ap.add_argument("--out", default="/workspace/seq_tab_models/runs/procrustes_q.npz")
    ap.add_argument("--max-common", type=int, default=100_000, help="Max common items per pair before 50/50 split (0=all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-med-cos", type=float, default=0.0, help="Optional held-out median cosine threshold (e.g. 0.85)")
    args = ap.parse_args(argv)

    manifolds = _resolve_manifolds(args)
    manifest = fit_and_save_procrustes(
        manifolds,
        Path(args.out),
        ref_table=str(args.ref_table),
        max_common=int(args.max_common),
        seed=int(args.seed),
        min_med_cos=float(args.min_med_cos),
    )

    for m in manifest["manifolds"]:
        print(f"=== {m['name']} ({m['dir_path']}, dim={m['dim']}) -> ref={manifest['ref_table']} ===", flush=True)
        for tname in BEH_TABLES:
            rec = m["tables"][tname]
            if rec["is_reference"]:
                print(f"  {tname:12s} [REF] I_{m['dim']} | ortho_err=0.00e+00", flush=True)
            else:
                print(
                    f"  {tname:12s} | n_common={rec['n_common_total']:,d} (fit={rec['n_fit']:,d}, eval={rec['n_eval']:,d}) | "
                    f"raw_mean={rec['raw_mean_cos']:+.4f} -> aligned_mean={rec['aligned_mean_cos']:+.4f}, "
                    f"med={rec['aligned_med_cos']:+.4f}, p10={rec['aligned_p10_cos']:+.4f}, p90={rec['aligned_p90_cos']:+.4f} | "
                    f"ortho_err={rec['ortho_err']:.2e}",
                    flush=True,
                )
    print(f"SAVED {args.out} | gate_passed={manifest['gate_passed']} | failures={manifest['gate_failures']}", flush=True)
    return 0 if manifest["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
