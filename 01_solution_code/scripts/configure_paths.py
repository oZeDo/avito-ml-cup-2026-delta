#!/usr/bin/env python3
"""Rewrite cloud/training path prefixes across all JSON experiment configs in <1 second.

Zero external dependencies (Python 3.10+ stdlib only). Supports either writing portable
copies into `--dest-dir` (recommended, keeps git checkout clean) or rewriting configs
`--in-place`.

Mapping rules (ordered most-specific first):
  1. Bundled repo assets (auto-resolved from `--repo-root`):
       - `/workspace/avito/ranker_core/ideas` -> `<repo-root>/01_solution_code/ranker_core/ideas`
       - `/workspace/avito/coldstart_wave4/bt3_content_beh_bridge` -> `<repo-root>/01_solution_code/coldstart_wave4/bt3_content_beh_bridge`
       - `/workspace/avito/coldstart_wave4/bt6_bridge_q` -> `<repo-root>/01_solution_code/coldstart_wave4/bt6_bridge_q`
  2. Behavioral manifold stores (`--beh-root`, default `<work-root>/beh`):
       - `/dev/shm/cache_beh64_v2` -> `<beh-root>/cache_beh64_v2`
       - `/dev/shm/cache_beh_sppmi_w8_128d` -> `<beh-root>/cache_beh_sppmi_w8_128d`
  3. Work / run / teacher / sequence-model artifacts (`--work-root`, default `--data-root`):
       - `/workspace/avito/coldstart_wave4/cloud_runs` -> `<work-root>/runs/wave4`
       - `/workspace/avito/coldstart_wave4/work` -> `<work-root>/work`
       - `/workspace/avito/runs` -> `<work-root>/runs/ranker_core`
       - `/workspace/avito/work` -> `<work-root>/work`
       - `/workspace/seq_tab_models/runs` -> `<work-root>/runs/seq_tab_models`
  4. Raw / flattened cache / causal stores (`--data-root`, with optional `--raw-dir`,
     `--cache-dir`, `--causal-dir`, `--sample-submission` overrides):
       - `/workspace/avito/raw/sample_submission.parquet` -> `<sample-submission>`
       - `/workspace/avito/raw` -> `<raw-dir>`
       - `/workspace/avito/cache_causal` -> `<causal-dir>`
       - `/workspace/avito/cache` -> `<cache-dir>`
       - `/workspace/avito` -> `<data-root>` (catch-all fallback for `d8s4fix/`, `repr_exact_i2i_v3/`, etc.)

Example:
    python -B 01_solution_code/scripts/configure_paths.py \
        --data-root /data/avito \
        --work-root /work/avito \
        --dest-dir /work/avito/configs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, List, Sequence, Tuple

_THIS_FILE = Path(__file__).resolve()
_CODE_ROOT = _THIS_FILE.parents[1]
_REPO_ROOT = _CODE_ROOT.parent

CONFIG_GLOBS: Tuple[str, ...] = (
    "ranker_core/configs/experiments/*.json",
    "ranker_core/configs/presets/*.json",
    "ranker_core/ideas/*/config_delta.json",
    "seq_tab_models/configs/hstu/*.json",
    "seq_tab_models/configs/tabm/*.json",
    "coldstart_wave4/wave4_pack/final_configs/*.json",
    "coldstart_wave4/wave4_pack/generated_configs/*.json",
    "coldstart_wave4/wave4_pack/generated_configs_w2/*.json",
)


def _posix(path: Path | str) -> str:
    return Path(path).as_posix().rstrip("/")


def build_replacement_rules(
    *,
    data_root: Path,
    work_root: Path,
    repo_root: Path,
    raw_dir: Path | None = None,
    cache_dir: Path | None = None,
    causal_dir: Path | None = None,
    beh_root: Path | None = None,
    sample_submission: Path | None = None,
) -> List[Tuple[str, str]]:
    """Return ordered `(old_prefix, new_prefix)` pairs (longest / most-specific first)."""
    dr = _posix(data_root)
    wr = _posix(work_root)
    rr = _posix(repo_root)
    raw = _posix(raw_dir) if raw_dir is not None else f"{dr}/competition"
    cache = _posix(cache_dir) if cache_dir is not None else f"{dr}/cache"
    causal = _posix(causal_dir) if causal_dir is not None else f"{dr}/cache_causal"
    beh = _posix(beh_root) if beh_root is not None else f"{wr}/beh"
    sub = _posix(sample_submission) if sample_submission is not None else f"{raw}/sample_submission.parquet"

    rules: List[Tuple[str, str]] = [
        # 1. Bundled repository assets (ideas + pretrained BT3/BT6 bridges)
        ("/workspace/avito/ranker_core/ideas", f"{rr}/01_solution_code/ranker_core/ideas"),
        (
            "/workspace/avito/coldstart_wave4/bt3_content_beh_bridge",
            f"{rr}/01_solution_code/coldstart_wave4/bt3_content_beh_bridge",
        ),
        (
            "/workspace/avito/coldstart_wave4/bt6_bridge_q",
            f"{rr}/01_solution_code/coldstart_wave4/bt6_bridge_q",
        ),
        # 2. Behavioral manifold stores
        ("/dev/shm/cache_beh64_v2", f"{beh}/cache_beh64_v2"),
        ("/dev/shm/cache_beh_sppmi_w8_128d", f"{beh}/cache_beh_sppmi_w8_128d"),
        # 3. Work / run / teacher / sequence-model directories
        ("/workspace/avito/coldstart_wave4/cloud_runs", f"{wr}/runs/wave4"),
        ("/workspace/avito/coldstart_wave4/work", f"{wr}/work"),
        ("/workspace/avito/runs", f"{wr}/runs/ranker_core"),
        ("/workspace/avito/work", f"{wr}/work"),
        ("/workspace/seq_tab_models/runs", f"{wr}/runs/seq_tab_models"),
        # 4. Data, cache & regime-root directories (maps directly to standard cache_causal layout!)
        ("/workspace/avito/raw/sample_submission.parquet", sub),
        ("/workspace/avito/raw", raw),
        ("/workspace/avito/d8s4fix/roots/root_G/val", f"{causal}/gap14/val"),
        ("/workspace/avito/d8s4fix/roots/root_L/val", f"{causal}/val"),
        ("/workspace/avito/d8s4fix/roots/root_P/val", f"{causal}/inval/val"),
        ("/workspace/avito/d8s4fix/roots/root_Preal/val", f"{causal}/inval/val"),
        ("/workspace/avito/d8s4fix/roots/root_G/test", f"{causal}/test"),
        ("/workspace/avito/d8s4fix/roots/root_G/train_lag5", f"{causal}/train_lag5"),
        ("/workspace/avito/d8s4fix/roots", causal),
        ("/workspace/avito/cache_causal", causal),
        ("/workspace/avito/cache", cache),
        ("/workspace/avito/repr_exact_i2i_v3", f"{wr}/repr_exact_i2i_v3"),
        # 5. Catch-all prefix
        ("/workspace/avito", dr),
    ]
    return rules


def rewrite_string(val: str, rules: Sequence[Tuple[str, str]]) -> Tuple[str, bool]:
    for old, new in rules:
        if val == old or val.startswith(old + "/"):
            return new + val[len(old) :], True
    # Also rewrite embedded path prefixes inside free-text description strings
    out = val
    changed = False
    for old, new in rules:
        if old in out:
            out = out.replace(old, new)
            changed = True
    return out, changed


def rewrite_json_obj(obj: Any, rules: Sequence[Tuple[str, str]]) -> Tuple[Any, int]:
    if isinstance(obj, dict):
        changed = 0
        out = {}
        for k, v in obj.items():
            nv, c = rewrite_json_obj(v, rules)
            out[k] = nv
            changed += c
        return out, changed
    if isinstance(obj, list):
        changed = 0
        out_l = []
        for v in obj:
            nv, c = rewrite_json_obj(v, rules)
            out_l.append(nv)
            changed += c
        return out_l, changed
    if isinstance(obj, str):
        nv, did = rewrite_string(obj, rules)
        return nv, (1 if did else 0)
    return obj, 0


def discover_configs(code_root: Path) -> List[Path]:
    found: List[Path] = []
    seen = set()
    for pat in CONFIG_GLOBS:
        for p in sorted(code_root.glob(pat)):
            if not p.is_file() or p.name.endswith("_manifest.json"):
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
    return found


def configure_all_configs(
    *,
    code_root: Path,
    rules: Sequence[Tuple[str, str]],
    dest_dir: Path | None = None,
    in_place: bool = False,
    dry_run: bool = False,
) -> dict[str, int]:
    if not dry_run and not in_place and dest_dir is None:
        raise ValueError("Specify either --dest-dir <dir>, --in-place, or --dry-run.")
    if in_place and dest_dir is not None:
        raise ValueError("Cannot combine --in-place and --dest-dir.")

    configs = discover_configs(code_root)
    n_files = 0
    n_modified_files = 0
    n_rewrites = 0

    for src in configs:
        n_files += 1
        data = json.loads(src.read_text(encoding="utf-8"))
        rewritten, count = rewrite_json_obj(data, rules)
        if count > 0:
            n_modified_files += 1
            n_rewrites += count
        if dry_run:
            continue
        dst = src if in_place else (dest_dir / src.relative_to(code_root))
        assert dst is not None
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(rewritten, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    return {
        "files_scanned": n_files,
        "files_modified": n_modified_files,
        "strings_rewritten": n_rewrites,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Rewrite /workspace/avito & /dev/shm paths across all training JSON configs."
    )
    ap.add_argument("--data-root", type=Path, required=True, help="Root directory for dataset & flattened cache.")
    ap.add_argument(
        "--work-root",
        type=Path,
        default=None,
        help="Root directory for generated features, teachers, and model runs (defaults to --data-root).",
    )
    ap.add_argument("--raw-dir", type=Path, default=None, help="Override raw competition directory (default: <data-root>/competition).")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Override flattened cache directory (default: <data-root>/cache).")
    ap.add_argument("--causal-dir", type=Path, default=None, help="Override causal feature cache directory (default: <data-root>/cache_causal).")
    ap.add_argument("--beh-root", type=Path, default=None, help="Override behavioral manifold root (default: <work-root>/beh).")
    ap.add_argument("--sample-submission", type=Path, default=None, help="Override sample_submission.parquet path.")
    ap.add_argument("--repo-root", type=Path, default=_REPO_ROOT, help="Repository root containing `01_solution_code/`.")
    ap.add_argument("--dest-dir", type=Path, default=None, help="Write rewritten configs into this directory (preserves repo tree).")
    ap.add_argument("--in-place", action="store_true", help="Rewrite JSON configs in place inside `01_solution_code/`.")
    ap.add_argument("--dry-run", action="store_true", help="Report rewrite counts without writing any files.")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    work_root = args.work_root if args.work_root is not None else args.data_root
    code_root = args.repo_root / "01_solution_code"
    if not code_root.is_dir():
        raise FileNotFoundError(f"Expected 01_solution_code/ under --repo-root={args.repo_root}")

    rules = build_replacement_rules(
        data_root=args.data_root,
        work_root=work_root,
        repo_root=args.repo_root,
        raw_dir=args.raw_dir,
        cache_dir=args.cache_dir,
        causal_dir=args.causal_dir,
        beh_root=args.beh_root,
        sample_submission=args.sample_submission,
    )
    stats = configure_all_configs(
        code_root=code_root,
        rules=rules,
        dest_dir=args.dest_dir,
        in_place=bool(args.in_place),
        dry_run=bool(args.dry_run),
    )
    mode = "DRY-RUN" if args.dry_run else ("IN-PLACE" if args.in_place else f"DEST={args.dest_dir}")
    print(
        f"[configure_paths] {mode} | scanned={stats['files_scanned']} configs | "
        f"modified={stats['files_modified']} | rewrites={stats['strings_rewritten']} | "
        f"elapsed={time.perf_counter() - t0:.3f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
