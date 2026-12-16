#!/usr/bin/env python3
"""Clean non-destructive Wave-4 launcher for `seq_tab_models` `TabM-PLR` (`train_tabm_ranker.py`).

Registers all Wave-4 plugins & runtime hooks cleanly without modifying `ranker_core/` or `seq_tab_models/`:
  - `wave4_stop_terminal` (`Wave4TerminalStopPosBias`: I-10b + M>=30 de==0 27x spike fix; `h_dim == d_tabm`)
  - `wave4_input_fixes` (8d `same_ch` on `h_emb==-1` + `es 5..30`, Probe-B cleaned)
  - `bt3_beh_metric` (3-arg `Wave4BT3BehMetricModule` supporting `128d` & cloud `192d` `split_192d=True`)
  - `bt6_bridge_q` (3-arg `Wave4BT6BridgeQModule` default `Q12` `[0,1,2,3,6,11]`, 0% regime shift)
  - `DualHeadRF1OutputHead` (only for `FP32OutputHead`, never touches `TabMOutputHead`)
  - `wrap_train_transfer_wave4` (train-only stochastic `pop_light_drop_p` + `SL_Hist_v2` if not already
    handled natively by `SyncedRankerModel`, preserving `ProcrustesBehRouter` & `XpImpC50Store` and
    leaving `val_transfer_fn` 100% untouched!)

Usage (BT-1 / MS-3 / MS-4):
  python -u /workspace/avito/coldstart_wave4/wave4_pack/launch_w4_tabm.py \
    --mode train \
    --config /workspace/avito/coldstart_wave4/wave4_pack/generated_configs/w4_p07_bt3_tabm512_k32_fast_s7041.json \
    --bt3-ckpt /workspace/avito/coldstart_wave4/bt3_content_beh_bridge/checkpoints/bridge_b_cloud_192d.pt \
    --bt6-ckpt /workspace/avito/coldstart_wave4/bt6_bridge_q/checkpoints/bridge_q_mse_mlp.pt \
    --chunk-k 32
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

_THIS = Path(__file__).resolve()
for _p in (
    str(_THIS.parents[2]),
    str(_THIS.parents[2] / "ranker_core"),
    str(_THIS.parents[1]),
    "/workspace/avito",
    "/workspace/avito/ranker_core",
    "/workspace/avito/coldstart_wave4",
    "/workspace",
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

# CRITICAL ORDER: import wave4_fixes_and_trainval_plan BEFORE train_tabm_ranker builds any model!
import wave4_pack.async_prefetch as _w4_async  # noqa: E402
import wave4_pack.wave4_fixes_and_trainval_plan as _w4_fixes  # noqa: E402
import wave4_pack.wave4_debias_and_loss as _w4_debias  # noqa: E402, F401
from ranker_core.models.head import FP32OutputHead, RankerModel  # noqa: E402
from ranker_core.training.trainer import Trainer  # noqa: E402

_HOOKS_INSTALLED = False


def _set_nested(d: Dict[str, Any], dotted_key: str, raw_val: str) -> None:
    parts = dotted_key.split(".")
    cur: Any = d
    for k in parts[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    try:
        val = json.loads(raw_val)
    except json.JSONDecodeError:
        val = raw_val
    cur[parts[-1]] = val


def install_w4_tabm_hooks() -> None:
    """Idempotently register all Wave-4 plugins and hook `Trainer.fit` for TabM-PLR runs."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    if _w4_async.enable_fast_cuda_math():
        print("[launch_w4_tabm] CUDA TF32 + cuDNN benchmark ENABLED", flush=True)

    # Re-ensure 3-arg bt3_beh_metric and bt6_bridge_q wrappers are active in INPUT_MODULES.
    _w4_fixes.register_bt3_beh_metric_wave4()
    if hasattr(_w4_fixes, "register_bt6_bridge_q_wave4"):
        _w4_fixes.register_bt6_bridge_q_wave4()

    _orig_ranker_init = RankerModel.__init__

    def _w4_ranker_init(self: Any, config: Any, encoder: Any, backbone: Any, head: Any) -> None:
        _orig_ranker_init(self, config, encoder, backbone, head)
        bb_kw = getattr(config.model, "custom_backbone_kwargs", None) or {}
        dh = dict(bb_kw.get("dualhead_rf1") or {})
        if dh.pop("enabled", False) and isinstance(self.head, FP32OutputHead):
            _w4_debias.upgrade_ranker_to_dualhead_rf1(self, **dh)
            print(f"[launch_w4_tabm] DualHeadRF1OutputHead ACTIVE ({dh})", flush=True)

    RankerModel.__init__ = _w4_ranker_init  # type: ignore[method-assign]

    _orig_fit = Trainer.fit

    def _w4_fit(self: Any, train_batches: Any, *args: Any, transfer_fn: Any = None, val_transfer_fn: Any = None, **kwargs: Any) -> Any:
        train_batches, transfer_fn, val_transfer_fn, pf_on = _w4_async.wrap_train_loop_async_prefetch(
            train_batches,
            transfer_fn,
            val_transfer_fn,
        )
        if pf_on:
            print("[launch_w4_tabm] 1-batch-ahead CPU async prefetch ACTIVE (train only; W4_ASYNC_PREFETCH=0 to disable)", flush=True)

        bb_kw = getattr(self.config.model, "custom_backbone_kwargs", None) or {}
        sl_trunc = bb_kw.get("sl_trunc_n1")
        sl_long_th = int(bb_kw.get("sl_long_th", 116))
        pop_drop = float(bb_kw.get("pop_light_drop_p", 0.0))

        # SyncedRankerModel already runs SL_Hist_v2 natively inside forward() when sl_lo_cap > 0;
        # avoid double-calling compact_history_sl_v2 while still enabling train-only pop_light_drop_p!
        native_sl = int(getattr(getattr(self.model, "backbone", None), "sl_lo_cap", 0)) > 0
        eff_sl_trunc = (0, 0) if native_sl else ((int(sl_trunc[0]), int(sl_trunc[1])) if sl_trunc else (0, 0))

        if transfer_fn is not None and (eff_sl_trunc[0] > 0 or pop_drop > 0.0):
            caus_schema = getattr(self, "caus_schema", None) or getattr(transfer_fn, "caus_schema", None)
            transfer_fn = _w4_fixes.wrap_train_transfer_wave4(
                transfer_fn,
                sl_trunc_n1=eff_sl_trunc,
                sl_long_th=sl_long_th,
                caus_schema=caus_schema,
                pop_light_drop_p=pop_drop,
                training=True,
            )
            print(
                f"[launch_w4_tabm] wrap_train_transfer_wave4 ACTIVE on train transfer_fn ONLY "
                f"(sl_trunc_n1={eff_sl_trunc} [native_synced_sl={native_sl}], "
                f"sl_long_th={sl_long_th}, pop_light_drop_p={pop_drop}; val_transfer_fn untouched)",
                flush=True,
            )
        elif native_sl:
            print(
                f"[launch_w4_tabm] SL_Hist_v2 ACTIVE natively via SyncedRankerModel "
                f"(sl_trunc_n1={sl_trunc}, sl_long_th={sl_long_th}; val_transfer_fn untouched)",
                flush=True,
            )
        return _orig_fit(
            self,
            train_batches,
            *args,
            transfer_fn=transfer_fn,
            val_transfer_fn=val_transfer_fn,
            **kwargs,
        )

    Trainer.fit = _w4_fit  # type: ignore[method-assign]
    _w4_async.install_export_oof_async_prefetch_hook(tag="launch_w4_tabm", prefetch_size=2)
    _HOOKS_INSTALLED = True


def resolve_config_with_overrides(
    cfg_path: Path,
    *,
    overrides: List[str],
    bt3_ckpt: Optional[str] = None,
    bt3_split_192d: Optional[bool] = None,
    bt6_ckpt: Optional[str] = None,
    resolved_config_out: Optional[Path] = None,
) -> Path:
    """Apply arbitrary nested JSON overrides + optional `--bt3-ckpt` / `--bt6-ckpt` wiring."""
    has_work = bool(overrides) or bool(bt3_ckpt) or (bt3_split_192d is not None) or bool(bt6_ckpt)
    if not has_work:
        return cfg_path

    cfg_d = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_d = cfg_d.setdefault("model", {})
    eim = list(model_d.get("extra_input_modules") or [])
    eik = dict(model_d.get("extra_input_kwargs") or {})

    if bt3_ckpt and str(bt3_ckpt).strip():
        if "bt3_beh_metric" not in eim:
            eim.append("bt3_beh_metric")
        bt3_kw = dict(eik.get("bt3_beh_metric") or {})
        bt3_kw["ckpt_path"] = str(bt3_ckpt).strip()
        if bt3_split_192d is not None:
            bt3_kw["split_192d"] = bool(bt3_split_192d)
        elif "192d" in str(bt3_ckpt).lower():
            bt3_kw.setdefault("split_192d", True)
            bt3_kw.setdefault("beh1_dim", 64)
        eik["bt3_beh_metric"] = bt3_kw
    elif bt3_split_192d is not None:
        bt3_kw = dict(eik.get("bt3_beh_metric") or {})
        bt3_kw["split_192d"] = bool(bt3_split_192d)
        eik["bt3_beh_metric"] = bt3_kw

    if bt6_ckpt and str(bt6_ckpt).strip():
        if "bt6_bridge_q" not in eim:
            eim.append("bt6_bridge_q")
        bt6_kw = dict(eik.get("bt6_bridge_q") or {})
        bt6_kw["ckpt_path"] = str(bt6_ckpt).strip()
        bt6_kw.setdefault("keep_indices", [0, 1, 2, 3, 6, 11])
        bt6_kw.setdefault("hidden_proj", 0)
        eik["bt6_bridge_q"] = bt6_kw

    model_d["extra_input_modules"] = eim
    model_d["extra_input_kwargs"] = eik

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --override {item!r}; expected dotted.key=val")
        k, v = item.split("=", 1)
        _set_nested(cfg_d, k.strip(), v.strip())

    out_p = resolved_config_out or (cfg_path.parent / f".resolved_{cfg_d.get('tag', cfg_path.stem)}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(cfg_d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[launch_w4_tabm] Wrote resolved config -> {out_p}", flush=True)
    return out_p


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Non-destructive Wave-4 launcher for seq_tab_models TabM-PLR (`train_tabm_ranker.py`)."
    )
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "eval", "fit_quantiles", "export-oof", "export_oof"],
    )
    ap.add_argument("--bt3-ckpt", type=str, default="", help="Optional BT3 checkpoint path (e.g. bridge_b_cloud_192d.pt).")
    ap.add_argument(
        "--bt3-split-192d",
        type=int,
        default=None,
        choices=[0, 1],
        help="Optional explicit toggle for BT3 split_192d (auto-enabled when --bt3-ckpt contains '192d').",
    )
    ap.add_argument("--bt6-ckpt", type=str, default="", help="Optional BT6 Bridge Q checkpoint path (bridge_q_mse_mlp.pt).")
    ap.add_argument("--override", action="append", default=[], help="dotted.key=json_or_str (supports nested dict keys)")
    ap.add_argument("--resolved-config-out", type=Path, default=None)
    args, extra = ap.parse_known_args(argv)

    cfg_path = resolve_config_with_overrides(
        args.config,
        overrides=list(args.override or []),
        bt3_ckpt=args.bt3_ckpt or None,
        bt3_split_192d=(bool(args.bt3_split_192d) if args.bt3_split_192d is not None else None),
        bt6_ckpt=args.bt6_ckpt or None,
        resolved_config_out=args.resolved_config_out,
    )

    install_w4_tabm_hooks()
    from seq_tab_models.tabm.train_tabm_ranker import main as tabm_main

    return int(tabm_main(["--mode", str(args.mode), "--config", str(cfg_path), *extra]))


if __name__ == "__main__":
    raise SystemExit(main())
