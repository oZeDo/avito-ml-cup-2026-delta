#!/usr/bin/env python3
"""Clean non-destructive Wave-4 launcher for ranker_core backbones.

Registers all Wave-4 plugins & runtime hooks cleanly without modifying `ranker_core/`:
  - `wave4_stop_terminal` (Wave4TerminalStopPosBias: I-10b + M>=30 de==0 27x spike fix)
  - `wave4_input_fixes` (8d same_ch on h_emb==-1 + es 5..30, Probe-B cleaned)
  - `bt3_beh_metric` (3-arg Wave4BT3BehMetricModule supporting 128d and 192d checkpoints)
  - `wave4_cascade_mc` (Cascade w_below=0.50 on rf==0 only + K>=2 calibrated multi-label BCE)
  - `DualHeadRF1OutputHead` (when `custom_backbone_kwargs.dualhead_rf1.enabled` is True)
  - `wrap_train_transfer_wave4` (train-only SL_Hist_v2 + optional stochastic pop_light_drop_p, 0% eval touch)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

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
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

import wave4_pack.async_prefetch as _w4_async  # noqa: E402
import wave4_pack.wave4_fixes_and_trainval_plan as _w4_fixes  # noqa: E402
import wave4_pack.wave4_debias_and_loss as _w4_debias  # noqa: E402, F401
from ranker_core.models.head import RankerModel  # noqa: E402
from ranker_core.training.trainer import Trainer  # noqa: E402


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


def _install_hooks() -> None:
    if _w4_async.enable_fast_cuda_math():
        print("[launch_w4_avito] CUDA TF32 + cuDNN benchmark ENABLED", flush=True)
    _w4_fixes.register_bt3_beh_metric_wave4()
    if hasattr(_w4_fixes, "register_bt6_bridge_q_wave4"):
        _w4_fixes.register_bt6_bridge_q_wave4()

    _orig_ranker_init = RankerModel.__init__

    def _w4_ranker_init(self, config, encoder, backbone, head):
        _orig_ranker_init(self, config, encoder, backbone, head)
        bb_kw = getattr(config.model, "custom_backbone_kwargs", None) or {}
        dh = dict(bb_kw.get("dualhead_rf1") or {})
        if dh.pop("enabled", False):
            _w4_debias.upgrade_ranker_to_dualhead_rf1(self, **dh)
            print(f"[launch_w4_avito] DualHeadRF1OutputHead ACTIVE ({dh})", flush=True)

    RankerModel.__init__ = _w4_ranker_init

    _orig_fit = Trainer.fit

    def _w4_fit(self, train_batches, *args, transfer_fn=None, val_transfer_fn=None, **kwargs):
        train_batches, transfer_fn, val_transfer_fn, pf_on = _w4_async.wrap_train_loop_async_prefetch(
            train_batches,
            transfer_fn,
            val_transfer_fn,
        )
        if pf_on:
            print("[launch_w4_avito] 1-batch-ahead CPU async prefetch ACTIVE (train only; W4_ASYNC_PREFETCH=0 to disable)", flush=True)

        bb_kw = getattr(self.config.model, "custom_backbone_kwargs", None) or {}
        sl_trunc = bb_kw.get("sl_trunc_n1")
        sl_long_th = int(bb_kw.get("sl_long_th", 116))
        pop_drop = float(bb_kw.get("pop_light_drop_p", 0.0))
        if transfer_fn is not None and (sl_trunc or pop_drop > 0.0):
            lo, hi = (int(sl_trunc[0]), int(sl_trunc[1])) if sl_trunc else (0, 0)
            caus_schema = getattr(self, "caus_schema", None) or getattr(transfer_fn, "caus_schema", None)
            transfer_fn = _w4_fixes.wrap_train_transfer_wave4(
                transfer_fn,
                sl_trunc_n1=(lo, hi),
                sl_long_th=sl_long_th,
                caus_schema=caus_schema,
                pop_light_drop_p=pop_drop,
                training=True,
            )
            print(
                f"[launch_w4_avito] wrap_train_transfer_wave4 ACTIVE "
                f"(sl_trunc_n1=({lo},{hi}), sl_long_th={sl_long_th}, pop_light_drop_p={pop_drop})",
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

    Trainer.fit = _w4_fit
    _w4_async.install_export_oof_async_prefetch_hook(tag="launch_w4_avito", prefetch_size=2)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Non-destructive Wave-4 launcher for ranker_core.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--mode", type=str, default="train", choices=["train", "eval", "export-oof"])
    ap.add_argument("--override", action="append", default=[], help="dotted.key=json_or_str")
    ap.add_argument("--resolved-config-out", type=Path, default=None)
    args, extra = ap.parse_known_args(argv)

    cfg_path = args.config
    if args.override:
        cfg_d = json.loads(cfg_path.read_text(encoding="utf-8"))
        for item in args.override:
            if "=" not in item:
                raise ValueError(f"Invalid --override {item!r}; expected key=val")
            k, v = item.split("=", 1)
            _set_nested(cfg_d, k.strip(), v.strip())
        out_p = args.resolved_config_out or (cfg_path.parent / f".resolved_{cfg_d.get('tag', cfg_path.stem)}.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(cfg_d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        cfg_path = out_p
        print(f"[launch_w4_avito] Wrote resolved config -> {cfg_path}", flush=True)

    _install_hooks()
    from ranker_core.cli import main as avito_main

    return int(avito_main([args.mode, "--config", str(cfg_path), *extra]))


if __name__ == "__main__":
    raise SystemExit(main())
