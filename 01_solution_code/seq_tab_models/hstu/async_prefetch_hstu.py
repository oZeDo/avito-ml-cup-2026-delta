#!/usr/bin/env python3
"""1-Batch-Ahead Pure-CPU Async Prefetcher for Moonshot #1 `HSTU-Joint` (`BatchTransfer`).

Ports the proven pure-CPU `BatchTransfer` async prefetcher (1-batch-ahead single daemon
worker) natively into `seq_tab_models/hstu/` so `HSTU-Joint` hides the synchronous CPU
`beh_router` Numba LUT + `ProcrustesBehRouter` rotation + `extra_stores` gather +
`.pin_memory()` behind GPU forward/backward/optimizer compute with **0 GB extra VRAM**
and **ZERO edits to `ranker_core/`**.

Strict Concurrency & Safety Invariants:
  1. Background worker thread (`max_workers=1`, 1-slot queue) executes **ONLY pure-CPU**
     lookups (`beh_router.lookup_batch(..., device=None)` + `extra_stores.gather_batch(...)`
     + optional `teacher_mm` gather + safe `.pin_memory()`). NEVER invokes CUDA kernels
     or `GpuEmbeddingTable` from the worker thread!
  2. Works seamlessly with both raw `MultiBehRouter` and `ProcrustesBehRouter` (walks
     `.base` chain when checking `use_gpu_store`, executes pure-CPU `_rotate_numpy`
     when `device=None`).
  3. Main thread performs the fast GPU `emb_table.lookup` + async `non_blocking=True` H2D
     transfer of prefetched CPU tensors (<1.5 ms total).
  4. Shared `beh_lock` serializes any concurrent mid-training `val_transfer_fn` calls on
     `beh_router` (zero contention during training, zero race during `eval_every`).
  5. Early loop `break` (e.g., `Trainer.fit` preflight or `stop_step`) and worker exceptions
     shut down cleanly with bounded queue timeouts (ZERO thread leaks or deadlocks).
  6. Opt-out via `W4_ASYNC_PREFETCH=0` environment variable; automatic fail-safe bypass if
     `use_gpu_store=True` or non-standard `transfer_fn` cannot be split cleanly.
"""

from __future__ import annotations

import os
import queue
import threading
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
import weakref

import numpy as np
import torch

_PREFETCH_KEY = "__hstu_async_prefetched_cpu__"
_SENTINEL = object()


def enable_fast_cuda_math() -> bool:
    """Enable TF32 matmul/cuDNN + cuDNN autotuner on CUDA (PyTorch 2.14 defaults TF32=False!)."""
    if not torch.cuda.is_available():
        return False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    return True


def is_async_prefetch_enabled() -> bool:
    """Return True unless `W4_ASYNC_PREFETCH` is explicitly disabled (`0/false/no/off`)."""
    raw = str(os.environ.get("W4_ASYNC_PREFETCH", "1")).strip().lower()
    return raw not in ("0", "false", "no", "off")


def _split_from_regime(regime: str) -> str:
    if regime == "train":
        return "train"
    if regime == "test":
        return "test"
    return "val"


def _find_batch_transfer(transfer_fn: Any) -> Optional[Any]:
    """Locate underlying `BatchTransfer` directly or inside nested `._inner` wrappers."""
    cur = transfer_fn
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if (
            hasattr(cur, "emb_table")
            and hasattr(cur, "beh_router")
            and hasattr(cur, "extra_stores")
            and hasattr(cur, "regime")
            and hasattr(cur, "device")
        ):
            return cur
        cur = getattr(cur, "_inner", None)
    return None


def _beh_router_uses_gpu_store(beh_router: Any) -> bool:
    """Check whether any manifold store in `beh_router` (including `.base` wrappers) uses GPU store."""
    cur = beh_router
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        stores = getattr(cur, "stores", ())
        for st in stores:
            cfg = getattr(st, "cfg", None)
            if cfg is not None and bool(getattr(cfg, "use_gpu_store", False)):
                return True
        cur = getattr(cur, "base", None)
    return False


def _to_cpu_tensor(val: Any, *, pin_memory: bool) -> torch.Tensor:
    t = val if isinstance(val, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(val))
    if t.device.type != "cpu":
        t = t.detach().cpu()
    if pin_memory and torch.cuda.is_available():
        try:
            t = t.pin_memory()
        except RuntimeError:
            pass
    return t


def _prefetch_cpu_payload(
    raw_batch: Mapping[str, Any],
    base_bt: Any,
    *,
    pin_memory: bool,
    beh_lock: Optional[threading.Lock] = None,
) -> Dict[str, Any]:
    """Execute ONLY pure-CPU lookups (`beh_router`, `extra_stores`, `teacher_mm`) in worker thread."""
    regime = str(base_bt.regime)
    beh_router = base_bt.beh_router
    extra_stores = tuple(base_bt.extra_stores or ())
    teacher_mm = getattr(base_bt, "teacher_mm", None)
    split_store = getattr(base_bt, "split_store", None)

    cm_cpu = raw_batch["cm"]
    hm_cpu = raw_batch["hm"]
    ci_cpu = raw_batch["ci"]
    hi_cpu = raw_batch["hi"]
    fid_cpu = raw_batch["fid"]
    rows_cpu = raw_batch["rows"]
    day_cpu = raw_batch["day"]
    cidx_cpu = raw_batch.get("_cidx")
    off_cpu = raw_batch.get("_off")

    beh_cpu: Optional[List[Dict[str, torch.Tensor]]] = None
    if beh_router is not None and len(beh_router) > 0 and not _beh_router_uses_gpu_store(beh_router):
        if beh_lock is not None:
            with beh_lock:
                raw_beh = beh_router.lookup_batch(
                    c_items=ci_cpu,
                    cm=cm_cpu,
                    h_items=hi_cpu,
                    hm=hm_cpu,
                    regime=regime,
                    days=day_cpu if regime == "train" else None,
                    device=None,
                )
        else:
            raw_beh = beh_router.lookup_batch(
                c_items=ci_cpu,
                cm=cm_cpu,
                h_items=hi_cpu,
                hm=hm_cpu,
                regime=regime,
                days=day_cpu if regime == "train" else None,
                device=None,
            )
        beh_cpu = []
        for entry in raw_beh:
            if isinstance(entry, Mapping):
                beh_cpu.append({bk: _to_cpu_tensor(bv, pin_memory=pin_memory) for bk, bv in entry.items()})
            else:
                beh_cpu.append(entry)

    extra_cpu: Optional[Dict[str, torch.Tensor]] = None
    if extra_stores:
        split_name = _split_from_regime(regime)
        fid_np = fid_cpu.numpy() if isinstance(fid_cpu, torch.Tensor) else np.asarray(fid_cpu)
        cm_np = (cm_cpu.numpy() if isinstance(cm_cpu, torch.Tensor) else np.asarray(cm_cpu)).astype(np.bool_)
        rows_np = rows_cpu.numpy() if isinstance(rows_cpu, torch.Tensor) else np.asarray(rows_cpu)
        cidx_np = (
            (cidx_cpu.numpy() if isinstance(cidx_cpu, torch.Tensor) else np.asarray(cidx_cpu))
            if cidx_cpu is not None
            else None
        )
        off_np = (
            (off_cpu.numpy() if isinstance(off_cpu, torch.Tensor) else np.asarray(off_cpu))
            if off_cpu is not None
            else None
        )
        extra_cpu = {}
        for store in extra_stores:
            arr = store.gather_batch(
                split=split_name,
                regime=regime,
                fid=fid_np,
                cm=cm_np,
                rows=rows_np,
                split_store=split_store,
                cidx=cidx_np,
                off=off_np,
            )
            extra_cpu[store.name] = _to_cpu_tensor(arr, pin_memory=pin_memory)

    tz_cpu: Optional[torch.Tensor] = None
    if "tz" not in raw_batch and teacher_mm is not None:
        cm_np = (cm_cpu.numpy() if isinstance(cm_cpu, torch.Tensor) else np.asarray(cm_cpu)).astype(np.bool_)
        if cidx_cpu is not None:
            cidx_np = cidx_cpu.numpy() if isinstance(cidx_cpu, torch.Tensor) else np.asarray(cidx_cpu)
            tz_np = np.asarray(teacher_mm[cidx_np], dtype=np.float32)
            tz_np = np.where(cm_np, tz_np, np.nan).astype(np.float32)
        else:
            tz_np = np.full(cm_np.shape, np.nan, dtype=np.float32)
            rows_np = rows_cpu.numpy() if isinstance(rows_cpu, torch.Tensor) else np.asarray(rows_cpu)
            if len(rows_np) > 0:
                tz_np[cm_np] = np.asarray(teacher_mm[rows_np], dtype=np.float32)
        tz_cpu = _to_cpu_tensor(tz_np, pin_memory=pin_memory)

    return {
        "beh_cpu": beh_cpu,
        "extra_cpu": extra_cpu,
        "tz_cpu": tz_cpu,
    }


@torch.no_grad()
def _finalize_prefetched_on_main_thread(
    raw_batch: Mapping[str, Any],
    pf: Mapping[str, Any],
    base_bt: Any,
    *,
    regime: Optional[str] = None,
    device: Optional[Any] = None,
    beh_lock: Optional[threading.Lock] = None,
) -> Dict[str, Any]:
    """Complete fast GPU transfer on main thread matching `ranker_core.data.batcher.to_device` bit-for-bit."""
    eff_reg = str(base_bt.regime if regime is None else regime)
    dev = torch.device(base_bt.device if device is None else device)
    non_blocking = dev.type == "cuda"

    cm_cpu = raw_batch["cm"]
    hm_cpu = raw_batch["hm"]
    ci_cpu = raw_batch["ci"]
    hi_cpu = raw_batch["hi"]
    fid_cpu = raw_batch["fid"]
    rows_cpu = raw_batch["rows"]
    day_cpu = raw_batch["day"]

    cm = cm_cpu.to(dev, non_blocking=non_blocking).bool()
    hm = hm_cpu.to(dev, non_blocking=non_blocking).bool()
    ce = raw_batch["ce"].to(dev, non_blocking=non_blocking)
    he = raw_batch["he"].to(dev, non_blocking=non_blocking)

    C, c_ok = base_bt.emb_table.lookup(ce, cm)
    H, h_ok = base_bt.emb_table.lookup(he, hm)

    out: Dict[str, Any] = {
        "cm": cm,
        "hm": hm,
        "c_ok": c_ok,
        "h_ok": h_ok,
        "C": C,
        "H": H,
        "U": raw_batch["U"].to(dev, non_blocking=non_blocking).float(),
        "cc": raw_batch["cc"].to(dev, non_blocking=non_blocking).long() * cm.long(),
        "hc": raw_batch["hc"].to(dev, non_blocking=non_blocking).long() * hm.long(),
        "et": raw_batch["et"].to(dev, non_blocking=non_blocking).long().clamp(0, 15) * hm.long(),
        "es": raw_batch["es"].to(dev, non_blocking=non_blocking).long().clamp(0, 31) * hm.long(),
        "f": raw_batch["f"].to(dev, non_blocking=non_blocking).float(),
        "hour": raw_batch["hour"].to(dev, non_blocking=non_blocking).float(),
        "rf": raw_batch["rf"].to(dev, non_blocking=non_blocking).bool(),
        "day": day_cpu.to(dev, non_blocking=non_blocking).long(),
        "ci": ci_cpu.to(dev, non_blocking=non_blocking).long(),
        "hi": hi_cpu.to(dev, non_blocking=non_blocking).long(),
        "rows": rows_cpu.to(dev, non_blocking=non_blocking).long(),
        "fid": fid_cpu.to(dev, non_blocking=non_blocking).long(),
    }

    if "y" in raw_batch:
        out["y"] = raw_batch["y"].to(dev, non_blocking=non_blocking).float() * cm.float()
    if "pos" in raw_batch:
        out["pos"] = raw_batch["pos"].to(dev, non_blocking=non_blocking).long()
    if "last" in raw_batch:
        out["last"] = raw_batch["last"].to(dev, non_blocking=non_blocking).long()
    if "ca" in raw_batch:
        out["ca"] = raw_batch["ca"].to(dev, non_blocking=non_blocking).float()
    if "ts" in raw_batch:
        out["ts"] = raw_batch["ts"].to(dev, non_blocking=non_blocking).long()
    if "horizon_h" in raw_batch:
        out["horizon_h"] = raw_batch["horizon_h"].to(dev, non_blocking=non_blocking).float()

    # Behavioral manifolds: move precomputed CPU lookup to GPU (or run GPU-store path on main thread)
    beh_cpu = pf.get("beh_cpu")
    if beh_cpu is not None:
        out["beh"] = [
            {bk: bv.to(dev, non_blocking=non_blocking) for bk, bv in entry.items()}
            if isinstance(entry, Mapping)
            else entry
            for entry in beh_cpu
        ]
    elif base_bt.beh_router is not None and len(base_bt.beh_router) > 0:
        if beh_lock is not None:
            with beh_lock:
                out["beh"] = base_bt.beh_router.lookup_batch(
                    c_items=ci_cpu,
                    cm=cm_cpu,
                    h_items=hi_cpu,
                    hm=hm_cpu,
                    regime=eff_reg,
                    days=day_cpu if eff_reg == "train" else None,
                    device=dev,
                )
        else:
            out["beh"] = base_bt.beh_router.lookup_batch(
                c_items=ci_cpu,
                cm=cm_cpu,
                h_items=hi_cpu,
                hm=hm_cpu,
                regime=eff_reg,
                days=day_cpu if eff_reg == "train" else None,
                device=dev,
            )

    extra_cpu = pf.get("extra_cpu")
    if extra_cpu is not None:
        out["extra_feats"] = {
            ek: ev.to(dev, non_blocking=non_blocking) for ek, ev in extra_cpu.items()
        }

    if "tz" in raw_batch:
        out["tz"] = raw_batch["tz"].to(dev, non_blocking=non_blocking).float()
    elif pf.get("tz_cpu") is not None:
        out["tz"] = pf["tz_cpu"].to(dev, non_blocking=non_blocking)

    return out


class _PrefetchAwareBatchTransfer:
    """Drop-in proxy around `BatchTransfer` consuming `_PREFETCH_KEY` when present."""

    def __init__(self, inner_bt: Any, *, beh_lock: Optional[threading.Lock] = None) -> None:
        object.__setattr__(self, "_inner", inner_bt)
        object.__setattr__(self, "_beh_lock", beh_lock)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    def __setattr__(self, key: str, value: Any) -> None:
        if key in ("_inner", "_beh_lock"):
            object.__setattr__(self, key, value)
        else:
            setattr(self._inner, key, value)

    def __call__(self, batch: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        req_regime = kwargs.get("regime")
        if (
            isinstance(batch, Mapping)
            and _PREFETCH_KEY in batch
            and (req_regime is None or str(req_regime) == str(self._inner.regime))
        ):
            pf = batch[_PREFETCH_KEY]
            return _finalize_prefetched_on_main_thread(
                batch,
                pf,
                self._inner,
                regime=req_regime,
                device=kwargs.get("device"),
                beh_lock=self._beh_lock,
            )
        if self._beh_lock is not None:
            with self._beh_lock:
                return self._inner(batch, **kwargs)
        return self._inner(batch, **kwargs)


class _AsyncPrefetchIterator:
    """1-batch-ahead single-worker CPU prefetch iterator with leak-free shutdown."""

    def __init__(
        self,
        source_iterable: Iterable[Mapping[str, Any]],
        base_bt: Any,
        *,
        pin_memory: bool,
        beh_lock: Optional[threading.Lock],
        prefetch_size: int = 1,
    ) -> None:
        self._source = source_iterable
        self._base_bt = base_bt
        self._pin_memory = bool(pin_memory)
        self._beh_lock = beh_lock
        self._q: "queue.Queue[Any]" = queue.Queue(maxsize=max(1, int(prefetch_size)))
        self._stop = threading.Event()
        self._closed = False
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="hstu_async_cpu_prefetch",
            daemon=True,
        )
        self._finalizer = weakref.finalize(self, _shutdown_worker, self._stop, self._q, self._thread)
        self._thread.start()

    def _put_with_stop(self, item: Any) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _worker_loop(self) -> None:
        try:
            for raw_batch in self._source:
                if self._stop.is_set():
                    break
                pf = _prefetch_cpu_payload(
                    raw_batch,
                    self._base_bt,
                    pin_memory=self._pin_memory,
                    beh_lock=self._beh_lock,
                )
                if self._stop.is_set():
                    break
                enriched = dict(raw_batch)
                enriched[_PREFETCH_KEY] = pf
                if not self._put_with_stop(("ok", enriched)):
                    break
        except BaseException as exc:
            self._put_with_stop(("err", exc))
        finally:
            if not self._stop.is_set():
                self._put_with_stop(("done", _SENTINEL))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _shutdown_worker(self._stop, self._q, self._thread)

    def __iter__(self) -> "_AsyncPrefetchIterator":
        return self

    def __next__(self) -> Dict[str, Any]:
        if self._closed:
            raise StopIteration
        kind, payload = self._q.get()
        if kind == "ok":
            return payload
        if kind == "err":
            self.close()
            raise payload
        self.close()
        raise StopIteration


def _shutdown_worker(stop_evt: threading.Event, q: "queue.Queue[Any]", thr: threading.Thread) -> None:
    stop_evt.set()
    # Drain queue so a blocked worker put() unblocks immediately.
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break
    if thr.is_alive() and thr is not threading.current_thread():
        thr.join(timeout=5.0)


class _AsyncPrefetchIterable:
    """Reusable iterable wrapper preserving `__len__` for PyTorch loaders."""

    def __init__(
        self,
        source_iterable: Iterable[Mapping[str, Any]],
        base_bt: Any,
        *,
        pin_memory: bool,
        beh_lock: Optional[threading.Lock],
        prefetch_size: int = 1,
    ) -> None:
        self._source = source_iterable
        self._base_bt = base_bt
        self._pin_memory = bool(pin_memory)
        self._beh_lock = beh_lock
        self._prefetch_size = int(prefetch_size)

    def __len__(self) -> int:
        return len(self._source)  # type: ignore[arg-type]

    def __iter__(self) -> _AsyncPrefetchIterator:
        return _AsyncPrefetchIterator(
            self._source,
            self._base_bt,
            pin_memory=self._pin_memory,
            beh_lock=self._beh_lock,
            prefetch_size=self._prefetch_size,
        )


def _install_prefetch_proxy_on_transfer(
    transfer_fn: Any,
    *,
    beh_lock: Optional[threading.Lock],
) -> Tuple[Any, Optional[Any]]:
    """Inject `_PrefetchAwareBatchTransfer` cleanly into `transfer_fn` (or nested `._inner`)."""
    if isinstance(transfer_fn, _PrefetchAwareBatchTransfer):
        return transfer_fn, transfer_fn._inner

    # Direct BatchTransfer
    if (
        hasattr(transfer_fn, "emb_table")
        and hasattr(transfer_fn, "beh_router")
        and hasattr(transfer_fn, "extra_stores")
        and hasattr(transfer_fn, "regime")
        and hasattr(transfer_fn, "device")
        and not hasattr(transfer_fn, "_inner")
    ):
        proxy = _PrefetchAwareBatchTransfer(transfer_fn, beh_lock=beh_lock)
        return proxy, transfer_fn

    # Nested wrapper such as _XpWrappedTransfer(inner=BatchTransfer)
    parent = transfer_fn
    seen: set[int] = set()
    while parent is not None and id(parent) not in seen:
        seen.add(id(parent))
        child = getattr(parent, "_inner", None)
        if child is None:
            break
        if isinstance(child, _PrefetchAwareBatchTransfer):
            return transfer_fn, child._inner
        if (
            hasattr(child, "emb_table")
            and hasattr(child, "beh_router")
            and hasattr(child, "extra_stores")
            and hasattr(child, "regime")
            and hasattr(child, "device")
            and not hasattr(child, "_inner")
        ):
            proxy = _PrefetchAwareBatchTransfer(child, beh_lock=beh_lock)
            object.__setattr__(parent, "_inner", proxy)
            return transfer_fn, child
        parent = child

    return transfer_fn, None


def explain_async_prefetch_bypass(
    transfer_fn: Any,
    *,
    enabled: Optional[bool] = None,
) -> str:
    """Return a concise human-readable reason why async prefetch would be bypassed."""
    eff_enabled = is_async_prefetch_enabled() if enabled is None else bool(enabled)
    if not eff_enabled:
        return "W4_ASYNC_PREFETCH=0"
    if transfer_fn is None:
        return "transfer_fn=None"
    base_bt = _find_batch_transfer(transfer_fn)
    if base_bt is None:
        return "non_standard_transfer"
    beh_ok = (
        base_bt.beh_router is not None
        and len(base_bt.beh_router) > 0
        and not _beh_router_uses_gpu_store(base_bt.beh_router)
    )
    has_cpu_work = (
        beh_ok
        or bool(base_bt.extra_stores)
        or (getattr(base_bt, "teacher_mm", None) is not None)
    )
    if not has_cpu_work:
        if base_bt.beh_router is not None and len(base_bt.beh_router) > 0 and _beh_router_uses_gpu_store(base_bt.beh_router):
            return "beh_use_gpu_store=True_and_no_extra_cpu_work"
        return "no_cpu_lookup_work"
    return "unknown"


def wrap_train_loop_async_prefetch(
    train_batches: Any,
    transfer_fn: Any,
    val_transfer_fn: Any = None,
    *,
    prefetch_size: int = 1,
    enabled: Optional[bool] = None,
) -> Tuple[Any, Any, Any, bool]:
    """Wrap `(train_batches, transfer_fn, val_transfer_fn)` with 1-batch-ahead CPU prefetch.

    Strictly applies to the training stream only (`val_transfer_fn` is only guarded by a
    shared `beh_lock` so mid-training eval never races with the background train worker).
    Returns ``(new_train_batches, new_transfer_fn, new_val_transfer_fn, active_bool)``.
    """
    eff_enabled = is_async_prefetch_enabled() if enabled is None else bool(enabled)
    if (not eff_enabled) or transfer_fn is None:
        return train_batches, transfer_fn, val_transfer_fn, False

    base_bt = _find_batch_transfer(transfer_fn)
    if base_bt is None:
        return train_batches, transfer_fn, val_transfer_fn, False

    has_cpu_work = (
        (base_bt.beh_router is not None and len(base_bt.beh_router) > 0 and not _beh_router_uses_gpu_store(base_bt.beh_router))
        or bool(base_bt.extra_stores)
        or (getattr(base_bt, "teacher_mm", None) is not None)
    )
    if not has_cpu_work:
        return train_batches, transfer_fn, val_transfer_fn, False

    beh_lock = threading.Lock()
    new_tf, resolved_bt = _install_prefetch_proxy_on_transfer(transfer_fn, beh_lock=beh_lock)
    if resolved_bt is None:
        return train_batches, transfer_fn, val_transfer_fn, False

    pin_mem = torch.device(resolved_bt.device).type == "cuda"

    if callable(train_batches):
        orig_fn = train_batches

        def _prefetched_train_batches_fn(epoch: int) -> _AsyncPrefetchIterable:
            return _AsyncPrefetchIterable(
                orig_fn(epoch),
                resolved_bt,
                pin_memory=pin_mem,
                beh_lock=beh_lock,
                prefetch_size=prefetch_size,
            )

        new_train_batches: Any = _prefetched_train_batches_fn
    else:
        new_train_batches = _AsyncPrefetchIterable(
            train_batches,
            resolved_bt,
            pin_memory=pin_mem,
            beh_lock=beh_lock,
            prefetch_size=prefetch_size,
        )

    new_val_tf = val_transfer_fn
    if val_transfer_fn is not None:
        orig_val_tf = val_transfer_fn

        def _locked_val_transfer(raw_b: Mapping[str, Any], **kw: Any) -> Any:
            with beh_lock:
                return orig_val_tf(raw_b, **kw)

        new_val_tf = _locked_val_transfer

    return new_train_batches, new_tf, new_val_tf, True


def install_export_oof_async_prefetch_hook(
    *,
    tag: str = "hstu_async_prefetch",
    prefetch_size: int = 2,
) -> bool:
    """Idempotently hook `Trainer.export_oof_predictions` with ordered CPU async prefetch."""
    from ranker_core.training.trainer import Trainer

    if getattr(Trainer.export_oof_predictions, "_hstu_async_oof_hooked", False):
        return False

    orig_export_oof = Trainer.export_oof_predictions

    def _hstu_export_oof(
        self: Any,
        out_path: Any,
        oof_batches: Any,
        *args: Any,
        transfer_fn: Any = None,
        **kwargs: Any,
    ) -> Any:
        oof_batches_pf, transfer_pf, _, pf_on = wrap_train_loop_async_prefetch(
            oof_batches,
            transfer_fn,
            val_transfer_fn=None,
            prefetch_size=prefetch_size,
        )
        if pf_on:
            print(
                f"[{tag}] export-oof CPU async prefetch ACTIVE "
                f"(prefetch_size={prefetch_size}, ordered FIFO; W4_ASYNC_PREFETCH=0 to disable)",
                flush=True,
            )
        return orig_export_oof(
            self,
            out_path,
            oof_batches_pf,
            *args,
            transfer_fn=transfer_pf,
            **kwargs,
        )

    setattr(_hstu_export_oof, "_hstu_async_oof_hooked", True)
    Trainer.export_oof_predictions = _hstu_export_oof  # type: ignore[method-assign]
    return True


__all__ = [
    "enable_fast_cuda_math",
    "explain_async_prefetch_bypass",
    "install_export_oof_async_prefetch_hook",
    "is_async_prefetch_enabled",
    "wrap_train_loop_async_prefetch",
]
