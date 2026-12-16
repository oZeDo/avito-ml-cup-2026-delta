"""File hashing, canonical JSON fingerprinting, atomic writes, and experiment ledger."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Union


def _normalize_for_json(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _normalize_for_json(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, Mapping):
        return {str(k): _normalize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_normalize_for_json(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_normalize_for_json(v) for v in obj)
    # Handle numpy/torch scalar values lazily without importing heavy modules if unneeded.
    if hasattr(obj, "item") and callable(obj.item) and type(obj).__module__.split(".")[0] in ("numpy", "torch"):
        return obj.item()
    return obj


def sha256_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    """Compute the full 64-hex SHA-256 digest of a file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for SHA-256: {p}")
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        while True:
            chunk = fp.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def head1m_sha16(path: Union[str, Path]) -> str:
    """Compute first 16 hex chars of SHA-256 over the first 1 MiB of a file.

    Matches ``runner_v2/preflight_and_watch.py::head1m_sha16`` bit-for-bit.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for head1m_sha16: {p}")
    with open(p, "rb") as fp:
        return hashlib.sha256(fp.read(1 << 20)).hexdigest()[:16]


def sha256_dict(obj: Any, length: int = 16) -> str:
    """Compute deterministic SHA-256 digest of a JSON-serializable structure."""
    normalized = _normalize_for_json(obj)
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if length <= 0 or length >= len(digest):
        return digest
    return digest[:length]


def atomic_write_json(
    path: Union[str, Path],
    obj: Any,
    *,
    indent: int = 2,
    sort_keys: bool = True,
) -> Path:
    """Atomically serialize ``obj`` as UTF-8 JSON to ``path`` via sibling temp + ``os.replace``."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_normalize_for_json(obj), indent=indent, sort_keys=sort_keys) + "\n"
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return dst


def _extract_nested(record: Mapping[str, Any], key: str) -> Any:
    if key in record:
        return record[key]
    cur: Any = record
    for part in key.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


class ExperimentLedger:
    """Append-only JSONL ledger tracking experiment runs, metrics, and provenance."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)

    def append(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        """Append one experiment record to the JSONL ledger with UTC timestamp."""
        entry = _normalize_for_json(dict(record))
        if "recorded_at" not in entry:
            entry["recorded_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
        with open(self.path, "a", encoding="utf-8", newline="\n") as fp:
            fp.write(line)
            fp.flush()
            os.fsync(fp.fileno())
        return entry

    def load_all(self) -> List[Dict[str, Any]]:
        """Load all records from the JSONL ledger in chronological append order."""
        if not self.path.is_file():
            return []
        records: List[Dict[str, Any]] = []
        with open(self.path, "r", encoding="utf-8") as fp:
            for lineno, raw in enumerate(fp, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Malformed JSONL in ledger {self.path} at line {lineno}: {exc}"
                    ) from exc
                if not isinstance(obj, dict):
                    raise ValueError(
                        f"Expected JSON object in ledger {self.path} at line {lineno}, "
                        f"got {type(obj).__name__}"
                    )
                records.append(obj)
        return records

    def find_by_tag(self, tag: str) -> List[Dict[str, Any]]:
        """Return all ledger records matching ``tag`` (top-level or ``config.tag``)."""
        out: List[Dict[str, Any]] = []
        for rec in self.load_all():
            rec_tag = rec.get("tag")
            if rec_tag is None and isinstance(rec.get("config"), Mapping):
                rec_tag = rec["config"].get("tag")
            if rec_tag == tag:
                out.append(rec)
        return out

    def best_by(
        self,
        metric_key: str,
        *,
        higher_is_better: bool = True,
        filter_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return the best ledger record for ``metric_key`` (supports flat or dot-path keys)."""
        best_rec: Optional[Dict[str, Any]] = None
        best_val: Optional[float] = None
        for rec in self.load_all():
            if filter_fn is not None and not filter_fn(rec):
                continue
            raw_val = _extract_nested(rec, metric_key)
            if raw_val is None or isinstance(raw_val, bool):
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                continue
            if best_val is None:
                best_val = val
                best_rec = rec
            elif higher_is_better and val > best_val:
                best_val = val
                best_rec = rec
            elif (not higher_is_better) and val < best_val:
                best_val = val
                best_rec = rec
        return best_rec


__all__ = [
    "sha256_file",
    "head1m_sha16",
    "sha256_dict",
    "atomic_write_json",
    "ExperimentLedger",
]
