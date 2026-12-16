"""Component registries and safe idea/promoted plugin discovery for ``ranker_core``."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Callable, Dict, Iterator, List, Optional, Union

from .types import SchemaError

_SKIP_DIR_NAMES = frozenset({"_archive", "archive", "_template", "__pycache__"})
_LOADED_PLUGINS: Dict[Path, ModuleType] = {}


class Registry:
    """Lightweight named factory registry supporting decorator and direct registration."""

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise SchemaError(f"Registry name must be non-empty str, got {name!r}")
        self.name = name
        self._items: Dict[str, Any] = {}

    def register(
        self,
        name: str,
        obj: Any = None,
        *,
        overwrite: bool = False,
    ) -> Any:
        """Register ``obj`` under ``name``, or return a class/function decorator."""
        if not isinstance(name, str) or not name.strip():
            raise SchemaError(f"Registry {self.name!r} key must be non-empty str, got {name!r}")

        def _attach(target: Any) -> Any:
            if name in self._items and not overwrite:
                raise SchemaError(
                    f"Duplicate registration for {name!r} in registry {self.name!r} "
                    f"(existing={self._items[name]!r}, new={target!r})"
                )
            self._items[name] = target
            return target

        if obj is not None:
            return _attach(obj)
        return _attach

    def get(self, name: str) -> Any:
        if name not in self._items:
            raise KeyError(
                f"Unknown entry {name!r} in registry {self.name!r}. "
                f"Available: {sorted(self._items)}"
            )
        return self._items[name]

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        factory = self.get(name)
        return factory(*args, **kwargs)

    def list(self) -> List[str]:
        return sorted(self._items.keys())

    def contains(self, name: str) -> bool:
        return name in self._items

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[str]:
        return iter(self.list())

    def __repr__(self) -> str:
        return f"Registry(name={self.name!r}, entries={self.list()!r})"


ARCHITECTURES = Registry("architectures")
INPUT_MODULES = Registry("input_modules")
LOSSES = Registry("losses")
POS_BIASES = Registry("pos_biases")
FEATURE_BUILDERS = Registry("feature_builders")
POSTPROCESSORS = Registry("postprocessors")

ALL_REGISTRIES: Dict[str, Registry] = {
    "architectures": ARCHITECTURES,
    "input_modules": INPUT_MODULES,
    "losses": LOSSES,
    "pos_biases": POS_BIASES,
    "feature_builders": FEATURE_BUILDERS,
    "postprocessors": POSTPROCESSORS,
}


def _is_archived_idea_dir(idea_dir: Path) -> bool:
    name = idea_dir.name
    if name in _SKIP_DIR_NAMES or name.startswith(".") or name.startswith("_"):
        return True
    if (idea_dir / "ARCHIVED").exists() or (idea_dir / ".archived").exists():
        return True
    meta_path = idea_dir / "meta.json"
    if meta_path.is_file():
        try:
            with open(meta_path, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
            if isinstance(meta, dict) and str(meta.get("status", "")).strip().lower() == "archived":
                return True
        except (OSError, json.JSONDecodeError):
            pass
    return False


def _import_plugin_file(plugin_path: Path) -> ModuleType:
    resolved = plugin_path.resolve()
    cached = _LOADED_PLUGINS.get(resolved)
    if cached is not None:
        return cached

    path_hash = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    stem = resolved.parent.name if resolved.name == "plugin.py" else resolved.stem
    safe_stem = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in stem)
    mod_name = f"ranker_core_plugin_{safe_stem}_{path_hash}"

    existing = sys.modules.get(mod_name)
    if existing is not None:
        _LOADED_PLUGINS[resolved] = existing
        return existing

    spec = importlib.util.spec_from_file_location(mod_name, str(resolved))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for plugin: {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
        hook: Optional[Callable[[], Any]] = getattr(module, "register_plugin", None)
        if callable(hook):
            hook()
    except BaseException:
        sys.modules.pop(mod_name, None)
        raise

    _LOADED_PLUGINS[resolved] = module
    return module


def discover_idea_plugins(
    ideas_root: Optional[Union[str, Path]] = None,
    promoted_root: Optional[Union[str, Path]] = None,
) -> List[str]:
    """Safely discover and import non-archived idea plugins and promoted plugins.

    Deduplicates imports by resolved path so calling this function multiple times
    is strictly idempotent and never triggers duplicate-registration errors.

    Args:
        ideas_root: Root directory containing per-idea subfolders with ``plugin.py``.
            Defaults to ``<repo_root>/ideas``.
        promoted_root: Root directory containing promoted plugins (either
            ``<name>/plugin.py`` or ``<name>.py``). Defaults to ``<pkg_root>/plugins``.

    Returns:
        Sorted list of resolved plugin file paths imported (or already loaded)
        during this discovery pass.
    """
    pkg_root = Path(__file__).resolve().parents[1]
    repo_root = pkg_root.parent

    i_root = Path(ideas_root) if ideas_root is not None else (repo_root / "ideas")
    p_root = Path(promoted_root) if promoted_root is not None else (pkg_root / "plugins")

    candidates: List[Path] = []

    if i_root.is_dir():
        for child in sorted(i_root.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or _is_archived_idea_dir(child):
                continue
            plugin_file = child / "plugin.py"
            if plugin_file.is_file():
                candidates.append(plugin_file.resolve())

    if p_root.is_dir():
        for child in sorted(p_root.iterdir(), key=lambda p: p.name):
            if child.name.startswith(".") or child.name.startswith("_") or child.name in _SKIP_DIR_NAMES:
                continue
            if child.is_dir():
                plugin_file = child / "plugin.py"
                if plugin_file.is_file():
                    candidates.append(plugin_file.resolve())
            elif child.is_file() and child.suffix == ".py" and child.name != "__init__.py":
                candidates.append(child.resolve())

    # Preserve deterministic order while deduplicating paths if roots overlap.
    unique_paths: List[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        if p not in seen:
            seen.add(p)
            unique_paths.append(p)

    loaded: List[str] = []
    for p in unique_paths:
        _import_plugin_file(p)
        loaded.append(str(p))
    return loaded


__all__ = [
    "Registry",
    "ARCHITECTURES",
    "INPUT_MODULES",
    "LOSSES",
    "POS_BIASES",
    "FEATURE_BUILDERS",
    "POSTPROCESSORS",
    "ALL_REGISTRIES",
    "discover_idea_plugins",
]
