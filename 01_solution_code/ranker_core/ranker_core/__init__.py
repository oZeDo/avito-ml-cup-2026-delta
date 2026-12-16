"""Avito Lab: modular CTR & ranking experimentation package."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "ExperimentConfig": ("ranker_core.core.config", "ExperimentConfig"),
    "core": ("ranker_core.core", None),
    "cli": ("ranker_core.cli", None),
}

__all__ = ["__version__", "ExperimentConfig"]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name) if attr_name is not None else module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
