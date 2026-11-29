"""Runtime backend selector (`DM100_BACKEND=auto|cpp|python`) for C++20 accelerated kernels.

Preserves frozen Python `v2.0.0` as an always-available Golden Reference oracle:
  - `DM100_BACKEND=auto` (default): uses compiled C++20 `dm100_3d._dm100_cpp` when available.
  - `DM100_BACKEND=python`: forces pure Python `v2.0.0` reference path (for A/B equivalence tests).
  - `DM100_BACKEND=cpp`: requires C++20 `_dm100_cpp` (raises ImportError if extension is absent).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType

_CPP_MOD: ModuleType | None = None
_CPP_IMPORT_ERROR: Exception | None = None

try:
    from dm100_3d import _dm100_cpp as _loaded_cpp  # type: ignore[attr-defined]

    _CPP_MOD = _loaded_cpp
except Exception as exc:  # pragma: no cover - fallback when extension not compiled
    _CPP_IMPORT_ERROR = exc

_ACTIVE_NAME: str = "python"
_ACTIVE_CPP: ModuleType | None = None


def _resolve_mode(mode: str) -> tuple[str, ModuleType | None]:
    m = mode.strip().lower()
    if m == "python":
        return "python", None
    if m == "cpp":
        if _CPP_MOD is None:
            raise ImportError(
                f"DM100_BACKEND=cpp requested, but dm100_3d._dm100_cpp is unavailable: "
                f"{_CPP_IMPORT_ERROR!r}"
            )
        return "cpp", _CPP_MOD
    if _CPP_MOD is not None:
        return "cpp", _CPP_MOD
    return "python", None


def refresh_backend_cache(mode: str | None = None) -> str:
    """Refresh cached backend state from `mode` or `DM100_BACKEND` environment variable."""
    global _ACTIVE_NAME, _ACTIVE_CPP
    raw = os.environ.get("DM100_BACKEND", "auto") if mode is None else mode
    _ACTIVE_NAME, _ACTIVE_CPP = _resolve_mode(raw)
    return _ACTIVE_NAME


@contextmanager
def backend_override(mode: str) -> Iterator[str]:
    """Temporarily override active backend ('cpp', 'python', or 'auto') inside a `with` block."""
    global _ACTIVE_NAME, _ACTIVE_CPP
    prev_name, prev_cpp = _ACTIVE_NAME, _ACTIVE_CPP
    try:
        name = refresh_backend_cache(mode)
        yield name
    finally:
        _ACTIVE_NAME, _ACTIVE_CPP = prev_name, prev_cpp


def active_backend_name() -> str:
    """Return active backend ('cpp' or 'python')."""
    return _ACTIVE_NAME


def get_cpp_backend() -> ModuleType | None:
    """Return compiled C++20 module if active, else `None` (hot-path O(1) cached lookup)."""
    return _ACTIVE_CPP


def cpp_module_available() -> bool:
    """Return True if the compiled C++20 `_dm100_cpp` extension is importable."""
    return _CPP_MOD is not None


refresh_backend_cache()
