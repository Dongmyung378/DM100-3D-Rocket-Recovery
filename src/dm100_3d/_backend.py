"""Runtime backend selector (`DM100_BACKEND=auto|cpp_full|cpp|cpp_kernels|python`) for C++20 engine.

Preserves frozen Python `v2.0.0` as an always-available Golden Reference oracle:
  - `DM100_BACKEND=auto` (default): uses full C++20 episode engine (`cpp_full`) when available.
  - `DM100_BACKEND=cpp_full` / `cpp`: requires compiled C++20 `_dm100_cpp` full engine.
  - `DM100_BACKEND=cpp_kernels`: v2.1 hybrid mode (Python 50 Hz loop + C++20 per-step kernels).
  - `DM100_BACKEND=python`: forces pure Python reference path (for A/B equivalence tests).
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
_ACTIVE_FULL_ENGINE: bool = False


def _resolve_mode(mode: str) -> tuple[str, ModuleType | None, bool]:
    m = mode.strip().lower()
    if m == "python":
        return "python", None, False
    if m in ("cpp", "cpp_full", "cpp_kernels"):
        if _CPP_MOD is None:
            raise ImportError(
                f"DM100_BACKEND={m} requested, but dm100_3d._dm100_cpp is unavailable: "
                f"{_CPP_IMPORT_ERROR!r}"
            )
        use_full = (m != "cpp_kernels") and hasattr(_CPP_MOD, "run_episode_cpp")
        # Preserve legacy active_backend_name() == "cpp" for "cpp" while exposing explicit names
        return m, _CPP_MOD, use_full
    if _CPP_MOD is not None:
        return "cpp", _CPP_MOD, hasattr(_CPP_MOD, "run_episode_cpp")
    return "python", None, False


def refresh_backend_cache(mode: str | None = None) -> str:
    """Refresh cached backend state from `mode` or `DM100_BACKEND` environment variable."""
    global _ACTIVE_NAME, _ACTIVE_CPP, _ACTIVE_FULL_ENGINE
    raw = os.environ.get("DM100_BACKEND", "auto") if mode is None else mode
    _ACTIVE_NAME, _ACTIVE_CPP, _ACTIVE_FULL_ENGINE = _resolve_mode(raw)
    return _ACTIVE_NAME


@contextmanager
def backend_override(mode: str) -> Iterator[str]:
    """Temporarily override active backend inside a `with` block."""
    global _ACTIVE_NAME, _ACTIVE_CPP, _ACTIVE_FULL_ENGINE
    prev_name, prev_cpp, prev_full = _ACTIVE_NAME, _ACTIVE_CPP, _ACTIVE_FULL_ENGINE
    try:
        name = refresh_backend_cache(mode)
        yield name
    finally:
        _ACTIVE_NAME, _ACTIVE_CPP, _ACTIVE_FULL_ENGINE = prev_name, prev_cpp, prev_full


def active_backend_name() -> str:
    """Return active backend name ('cpp', 'cpp_full', 'cpp_kernels', or 'python')."""
    return _ACTIVE_NAME


def get_cpp_backend() -> ModuleType | None:
    """Return compiled C++20 module if active, else `None` (hot-path O(1) cached lookup)."""
    return _ACTIVE_CPP


def use_cpp_full_engine() -> bool:
    """Return True if full C++20 50 Hz episode runner (`run_episode_cpp`) is active."""
    return _ACTIVE_FULL_ENGINE


def cpp_module_available() -> bool:
    """Return True if the compiled C++20 `_dm100_cpp` extension is importable."""
    return _CPP_MOD is not None


refresh_backend_cache()
