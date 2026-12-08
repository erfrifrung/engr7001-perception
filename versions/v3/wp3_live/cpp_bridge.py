"""Safe optional loader for the native C++17 _wp3_cpp_core pybind11 module.

Controls:
- Default: auto-enable if ``_wp3_cpp_core`` is compiled and importable.
- Set ``WP3_CPP_CORE=0`` (or ``false``/``off``) to force the pure-Python reference path.
- Set ``WP3_CPP_CORE=required`` to raise an ImportError if the native module is absent
  (prevents silent fallback during performance benchmarks).
"""
from __future__ import annotations

import os
from typing import Any

_MOD: Any | None = None
_LOAD_ERROR: str = ""
_INIT_DONE: bool = False


def _ensure_loaded() -> None:
    global _MOD, _LOAD_ERROR, _INIT_DONE
    if _INIT_DONE:
        return
    _INIT_DONE = True
    try:
        from . import _wp3_cpp_core as mod  # type: ignore[attr-defined]
        _MOD = mod
        _LOAD_ERROR = ""
    except Exception as exc:
        _MOD = None
        _LOAD_ERROR = repr(exc)


def cpp_core_mode() -> str:
    return os.environ.get("WP3_CPP_CORE", "auto").strip().lower()


def get_cpp_core() -> Any | None:
    """Return the loaded C++ module if enabled, else None (raises if WP3_CPP_CORE=required)."""
    mode = cpp_core_mode()
    if mode in ("0", "false", "off", "no"):
        return None
    _ensure_loaded()
    if _MOD is None and mode in ("required", "strict", "on"):
        raise ImportError(f"WP3_CPP_CORE={mode!r} but _wp3_cpp_core failed to load: {_LOAD_ERROR}")
    return _MOD


def cpp_core_status() -> dict[str, Any]:
    mode = cpp_core_mode()
    _ensure_loaded()
    active = _MOD is not None and mode not in ("0", "false", "off", "no")
    return {
        "mode": mode,
        "available": _MOD is not None,
        "active": active,
        "abi_version": int(getattr(_MOD, "ABI_VERSION", 0)) if _MOD is not None else 0,
        "error": _LOAD_ERROR,
    }
