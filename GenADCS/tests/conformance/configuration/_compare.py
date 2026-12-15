"""Field-by-field comparison of two configuration objects, written for the tests.

It does not use the codec: it walks the public attributes and properties of
both objects and compares numbers and arrays by their bytes.
"""

from __future__ import annotations

import struct

import numpy as np

# Caches and run-time state that a constructor derives again from the saved fields.
SKIP = frozenset({"_runtime", "_configuration", "_native", "_record", "kernel"})


def _names(obj) -> list[str]:
    names = set(getattr(obj, "__dict__", {}) or {})
    for cls in type(obj).__mro__[:-1]:
        names.update(getattr(cls, "__slots__", ()) or ())
        names.update(key for key, value in vars(cls).items()
                     if isinstance(value, property) or type(value).__name__ == "getset_descriptor")
    return sorted(name for name in names if not name.startswith("__") and name not in SKIP)


def _ours(obj) -> bool:
    module = type(obj).__module__ or ""
    return module.startswith("GenADCS.") or (module == "builtins" and type(obj).__name__[0].isupper())


def differences(a, b, path: str = "object", depth: int = 0) -> list[str]:
    """Return the paths at which ``a`` and ``b`` differ."""
    if depth > 20:
        return []
    if a is None or b is None:
        return [] if a is b else [path]
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        same = (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype
                and a.shape == b.shape and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())
        return [] if same else [path]
    if isinstance(a, (float, np.floating)):
        same = type(a) is type(b) and struct.pack("<d", float(a)) == struct.pack("<d", float(b))
        return [] if same else [path]
    if isinstance(a, (bool, int, str, np.integer, np.bool_, type)):
        return [] if type(a) is type(b) and a == b else [path]
    if isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return [path]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]", depth + 1)]
    if isinstance(a, (set, frozenset)):
        return [] if set(a) == set(b) else [path]
    if isinstance(a, dict):
        if not isinstance(b, dict) or len(a) != len(b):
            return [path]
        out = []
        for (ka, va), (kb, vb) in zip(a.items(), b.items()):
            out += differences(ka, kb, f"{path}<key>", depth + 1) + differences(va, vb, f"{path}[{ka!r}]", depth + 1)
        return out
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} became {type(b).__name__}"]
    if callable(a) and not _ours(a):
        return []
    if not _ours(a):
        return [] if a == b else [path]
    out = []
    for name in _names(a):
        try:
            x = getattr(a, name)
        except Exception:  # noqa: BLE001 - a property that needs a running simulation
            continue
        if callable(x) and not _ours(x) and not isinstance(x, type):
            continue
        try:
            y = getattr(b, name)
        except Exception:  # noqa: BLE001
            out.append(f"{path}.{name}")
            continue
        out += differences(x, y, f"{path}.{name}", depth + 1)
    return out
