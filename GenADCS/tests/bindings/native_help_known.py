"""Bindings that test_native_help.py still accepts without help text.

Each list holds the names of one extension module. Add the help text to the
binding and delete its entry: the test fails for an entry that passes, so
these lists only shrink.
"""

from __future__ import annotations

# C++ (pybind11). A constructor would be listed as Class.__init__.
CPP_KNOWN: dict[str, frozenset[str]] = {}

# Rust (PyO3). The text of a class also serves its constructor.
RUST_KNOWN: dict[str, frozenset[str]] = {}
