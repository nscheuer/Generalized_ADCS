"""Progress bar helper that logs Numba kernels as they compile."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from numba.core import event


def _kernel_label(ev: Any) -> str:
    """Return a concise ``file.py:qualname`` label for a ``numba:compile`` event."""
    data = getattr(ev, "data", None) or {}
    dispatcher = data.get("dispatcher")
    py_func = getattr(dispatcher, "py_func", None)
    if py_func is None:
        return "<unknown>"
    code = getattr(py_func, "__code__", None)
    filename = os.path.basename(code.co_filename) if code is not None else "<unknown>"
    qualname = getattr(py_func, "__qualname__", getattr(py_func, "__name__", "<unknown>"))
    return f"{filename}:{qualname}"


class _CompileProgressListener(event.Listener):
    """Log each ``numba:compile`` start/finish event through a ``tqdm`` bar."""

    def __init__(self, bar: Any) -> None:
        self._bar = bar
        self._stack: list[tuple[str, float]] = []

    def on_start(self, ev: Any) -> None:
        label = _kernel_label(ev)
        self._stack.append((label, time.perf_counter()))
        self._bar.set_postfix_str(f"compiling {label}", refresh=True)
        self._bar.write(f"Compiling {label}", file=sys.stderr)

    def on_end(self, ev: Any) -> None:
        now = time.perf_counter()
        if self._stack:
            label, started = self._stack.pop()
            elapsed = now - started
        else:
            label = _kernel_label(ev)
            elapsed = 0.0
        status = "Compiled" if ev.status == event.EventStatus.END else "Failed compiling"
        self._bar.write(f"{status} {label} ({elapsed:.2f}s)", file=sys.stderr)
        if self._stack:
            self._bar.set_postfix_str(f"compiling {self._stack[-1][0]}", refresh=True)
        else:
            self._bar.set_postfix_str("", refresh=True)


@contextmanager
def compile_progress_bar(desc: str = "Compiling Numba kernels") -> Iterator[Any]:
    """Show a single-stage ``tqdm`` bar and log each Numba kernel compiled inside."""
    from tqdm import tqdm

    with tqdm(total=1, desc=desc, unit="stage", dynamic_ncols=True) as bar:
        with event.install_listener("numba:compile", _CompileProgressListener(bar)):
            yield bar
        bar.update(1)
