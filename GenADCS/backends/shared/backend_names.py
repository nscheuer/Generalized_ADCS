"""Backend names accepted by ``simulate(..., backend=...)``.

Names are case-sensitive: ``"Python"``, ``"C"`` (or ``"cpp"``) and ``"Rust"``
(or ``"rust"``), the same set ``simulate()`` has always accepted.
"""

from __future__ import annotations

BACKENDS = ("Python", "C", "Rust")

_ACCEPTED = {
    "Python": "Python",
    "C": "C",
    "cpp": "C",
    "Rust": "Rust",
    "rust": "Rust",
}


def normalize_backend(name: str) -> str:
    """Return the canonical backend name (``"Python"``, ``"C"`` or ``"Rust"``).

    Only the exact names are accepted; ``"cpp"`` maps to ``"C"`` and
    ``"rust"`` to ``"Rust"``::

        normalize_backend("cpp")     # "C"
        normalize_backend("python")  # ValueError
    """
    canonical = _ACCEPTED.get(name) if isinstance(name, str) else None
    if canonical is None:
        raise ValueError(f"unknown backend {name!r}; choose 'Python', 'C' (or 'cpp') or 'Rust' (or 'rust')")
    return canonical
