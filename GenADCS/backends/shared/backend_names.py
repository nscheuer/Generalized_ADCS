"""Backend names accepted by ``simulate(..., backend=...)``, in any letter case."""

from __future__ import annotations

BACKENDS = ("Python", "C", "Rust")

_ALIASES = {
    "python": "Python",
    "c": "C",
    "cpp": "C",
    "c++": "C",
    "rust": "Rust",
}


def normalize_backend(name: str) -> str:
    """Return the canonical backend name (``"Python"``, ``"C"`` or ``"Rust"``).

    Letter case is ignored, and ``"cpp"`` and ``"C++"`` mean the C++ backend::

        normalize_backend("python")  # "Python"
        normalize_backend("CPP")     # "C"
    """
    canonical = _ALIASES.get(str(name).strip().lower())
    if canonical is None:
        raise ValueError(f"unknown backend {name!r}; choose Python, C (also cpp or C++) or Rust, in any letter case")
    return canonical
