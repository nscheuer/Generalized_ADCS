"""Resolve the environment's DE421 file once when preparing native runtimes."""

from typing import Any

from GenADCS.backends.python.environment.ephemeris.de421 import DE421

_DEFAULT_KERNEL = str(DE421._packaged_ephemeris_path())


def _kernel_path(ephemeris: object | None) -> str:
    """OBC conditions can use packaged DE421 when the environment has no ephemeris."""
    if ephemeris is None:
        return _DEFAULT_KERNEL
    if isinstance(ephemeris, DE421):
        return ephemeris._path
    # The C++ and Rust DE421 bindings expose their file as filepath.
    path = getattr(ephemeris, "filepath", None)
    if type(ephemeris).__name__ != "DE421" or not path:
        raise TypeError("native propagation requires a file-backed DE421 ephemeris")
    return str(path)


def ephemeris_path(ephemeris: object | None, lunisolar: Any, mass: float) -> str:
    """The recorded force and propagated acceleration must use the same mass and file."""
    path = _kernel_path(ephemeris)
    if lunisolar is not None and (
        lunisolar.mass != mass or _kernel_path(lunisolar.ephemeris) != path
    ):
        raise ValueError(
            "third_body_model mass or ephemeris differs from the simulation configuration"
        )
    return path
