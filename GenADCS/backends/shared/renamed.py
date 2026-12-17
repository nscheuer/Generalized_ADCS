"""Old argument names that still work for now."""

from __future__ import annotations

import functools
import warnings
from typing import Any, TypeVar

T = TypeVar("T", bound=type)


def accept_alt(cls: T) -> T:
    """Let the constructor of ``cls`` still take ``alt=`` for ``alt_km=``, with a warning."""
    constructor = cls.__init__

    @functools.wraps(constructor)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        if "alt" in kwargs and "alt_km" not in kwargs:
            warnings.warn(
                "alt is now called alt_km (still in kilometres); alt will be removed later",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs["alt_km"] = kwargs.pop("alt")
        constructor(self, *args, **kwargs)

    cls.__init__ = __init__
    return cls
