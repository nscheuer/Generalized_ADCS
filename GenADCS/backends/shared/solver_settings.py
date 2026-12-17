"""Check the settings a ``Solver`` shares with its ``CoupledSolver``."""

import warnings
from typing import Any


def check_coupled_settings(
    coupled: Any,
    tf: float | None,
    progress: bool,
    progress_chunk_steps: int,
    stacklevel: int = 2,
) -> None:
    """Report settings that ``Solver(coupled=...)`` would ignore.

    The ``CoupledSolver``'s own values are the ones used. The ``Solver`` classes
    of all three backends call this function.

    :param coupled: The ``CoupledSolver``.
    :param tf: Final time given to the ``Solver`` in seconds, or ``None``.
    :param progress: ``progress`` given to the ``Solver``.
    :param progress_chunk_steps: ``progress_chunk_steps`` given to the ``Solver``.
    :param stacklevel: Stack level of the warning, counted from this function.
    :raises ValueError: If ``tf`` differs from the ``CoupledSolver``'s.
    """
    used = "which is the one used; set it on the CoupledSolver"
    if tf is not None and tf != coupled.tf:
        raise ValueError(f"tf={tf!r} differs from the CoupledSolver's {coupled.tf!r}, {used}")
    # A default cannot be told apart from a value the caller left out.
    settings = (("progress", progress, True), ("progress_chunk_steps", progress_chunk_steps, 500))
    for name, value, default in settings:
        own = getattr(coupled, name)
        if value not in (default, own):
            warnings.warn(
                f"{name}={value!r} differs from the CoupledSolver's {own!r}, {used}",
                stacklevel=stacklevel,
            )
