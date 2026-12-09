"""Locate the CelesTrak space-weather file and warn about uncovered epochs.

Python-side orchestration shared by the three backends' ``SpaceWeather``
classes and ``simulate`` entry points. No numerics happen here: each backend
parses the file and looks up indices natively.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np

#: CelesTrak's full space-weather record, updated daily.
SPACE_WEATHER_URL = "https://celestrak.org/SpaceData/SW-All.csv"
SPACE_WEATHER_FILENAME = "SW-All.csv"


def space_weather_cache_dir() -> Path:
    """Per-user directory that holds the downloaded ``SW-All.csv``.

    It sits next to the viewer assets in the GenADCS user directory
    (``GENADCS_VIEWER_DIR``'s parent when that variable is set).
    """
    from GenADCS.backends.shared.viewer.asset_manager import user_viewer_dir

    return user_viewer_dir().parent / "space_weather"


def space_weather_file(
    path: str | Path | None = None,
    *,
    allow_download: bool = False,
    interactive: bool = True,
) -> Path:
    r"""Return a local ``SW-All.csv``, downloading it when missing.

    :param path: Explicit file location, or ``None`` for the user cache.
    :type path: str | pathlib.Path | None
    :param allow_download: Download without asking for confirmation.
    :type allow_download: bool
    :param interactive: Ask for confirmation on a terminal.
    :type interactive: bool
    :return: Path of the file.
    :rtype: pathlib.Path
    :raises FileNotFoundError: If the file is missing and the download is
        declined or cannot be confirmed.
    """
    from GenADCS.backends.shared.viewer.asset_manager import Asset, AssetManager

    asset = Asset("space weather", SPACE_WEATHER_URL, SPACE_WEATHER_FILENAME)
    manager = AssetManager(
        registry={"space_weather": asset},
        locations=[],
        cache_dir=space_weather_cache_dir(),
    )
    return manager.get(
        "space_weather",
        destination=path,
        interactive=interactive,
        allow_download=allow_download,
    )


def space_weather_runtime(atmosphere: Any) -> dict[str, Any]:
    r"""Arrays that carry an atmosphere's index settings into compiled loops.

    Works for the ``NRLMSISE00`` of any backend. A model without index
    settings (or ``None``) gives the fixed 150/150/4 indices.

    :param atmosphere: Atmosphere model.
    :type atmosphere: Any
    :return: ``sw_start_jd`` (float) and the float64 arrays ``sw_f107``,
        ``sw_f107a``, ``sw_ap`` (per record day), ``sw_pinned`` (three
        values, NaN when unpinned) and ``sw_fallback`` (three values).
    :rtype: dict[str, Any]
    """
    record = getattr(atmosphere, "space_weather", None)
    pinned = [getattr(atmosphere, name, None) for name in ("f107", "f107a", "ap")]
    fallback = [
        float(getattr(atmosphere, name, default))
        for name, default in (
            ("FALLBACK_F107", 150.0),
            ("FALLBACK_F107A", 150.0),
            ("FALLBACK_AP", 4.0),
        )
    ]

    def column(name: str) -> np.ndarray:
        if record is None:
            return np.empty(0, dtype=np.float64)
        return np.ascontiguousarray(getattr(record, name), dtype=np.float64)

    return {
        "sw_start_jd": 0.0 if record is None else float(record.start_jd),
        "sw_f107": column("f107"),
        "sw_f107a": column("f107a"),
        "sw_ap": column("ap"),
        "sw_pinned": np.array(
            [np.nan if value is None else float(value) for value in pinned],
            dtype=np.float64,
        ),
        "sw_fallback": np.array(fallback, dtype=np.float64),
    }


def warn_if_outside_space_weather(
    environment: Any, dynamics: Any, start_jd: float, end_jd: float
) -> None:
    r"""Warn once when a drag run leaves the atmosphere's space-weather record.

    Only unpinned indices are affected; they use the model's fallback values
    outside ``[start_jd, end_jd)`` of the record.

    :param environment: Simulation environment.
    :type environment: Any
    :param dynamics: Dynamics configuration; only drag models use density.
    :type dynamics: Any
    :param start_jd: First simulated UTC Julian date.
    :type start_jd: float
    :param end_jd: Last simulated UTC Julian date.
    :type end_jd: float
    """
    models = tuple(getattr(dynamics, "forces", ())) + tuple(
        getattr(dynamics, "torques", ())
    )
    if not any("Drag" in type(m).__name__ for m in models):
        return
    model = getattr(environment, "atmosphere", None)
    record = getattr(model, "space_weather", None)
    if record is None:
        return
    pinned = (model.f107, model.f107a, model.ap)
    if all(value is not None for value in pinned):
        return
    first, last = sorted((float(start_jd), float(end_jd)))
    if record.start_jd <= first and last < record.end_jd:
        return
    if not (math.isfinite(first) and math.isfinite(last)):
        return
    warnings.warn(
        f"NRLMSISE00: the space-weather record covers UTC JD {record.start_jd} to "
        f"{record.end_jd}; epochs outside it use F10.7 = {model.FALLBACK_F107:g}, "
        f"F10.7A = {model.FALLBACK_F107A:g} sfu and Ap = {model.FALLBACK_AP:g} "
        "for indices that are not pinned.",
        UserWarning,
        stacklevel=4,
    )


def warn_if_simulation_leaves_space_weather(
    environment: Any, dynamics: Any, state: Any, solver: Any
) -> None:
    r"""Apply :func:`warn_if_outside_space_weather` to a ``simulate`` call.

    :param environment: Simulation environment.
    :type environment: Any
    :param dynamics: Dynamics configuration.
    :type dynamics: Any
    :param state: Initial state; its orbit gives the start epoch.
    :type state: Any
    :param solver: Solver; its ``tf`` [s] gives the run length.
    :type solver: Any
    """
    epoch = getattr(getattr(state, "orbit", None), "julian_date", None)
    tf = getattr(solver, "tf", None)
    if epoch is None or tf is None:
        return
    warn_if_outside_space_weather(
        environment, dynamics, float(epoch), float(epoch) + float(tf) / 86400.0
    )
