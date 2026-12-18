"""Locate the CelesTrak space-weather file and warn about uncovered epochs.

Python-side orchestration shared by the three backends' ``SpaceWeather``
classes and ``simulate`` entry points. No numerics happen here: each backend
parses the file and looks up indices natively.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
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
    refresh: bool = False,
) -> Path:
    r"""Return a local ``SW-All.csv``, downloading it when missing.

    :param path: Explicit file location, or ``None`` for the user cache.
    :type path: str | pathlib.Path | None
    :param allow_download: Download without asking for confirmation.
    :type allow_download: bool
    :param interactive: Ask for confirmation on a terminal.
    :type interactive: bool
    :param refresh: Download the current record over an existing file. The
        old file is replaced only after the new one has arrived.
    :type refresh: bool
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
    target = Path(path) if path is not None else manager.cache_dir / SPACE_WEATHER_FILENAME
    if refresh and target.is_file():
        fresh = target.with_name(target.name + ".new")
        fresh.unlink(missing_ok=True)
        manager.get(
            "space_weather",
            destination=fresh,
            interactive=interactive,
            allow_download=allow_download,
        )
        fresh.replace(target)
        return target
    return manager.get(
        "space_weather",
        destination=target,
        interactive=interactive,
        allow_download=allow_download,
    )


def estimator_needs_drag(adcs: Any) -> bool:
    """Include all possible ADCS modes when preparing the weather record."""

    def uses_drag(estimator: Any) -> bool:
        return (
            getattr(estimator, "propagation", None) == "dynamics"
            and "drag" in getattr(estimator, "disturbance_torques", ())
        )

    if uses_drag(getattr(adcs, "estimator", None)):
        return True
    machine = getattr(adcs, "state_machine", None)
    return any(uses_drag(getattr(mode, "estimator", None)) for mode in getattr(machine, "modes", ()))


def space_weather_runtime(atmosphere: Any, *, include_record: bool = True) -> dict[str, Any]:
    r"""Arrays that carry an atmosphere's index settings into compiled loops.

    Works for the ``NRLMSISE00`` of any backend. A model without index
    settings (or ``None``) gives the fixed 150/150/4 indices.

    :param atmosphere: Atmosphere model.
    :type atmosphere: Any
    :param include_record: Leave daily columns empty by passing False when
        neither the plant nor its estimators need drag. Density diagnostics
        use the original atmosphere.
    :type include_record: bool
    :return: ``sw_start_jd`` (float) and the float64 arrays ``sw_f107``,
        ``sw_f107a``, ``sw_ap`` (per record day), ``sw_pinned`` (three
        values, NaN when unpinned) and ``sw_fallback`` (three values).
    :rtype: dict[str, Any]
    """
    record = getattr(atmosphere, "space_weather", None) if include_record else None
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


def warn_space_weather_use(
    model: Any,
    first_jd: float,
    last_jd: float,
    pinned: tuple[float | None, float | None, float | None] | None = None,
    *,
    stacklevel: int = 3,
) -> bool:
    r"""Warn when NRLMSISE-00 uses fallback or non-observed recorded indices.

    As 0.2.2 (through pymsis) did, two warnings can fire for UTC epochs
    between ``first_jd`` and ``last_jd``: one when they leave the record (the
    unpinned indices then use the model's ``FALLBACK_*`` values), and one when
    a recorded day's F10.7 was interpolated or predicted rather than observed
    (:attr:`SpaceWeather.estimated`). Nothing is checked when every index is
    pinned or the model has no record.

    :param model: ``NRLMSISE00`` of any backend.
    :type model: Any
    :param first_jd: First UTC Julian date used.
    :type first_jd: float
    :param last_jd: Last UTC Julian date used.
    :type last_jd: float
    :param pinned: Effective pins ``(f107, f107a, ap)``, ``None`` entries
        unpinned; defaults to the model's own pins.
    :type pinned: tuple | None
    :param stacklevel: ``warnings.warn`` stack level, counted from here.
    :type stacklevel: int
    :return: True if a warning was issued.
    :rtype: bool
    """
    record = getattr(model, "space_weather", None)
    if record is None:
        return False
    if pinned is None:
        pinned = (model.f107, model.f107a, model.ap)
    if all(value is not None for value in pinned):
        return False
    first, last = sorted((float(first_jd), float(last_jd)))
    if not (math.isfinite(first) and math.isfinite(last)):
        return False
    start, end = float(record.start_jd), float(record.end_jd)
    warned = False
    if not (start <= first and last < end):
        warnings.warn(
            f"NRLMSISE00: the space-weather record covers UTC JD {start} to "
            f"{end}; epochs outside it use F10.7 = {model.FALLBACK_F107:g}, "
            f"F10.7A = {model.FALLBACK_F107A:g} sfu and Ap = {model.FALLBACK_AP:g} "
            "for indices that are not pinned.",
            UserWarning,
            stacklevel=stacklevel,
        )
        warned = True
    estimated = np.asarray(getattr(record, "estimated", ()), dtype=bool)
    lo = max(int(math.floor(first - start)), 0)
    hi = min(int(math.floor(last - start)), estimated.size - 1)
    if lo <= hi and bool(np.any(estimated[lo : hi + 1])):
        warnings.warn(
            "NRLMSISE00: F10.7 data for these dates was either interpolated "
            "or predicted (not observed); use at your own risk.",
            UserWarning,
            stacklevel=stacklevel,
        )
        warned = True
    return warned


def warn_if_outside_space_weather(
    environment: Any, dynamics: Any, start_jd: float, end_jd: float, *, estimator_drag: bool = False
) -> bool:
    r"""Apply :func:`warn_space_weather_use` to a drag run.

    :param environment: Simulation environment.
    :type environment: Any
    :param dynamics: Dynamics configuration; only drag models use density.
    :type dynamics: Any
    :param start_jd: First simulated UTC Julian date.
    :type start_jd: float
    :param end_jd: Last simulated UTC Julian date.
    :type end_jd: float
    :param estimator_drag: An attitude estimator also uses drag in its prediction.
    :type estimator_drag: bool
    :return: True if a warning was issued.
    :rtype: bool
    """
    models = tuple(getattr(dynamics, "forces", ())) + tuple(
        getattr(dynamics, "torques", ())
    )
    if not estimator_drag and not any("Drag" in type(m).__name__ for m in models):
        return False
    model = getattr(environment, "atmosphere", None)
    if model is None:
        return False
    return warn_space_weather_use(model, start_jd, end_jd, stacklevel=5)


_checked_member: ContextVar[tuple[Any, Any] | None] = ContextVar("checked_member", default=None)


@contextmanager
def fleet_weather_checked(environment: Any, state: Any) -> Iterator[None]:
    """Skip the fleet's weather check inside this member's simulate call."""
    token = _checked_member.set((environment, state))
    try:
        yield
    finally:
        _checked_member.reset(token)


def warn_if_simulation_leaves_space_weather(
    environment: Any, dynamics: Any, state: Any, solver: Any, *, satellite: Any = None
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
    :param satellite: Spacecraft whose attitude estimators may use drag.
    :type satellite: Any
    """
    member = _checked_member.get()
    if member is not None and member[0] is environment and member[1] is state:
        return
    epoch = getattr(getattr(state, "orbit", None), "julian_date", None)
    tf = getattr(solver, "tf", None)
    if tf is None:
        tf = getattr(getattr(solver, "coupled", None), "tf", None)
    if epoch is None or tf is None:
        return
    warn_if_outside_space_weather(
        environment,
        dynamics,
        float(epoch),
        float(epoch) + float(tf) / 86400.0,
        estimator_drag=estimator_needs_drag(getattr(satellite, "adcs", None)),
    )


def warn_if_constellation_leaves_space_weather(
    environment: Any, dynamics: Any, epoch_jd: float, solver: Any, *, satellites: Any = ()
) -> None:
    r"""Apply :func:`warn_if_outside_space_weather` to ``simulate_constellation``.

    Warns at most once per kind for the whole constellation.

    :param environment: Shared simulation environment.
    :type environment: Any
    :param dynamics: Dynamics configurations, one per spacecraft.
    :type dynamics: Any
    :param epoch_jd: Shared start epoch (UTC Julian date).
    :type epoch_jd: float
    :param solver: Solver; its ``tf`` [s] gives the run length.
    :type solver: Any
    :param satellites: Spacecraft sharing the atmosphere and start epoch.
    :type satellites: Any
    """
    tf = getattr(solver, "tf", None)
    if tf is None:
        tf = getattr(getattr(solver, "coupled", None), "tf", None)
    if tf is None:
        return
    end = float(epoch_jd) + float(tf) / 86400.0
    estimator_drag = any(estimator_needs_drag(sat.adcs) for sat in satellites)
    for config in dynamics:
        if warn_if_outside_space_weather(
            environment, config, float(epoch_jd), end, estimator_drag=estimator_drag
        ):
            return
