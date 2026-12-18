"""Backend-independent checks before simulation or native conversion."""

from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np

from .backend_names import normalize_backend
from .sensor_records import nominal_sensors
from .simulationresult.record import check_requested_fields
from .validation import predicts_fixed_dipole, resolve_estimator_models, validate_simulation_config


class RunOptions(NamedTuple):
    backend: str
    seed: int


def checked_seed(seed: object) -> int:
    """Accept Python and NumPy integer scalars across the full Philox key range."""
    if (
        isinstance(seed, bool)
        or not isinstance(seed, (int, np.integer))
        or not 0 <= int(seed) < 2**64
    ):
        raise ValueError("seed must be an unsigned 64-bit integer in [0, 2**64)")
    return int(seed)


def run_options(backend: str, seed: object, expected: str | None = None) -> RunOptions:
    """Check the backend before the seed, including calls directly to a native module."""
    name = normalize_backend(backend)
    if expected is not None and name != expected:
        raise ValueError(f"expected {expected} backend, got {name!r}")
    return RunOptions(name, checked_seed(seed))


def nominal_satellite(satellite: Any) -> Any:
    """The satellite as a filter knows it before calibration, or ``None`` if that is the truth.

    Its sensors have no misalignment and no bias. Everything else is shared
    with ``satellite``. Returns ``None`` when no sensor has either error.
    """
    adcs = satellite.adcs
    sensors = nominal_sensors(getattr(adcs, "sensors", ()) or ())
    if sensors is None:
        return None
    devices = SimpleNamespace(
        N=adcs.N,
        sensors=sensors,
        reaction_wheels=adcs.reaction_wheels,
        magnetorquers=adcs.magnetorquers,
        thrusters=getattr(adcs, "thrusters", ()),
    )
    return SimpleNamespace(geometry=satellite.geometry, adcs=devices)


def prepare_run(
    satellite: Any,
    environment: Any,
    dynamics: Any,
    solver: Any,
    resultsformat: Any,
    backend: str,
    model_satellite: Any = None,
    estimator_models: Any = None,
) -> list[tuple[Any, Any]]:
    """Check models, requested fields and hardware, in that order, after run_options.

    Return resolved pairs so a one-shot iterable of model overrides is consumed
    once. Check the shared diagnostic requests on every fleet member.

    Without ``model_satellite``, an estimator that ``estimator_models`` does
    not name assumes :func:`nominal_satellite`. Passing the truth satellite
    itself gives its estimators the sensors' true misalignment and bias.
    """
    if estimator_models is not None:
        pairs = estimator_models.items() if hasattr(estimator_models, "items") else estimator_models
        estimator_models = list(pairs)
    entries = resolve_estimator_models(satellite, model_satellite, estimator_models, backend)
    check_requested_fields(resultsformat, satellite, environment, dynamics)
    validate_simulation_config(satellite, backend, solver, dynamics)
    if model_satellite is None and entries:
        named = [pair[0] for pair in estimator_models or ()]
        if any(all(known is not estimator for known in named) for estimator, _ in entries):
            nominal = nominal_satellite(satellite)
            entries = [
                (estimator, model if any(known is estimator for known in named) else nominal)
                for estimator, model in entries
            ]
    for estimator, model in entries:
        if predicts_fixed_dipole(estimator):
            moment = getattr(model, "model_residual_dipole", None)
            if moment is None:
                raise ValueError(
                    f"{type(estimator).__name__} predicts residual_dipole but has no fixed moment. "
                    "Use with_model_dipole(model, vector) or with_model_dipole(model, dynamics) "
                    "in model_satellite or estimator_models."
                )
            if np.shape(moment) != (3,) or not np.isfinite(moment).all():
                raise ValueError("model residual dipole must be a finite 3-vector")
    return entries
