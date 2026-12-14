"""Shared helpers for the simulate() parity suite.

Every scenario is built from the Python backend's classes and run through the
public ``simulate()`` on each backend, so the conversion layer (controllers,
state machines, masks, sensors, estimators, solvers) is part of what is
compared. Python is the reference. The compiled backends are skipped when they
are not built, unless ``GENADCS_REQUIRE_ALL_BACKENDS=1`` is set, which turns
the skip into a failure (use it where the extensions are expected).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
)

BACKENDS = ("Python", "C", "Rust")
NATIVE = ("C", "Rust")
SOLVERS = ("rk4", "dop853", "split")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
EPOCH_JD = 2_461_000.5
RADIUS_M = 6_900_000.0

# Tolerances. The three backends integrate the same equations in double
# precision with the same step sequence, so they differ only by operation order
# and libm rounding (about 1e-16 relative per operation), which a few hundred
# steps and a stable control loop grow to about 1e-12 (the closed-loop
# magnetic-controller tests measured 3e-12). The fixed-step values leave about
# three decades of room over that and no more; DOP853 additionally takes
# error-controlled step sizes that depend on those roundings, so it gets the
# tolerance the existing DOP853 tests use.
STATE_TOL = {"rk4": (1e-9, 1e-9), "split": (1e-9, 1e-9), "dop853": (1e-8, 1e-8)}
COMMAND_ATOL = 1e-10  # commanded torque (N m) or dipole (A m^2)


@dataclass(frozen=True)
class Case:
    """One simulate() call: everything but the backend."""

    satellite: Any
    environment: Any
    dynamics: Any
    state: Any
    solver: Any
    resultsformat: Any
    seed: int = 7


_ERRORS: dict[str, str | None] = {}
_RUNS: dict[tuple[str, str], Any] = {}


def backend_error(backend: str) -> str | None:
    """None when ``backend`` runs a trivial simulation, otherwise why not."""
    if backend not in _ERRORS:
        try:
            geom = SatelliteGeometry(mass=1.0, inertia=np.eye(3) * 0.01)
            env = Environment(planetary_body=Earth())
            speed = float(np.sqrt(env.planetary_body.gravitational_parameter / RADIUS_M))
            simulate(
                Satellite(geom),
                env,
                DynamicsConfig(forces=[], torques=[]),
                State(
                    AttitudeState(IDENTITY, (0.0, 0.0, 0.0)),
                    OrbitalState.from_cartesian((RADIUS_M, 0.0, 0.0), (0.0, speed, 0.0), EPOCH_JD),
                ),
                CoupledSolver(CoupledRK4Propagator(1.0), tf=1.0, progress=False),
                backend=backend,
                resultsformat=ResultsFormat(satellite_rate=True),
            )
            _ERRORS[backend] = None
        except Exception as exc:  # noqa: BLE001 - an unbuilt extension raises ImportError or similar
            _ERRORS[backend] = f"{type(exc).__name__}: {exc}"
    return _ERRORS[backend]


def require_backend(backend: str) -> None:
    error = backend_error(backend)
    if error is None:
        return
    message = f"{backend} backend is unavailable ({error}); build it first"
    if os.environ.get("GENADCS_REQUIRE_ALL_BACKENDS") == "1":
        pytest.fail(message)
    pytest.skip(message)


def run_case(key: str, build: Callable[[], Case], backend: str) -> dict[str, np.ndarray]:
    """Run once per (key, backend) and return the satellite's recorded fields plus times."""
    if (key, backend) not in _RUNS:
        require_backend(backend)
        case = build()
        result = simulate(
            case.satellite,
            case.environment,
            case.dynamics,
            case.state,
            case.solver,
            backend=backend,
            seed=case.seed,
            resultsformat=case.resultsformat,
        )
        sample = result.satellites["sat_000"]
        fields = {name: np.asarray(value) for name, value in sample.fields.items()}
        fields["times_s"] = np.asarray(sample.times_s)
        _RUNS[(key, backend)] = fields
    return _RUNS[(key, backend)]


def fmt(**fields: bool) -> ResultsFormat:
    return ResultsFormat(**fields)


def initial_state(
    rates: tuple[float, float, float] = (0.04, -0.03, 0.05),
    attitude: np.ndarray = IDENTITY,
    wheel_count: int = 0,
    inclination_rad: float = 1.0,
    wheel_momentum: tuple[float, ...] | None = None,
) -> State:
    from GenADCS import InternalState

    env = Environment(planetary_body=Earth())
    speed = float(np.sqrt(env.planetary_body.gravitational_parameter / RADIUS_M))
    momentum = np.zeros(wheel_count) if wheel_momentum is None else np.asarray(wheel_momentum, dtype=float)
    internal = InternalState(wheel_momentum=momentum) if wheel_count else InternalState()
    return State(
        AttitudeState(attitude, rates),
        OrbitalState.from_cartesian(
            (RADIUS_M, 0.0, 0.0),
            (0.0, speed * np.cos(inclination_rad), speed * np.sin(inclination_rad)),
            EPOCH_JD,
        ),
        internal=internal,
    )


def make_solver(name: str, dt: float, tf: float) -> Any:
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
            tf=tf,
            progress=False,
        )
    if name == "dop853":
        return CoupledSolver(CoupledDOP853Propagator(dt, rtol=1e-10, atol=1e-12), tf=tf, progress=False)
    return CoupledSolver(CoupledRK4Propagator(dt), tf=tf, progress=False)


def environment(ephemeris: bool = False) -> Any:
    """Earth and IGRF-14; the Sun and star-tracker sensors also need an ephemeris."""
    from GenADCS import DE421

    if ephemeris:
        return Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421())
    return Environment(planetary_body=Earth(), magnetic_field=IGRF14())


def no_disturbances() -> Any:
    return DynamicsConfig(forces=[], torques=[])


def aligned_quaternions(ref: np.ndarray, act: np.ndarray) -> np.ndarray:
    signs = np.where(np.sum(ref * act, axis=1) < 0.0, -1.0, 1.0)[:, None]
    return act * signs


QUATERNION_FIELDS = frozenset({"satellite_attitude", "goal_attitude", "estimated_attitude"})


def assert_fields_match(
    ref: Mapping[str, np.ndarray],
    act: Mapping[str, np.ndarray],
    spec: Mapping[str, tuple[float, float]],
    exact: tuple[str, ...] = (),
    label: str = "",
) -> None:
    """``spec`` maps a field to (rtol, atol); ``exact`` fields (mode ids) must be equal."""
    np.testing.assert_allclose(act["times_s"], ref["times_s"], rtol=0.0, atol=1e-12, err_msg=f"{label} times")
    for name in exact:
        np.testing.assert_array_equal(act[name], ref[name], err_msg=f"{label} {name}")
    for name, (rtol, atol) in spec.items():
        got = act[name]
        if name in QUATERNION_FIELDS:
            got = aligned_quaternions(ref[name], got)
        np.testing.assert_allclose(got, ref[name], rtol=rtol, atol=atol, err_msg=f"{label} {name}")
