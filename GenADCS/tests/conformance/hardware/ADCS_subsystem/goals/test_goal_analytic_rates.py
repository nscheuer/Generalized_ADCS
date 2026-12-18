"""The analytic rates of the field and coordinate goals (issue #882).

``BFieldGoal``, ``AntiBFieldGoal``, ``PerpBFieldGoal``, ``CoordinateGoal`` and
``CoordinateFMCGoal`` return the body rate of their reference attitude in
closed form. Each backend's rate is checked against Richardson-extrapolated
central differences of that backend's own reference attitude, on seeded random
orbits, epochs, attitudes, targets and boresights:

- The state moves along the two-body arc (``r + v s + a s^2 / 2``,
  ``v + a s``, which has the exact first derivative) at a fixed epoch, and the
  epoch moves at a fixed state by power-of-two fractions of a day, so every
  sampled Julian date is exact (see ``_numerical_rate``). Taking the two parts
  separately keeps the rounding of the Earth-rotation angle out of the small
  steps the state part needs.
- With ``constrain_roll=True`` the rate is ``-dC/dt C^T`` of the body axes
  ``C``. With ``constrain_roll=False`` the reference rotates the current
  attitude, so only the pointing direction ``z = C^T b`` is a function of the
  state, and the rate is ``C (z x dz/dt)``.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType, SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest

from GenADCS.backends.python.environment import CHAOS8, IGRF14, WMM
from GenADCS.backends.python.helpers.math.frames.conversions import gcrf_to_ecef_matrix
from GenADCS.tests.conformance._numerical_rate import (
    SECONDS_PER_DAY,
    richardson_derivative,
)

MU = 3.986004418e14
SEED = 882
NUM_CASES = 12
BORESIGHTS = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.3, -0.4, -0.5), (0.0, -0.6, 0.8))
LEVELS = (1.0, 2.0, 5.0, 20.0)


class _Runtime(NamedTuple):
    mu: float
    magnetic_kind: int
    magnetic_times: np.ndarray
    magnetic_g: np.ndarray
    magnetic_h: np.ndarray
    magnetic_static_g: np.ndarray
    magnetic_static_h: np.ndarray
    magnetic_include_static: bool


def _runtimes() -> dict[str, _Runtime]:
    """Runtime coefficient tables, as the simulation builds them from the models."""
    igrf, wmm, chaos = IGRF14(), WMM(), CHAOS8(include_static=False)
    empty = np.empty((0, 0))
    igrf_tables = (igrf._epochs, igrf._g, igrf._h)  # pyright: ignore[reportPrivateUsage]
    wmm_tables = (wmm._epochs, wmm._g, wmm._h)  # pyright: ignore[reportPrivateUsage]
    chaos_tables = (
        chaos._times,  # pyright: ignore[reportPrivateUsage]
        chaos._g,  # pyright: ignore[reportPrivateUsage]
        chaos._h,  # pyright: ignore[reportPrivateUsage]
        chaos._static_g,  # pyright: ignore[reportPrivateUsage]
        chaos._static_h,  # pyright: ignore[reportPrivateUsage]
    )
    return {
        "IGRF14": _Runtime(MU, 1, *igrf_tables, empty, empty, False),
        "CHAOS8": _Runtime(MU, 2, *chaos_tables, False),
        "WMM": _Runtime(MU, 3, *wmm_tables, empty, empty, False),
    }


# Field models and the Julian-date ranges the random epochs are drawn from.
FIELD_EPOCHS = {
    "IGRF14": (2451545.0, 2462502.0),  # 2000-2029
    "CHAOS8": (2451545.0, 2460676.0),  # 2000-2024
    "WMM": (2460676.5, 2462502.0),  # 2025-2029
}


def _goals(backend: str) -> ModuleType:
    return import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.goals")


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _body_axes(q: np.ndarray) -> np.ndarray:
    """Rows are the body axes in inertial coordinates (Hamilton, scalar first)."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ]
    )


def _random_state(rng: np.random.Generator) -> np.ndarray:
    """Random attitude and rate, LEO position, near-circular velocity."""
    radius = rng.uniform(6.75e6, 7.4e6)
    position = radius * _unit(rng.normal(size=3))
    along = _unit(np.cross(position, rng.normal(size=3)))
    speed = np.sqrt(MU / radius) * rng.uniform(0.97, 1.03)
    velocity = speed * along + rng.uniform(-100.0, 100.0) * _unit(position)
    q = _unit(rng.normal(size=4))
    return np.concatenate((q, rng.uniform(-0.05, 0.05, size=3), position, velocity))


def _along_arc(state: np.ndarray, s: float, mu: float) -> np.ndarray:
    r, v = state[7:10], state[10:13]
    a = -mu * r / np.linalg.norm(r) ** 3
    moved = state.copy()
    moved[7:10] = r + v * s + 0.5 * a * s * s
    moved[10:13] = v + a * s
    return moved


def _numerical_rate(
    goal: Any,
    state: np.ndarray,
    epoch_jd: float,
    runtime: Any,
    boresight: np.ndarray | None,
    space_step: float,
    log2_time_step_days: int,
) -> np.ndarray:
    """Body rate from Richardson differences of ``goal.reference``.

    ``boresight`` is None for a fixed-roll goal (difference the body axes),
    otherwise the pointing direction ``C^T boresight`` is differenced.
    """

    def attitude(moved: np.ndarray, epoch: float) -> np.ndarray:
        axes = _body_axes(goal.reference(moved, epoch, runtime)[0])
        return axes if boresight is None else axes.T @ boresight

    space, _ = richardson_derivative(
        lambda s: attitude(_along_arc(state, s, runtime.mu), epoch_jd), space_step, 6
    )
    in_time, _ = richardson_derivative(
        lambda days: attitude(state, epoch_jd + days), 2.0**log2_time_step_days, 6
    )
    derivative = space + in_time / SECONDS_PER_DAY
    axes = _body_axes(goal.reference(state, epoch_jd, runtime)[0])
    if boresight is not None:
        return axes @ np.cross(axes.T @ boresight, derivative)
    skew = -derivative @ axes.T
    return 0.5 * np.array(
        [skew[2, 1] - skew[1, 2], skew[0, 2] - skew[2, 0], skew[1, 0] - skew[0, 1]]
    )


def _check(
    goal: Any,
    state: np.ndarray,
    epoch_jd: float,
    runtime: Any,
    boresight: np.ndarray | None,
    tolerance: float,
    space_step: float = 1.0,
    log2_time_step_days: int = -10,
    absolute_tolerance: float = 0.0,
) -> np.ndarray:
    rate = np.asarray(goal.reference(state, epoch_jd, runtime)[1], dtype=float)
    expected = _numerical_rate(
        goal, state, epoch_jd, runtime, boresight, space_step, log2_time_step_days
    )
    error = np.linalg.norm(rate - expected)
    assert error <= tolerance * np.linalg.norm(expected) + absolute_tolerance, (
        f"relative error {error / np.linalg.norm(expected):.3e}, rate {rate}, expected {expected}"
    )
    if boresight is not None:
        assert abs(rate @ boresight) < 1e-15
    return rate


# Field goals. The field partials are good to 1e-12 and its time part to a
# few parts in 1e10 of the Earth-rotation term (the GMST rounding); the goals'
# frames add nothing to that. 1e-8 of the body rate leaves margin for the
# normalisations near weak cross products.
FIELD_RATE_TOLERANCE = 1e-8


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
@pytest.mark.parametrize("model", tuple(FIELD_EPOCHS))
@pytest.mark.parametrize("goal_name", ("BFieldGoal", "AntiBFieldGoal", "PerpBFieldGoal"))
def test_field_goal_rates(backend: str, model: str, goal_name: str) -> None:
    rng = np.random.default_rng([SEED, len(model), len(goal_name)])
    runtime = _runtimes()[model]
    cls = getattr(_goals(backend), goal_name)
    for case in range(NUM_CASES):
        state = _random_state(rng)
        epoch_jd = rng.uniform(*FIELD_EPOCHS[model])
        boresight = _unit(np.asarray(BORESIGHTS[case % len(BORESIGHTS)]))
        fixed = cls(boresight=boresight, constrain_roll=True)
        _check(fixed, state, epoch_jd, runtime, None, FIELD_RATE_TOLERANCE, 4.0, -8)
        free = cls(boresight=boresight, constrain_roll=False)
        _check(free, state, epoch_jd, runtime, boresight, FIELD_RATE_TOLERANCE, 4.0, -8)


def _random_target(rng: np.random.Generator) -> tuple[float, float, float]:
    lat, lon, alt_km = (float(rng.uniform(*bounds)) for bounds in ((-80, 80), (-180, 180), (0, 3)))
    return lat, lon, alt_km


# Coordinate goals. The Earth-orientation rate is exact for its model. The
# target moves with the Earth, so the rounding of the Earth-rotation angle
# (about 6e-12 rad at current epochs) reaches the attitude magnified by Earth
# radius over range; the time part is taken over steps from 84 s, where that
# noise stays below 1e-10 of the rate.
COORDINATE_RATE_TOLERANCE = 1e-8


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
@pytest.mark.parametrize("constrain_roll", (False, True))
def test_coordinate_goal_rates(backend: str, constrain_roll: bool) -> None:
    rng = np.random.default_rng([SEED, 1, int(constrain_roll)])
    runtime = SimpleNamespace(mu=MU)
    for case in range(2 * NUM_CASES):
        state = _random_state(rng)
        epoch_jd = rng.uniform(2451545.0, 2462502.0)
        lat, lon, alt_km = _random_target(rng)
        boresight = _unit(np.asarray(BORESIGHTS[case % len(BORESIGHTS)]))
        goal = _goals(backend).CoordinateGoal(
            lat, lon, alt_km, boresight, constrain_roll=constrain_roll
        )
        _check(
            goal,
            state,
            epoch_jd,
            runtime,
            None if constrain_roll else boresight,
            COORDINATE_RATE_TOLERANCE,
        )


def _two_body(state: np.ndarray, t: float) -> np.ndarray:
    """Position [m] after ``t`` seconds on the two-body orbit (RK4, 1 s steps)."""
    r, v = state[7:10].copy(), state[10:13].copy()

    def acc(x: np.ndarray) -> np.ndarray:
        return -MU * x / np.linalg.norm(x) ** 3

    step = np.sign(t)
    for _ in range(int(abs(t))):
        k1v, k1r = acc(r), v
        k2v, k2r = acc(r + 0.5 * step * k1r), v + 0.5 * step * k1v
        k3v, k3r = acc(r + 0.5 * step * k2r), v + 0.5 * step * k2v
        k4v, k4r = acc(r + step * k3r), v + step * k3v
        r = r + step / 6.0 * (k1r + 2 * k2r + 2 * k3r + k4r)
        v = v + step / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return r


def _ground_target(
    state: np.ndarray, epoch_jd: float, t: float, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Geocentric latitude and longitude [deg] near the sub-point ``t`` s away."""
    fixed = gcrf_to_ecef_matrix(epoch_jd + t / SECONDS_PER_DAY, epoch_jd) @ _two_body(state, t)
    lat = np.degrees(np.arcsin(fixed[2] / np.linalg.norm(fixed))) + rng.uniform(-1.5, 1.5)
    lon = np.degrees(np.arctan2(fixed[1], fixed[0])) + rng.uniform(-1.5, 1.5)
    return float(np.clip(lat, -89.0, 89.0)), float((lon + 180.0) % 360.0 - 180.0), 0.0


# FMC goals. The goal's forward-motion model freezes the Earth frame and turns
# it at the nominal 7.292115e-5 rad/s about its pole (as the differences it
# replaced did), so its rate leaves out the sidereal-rate excess (8.6e-12
# rad/s) and the precession-nutation rate (about 4e-12 rad/s) of the frame.
# Magnified by Earth radius over range (about 13) that is up to 2e-10 rad/s.
# The reference itself carries about 2e-10 rad/s of noise: the
# Earth-rotation-angle rounding, magnified the same way, over steps down to
# 0.33 s, which the pass edges keep small. Closest approach on the Kepler flow
# and the slowed time are exact.
FMC_RATE_TOLERANCE = 1e-8
FMC_RATE_ABSOLUTE_TOLERANCE = 5e-10


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
@pytest.mark.parametrize("constrain_roll", (False, True))
def test_fmc_goal_rates(backend: str, constrain_roll: bool) -> None:
    rng = np.random.default_rng([SEED, 2, int(constrain_roll)])
    runtime = SimpleNamespace(mu=MU)
    in_pass = 0
    for case in range(2 * NUM_CASES):
        state = _random_state(rng)
        epoch_jd = rng.uniform(2458849.5, 2462502.0)
        closest = rng.uniform(-150.0, 150.0)
        lat, lon, alt_km = _ground_target(state, epoch_jd, closest, rng)
        goal = _goals(backend).CoordinateFMCGoal(
            lat, lon, alt_km, LEVELS[case % len(LEVELS)], constrain_roll=constrain_roll
        )
        boresight = np.array([0.0, 0.0, 1.0])
        q, _ = goal.reference(state, epoch_jd, runtime)
        nadir = -_unit(state[7:10])
        if np.linalg.norm(_body_axes(q)[2] - nadir) > 1e-6:
            in_pass += 1
        # Steps up to 0.5 s and 2**-13 day (10.5 s) stay clear of the pass edges.
        _check(
            goal,
            state,
            epoch_jd,
            runtime,
            None if constrain_roll else boresight,
            FMC_RATE_TOLERANCE,
            0.5,
            -13,
            FMC_RATE_ABSOLUTE_TOLERANCE,
        )
    assert in_pass >= NUM_CASES // 2
