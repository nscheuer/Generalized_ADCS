"""``field_and_rate_inertial_tesla``: the field and its analytic rate (issue #882).

The rate along a trajectory is ``dB/dt = dB/dr . v + dB/dt|_r``: the field
gradient carried by the velocity, plus the Earth's rotation under a fixed
inertial point and the secular variation. Each backend's rate is checked
against Richardson-extrapolated central differences of that backend's own
``field_inertial_tesla``, taken separately along ``v`` at a fixed epoch and
over power-of-two fractions of a day at a fixed position, so every sampled
Julian date is exact (see ``_numerical_rate``). Positions, velocities and
epochs are seeded random draws.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.helpers.math.frames.conversions import gcrf_to_ecef_matrix
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tt_jd
from GenADCS.tests.conformance._numerical_rate import (
    SECONDS_PER_DAY,
    richardson_derivative,
    time_derivative,
)

MU = 3.986004418e14
NUM_CASES = 10
# Model, constructor arguments, Julian-date range of the random epochs.
NO_ARGUMENTS: dict[str, bool] = {}
MODELS: tuple[tuple[str, dict[str, bool], tuple[float, float]], ...] = (
    ("IGRF14", NO_ARGUMENTS, (2451545.0, 2462502.0)),
    ("WMM", NO_ARGUMENTS, (2460676.5, 2462502.0)),
    ("CHAOS8", {"include_static": False}, (2451545.0, 2460676.0)),
    ("CHAOS8", {"include_static": True}, (2451545.0, 2460676.0)),
)
# The gradient term is good to about 1e-12 and the time term to a few parts in
# 1e10 of the Earth-rotation part (the rounding of the GMST argument in the
# reference); the time term is a tenth of the whole rate in low orbit.
RATE_TOLERANCE = 1e-9


def _random_case(
    rng: np.random.Generator, epochs: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, float]:
    radius = float(rng.uniform(6.75e6, 8.0e6))
    direction = rng.normal(size=3)
    position = radius * direction / np.linalg.norm(direction)
    along = np.cross(position, rng.normal(size=3))
    velocity = np.sqrt(MU / radius) * along / np.linalg.norm(along)
    return position, velocity, float(rng.uniform(*epochs))


def _numerical(
    model: Any,
    position: np.ndarray,
    velocity: np.ndarray,
    epoch_jd: float,
    steps: tuple[float, int],
) -> tuple[np.ndarray, np.ndarray]:
    along, _ = richardson_derivative(
        lambda s: model.field_inertial_tesla(position + velocity * s, epoch_jd), steps[0], 6
    )
    in_time, _ = time_derivative(
        lambda _t, epoch: model.field_inertial_tesla(position, epoch),
        epoch_jd,
        log2_base_step_days=steps[1],
        num_steps=6,
    )
    return along, in_time


@pytest.mark.parametrize("name,kwargs,epochs", MODELS, ids=("igrf", "wmm", "chaos", "chaos_static"))
def test_rate_matches_richardson_differences(
    magnetic_api: Any, name: str, kwargs: dict[str, bool], epochs: tuple[float, float]
) -> None:
    model = getattr(magnetic_api, name)(**kwargs)
    rng = np.random.default_rng([882, len(name), len(kwargs)])
    # Steps from 4 s (8 s) along v and 2**-8 (2**-9) day: smaller steps only
    # add rounding noise, most of all for the degree-185 static CHAOS field.
    steps = (8.0, -9) if kwargs.get("include_static") else (4.0, -8)
    for _ in range(NUM_CASES):
        position, velocity, epoch_jd = _random_case(rng, epochs)
        field, rate = model.field_and_rate_inertial_tesla(position, velocity, epoch_jd)
        np.testing.assert_allclose(
            field, model.field_inertial_tesla(position, epoch_jd), rtol=1e-14, atol=0.0
        )
        along, in_time = _numerical(model, position, velocity, epoch_jd, steps)
        expected = along + in_time
        assert np.linalg.norm(rate - expected) <= RATE_TOLERANCE * np.linalg.norm(expected)


@pytest.mark.parametrize(
    "name,kwargs",
    [(model, args) for model, args, _ in MODELS],
    ids=("igrf", "wmm", "chaos", "chaos_static"),
)
@pytest.mark.parametrize("pole", (1, -1), ids=("north", "south"))
def test_rate_crossing_earth_fixed_pole(
    magnetic_api: Any,
    name: str,
    kwargs: dict[str, bool],
    pole: int,
) -> None:
    """A transverse motion has a finite derivative even where longitude is undefined."""
    model = getattr(magnetic_api, name)(**kwargs)
    jd = 2461000.5
    rotation = gcrf_to_ecef_matrix(jd, utc_jd_to_tt_jd(jd))
    velocity = rotation.T @ np.array([-5180.0, 5600.0, 65.0])
    # Compare with ordinary field samples on opposite sides of the pole.
    # These time offsets are exact binary fractions of a Julian day.
    step = SECONDS_PER_DAY / 2**17
    for offset in (0.0, 0.01, 1.0, 1000.0):
        position = rotation.T @ np.array([0.6 * offset, 0.8 * offset, pole * 7e6])
        field, rate = model.field_and_rate_inertial_tesla(position, velocity, jd)

        def sample(t: float, start: np.ndarray = position) -> np.ndarray:
            return np.asarray(
                model.field_inertial_tesla(start + t * velocity, jd + t / SECONDS_PER_DAY)
            )

        coarse = (sample(step) - sample(-step)) / (2 * step)
        fine = (sample(step / 2) - sample(-step / 2)) / step
        expected = (4 * fine - coarse) / 3
        assert np.linalg.norm(rate - expected) <= 1e-7 * np.linalg.norm(expected)
        np.testing.assert_allclose(field, sample(0.0), rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("name,kwargs,epochs", MODELS[:2], ids=("igrf", "wmm"))
def test_rate_at_a_fixed_point_is_rotation_and_secular_variation(
    magnetic_api: Any, name: str, kwargs: dict[str, bool], epochs: tuple[float, float]
) -> None:
    """Zero velocity leaves the Earth's rotation and the secular variation."""
    model = getattr(magnetic_api, name)(**kwargs)
    rng = np.random.default_rng([883, len(name)])
    for _ in range(NUM_CASES):
        position, _, epoch_jd = _random_case(rng, epochs)
        _, rate = model.field_and_rate_inertial_tesla(position, np.zeros(3), epoch_jd)
        in_time, _ = time_derivative(
            lambda _t, epoch, fixed=position: np.asarray(model.field_inertial_tesla(fixed, epoch)),
            epoch_jd,
            log2_base_step_days=-8,
            num_steps=6,
        )
        assert np.linalg.norm(rate - in_time) <= 1e-8 * np.linalg.norm(in_time)


def test_rate_agrees_with_the_old_central_difference(magnetic_api: Any) -> None:
    """The +-1 s difference along the arc that the goals used before issue #882.

    Its truncation error is about (1 s / 860 s)^2 / 6 = 2e-7 of the rate, and
    its two Julian dates carry up to 20 microseconds of rounding each, which
    adds up to 2e-5 of the time term (a tenth of the rate).
    """
    model = magnetic_api.IGRF14()
    rng = np.random.default_rng(884)
    for _ in range(NUM_CASES):
        position, velocity, epoch_jd = _random_case(rng, (2451545.0, 2462502.0))
        _, rate = model.field_and_rate_inertial_tesla(position, velocity, epoch_jd)
        a = -MU * position / np.linalg.norm(position) ** 3
        plus = model.field_inertial_tesla(
            position + velocity + 0.5 * a, epoch_jd + 1.0 / SECONDS_PER_DAY
        )
        minus = model.field_inertial_tesla(
            position - velocity + 0.5 * a, epoch_jd - 1.0 / SECONDS_PER_DAY
        )
        old = (np.asarray(plus) - np.asarray(minus)) / 2.0
        assert np.linalg.norm(rate - old) <= 1e-5 * np.linalg.norm(rate)


def test_rejects_non_finite_velocity(magnetic_api: Any) -> None:
    model = magnetic_api.IGRF14()
    with pytest.raises(ValueError):
        model.field_and_rate_inertial_tesla(
            np.array([7.0e6, 0.0, 0.0]), np.array([np.nan, 0.0, 0.0]), 2460000.5
        )
