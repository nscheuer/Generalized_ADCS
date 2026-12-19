"""Noise draws on low-level measurement kernels and standalone Rust sensors."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

Q = np.array([1.0, 0.0, 0.0, 0.0])
Z = np.zeros(3)
SUN = np.array([0.0, 0.0, 1.0])
DRAW = np.array([0.5, -1.0, 0.25])
DQ = np.r_[1.0, DRAW / 2]
DQ /= np.linalg.norm(DQ)


@pytest.fixture(scope="module")
def kernels() -> Any:
    return import_module("GenADCS.backends.rust.hardware.ADCS_subsystem._subsystem")


@pytest.fixture(params=["python", "rust"])
def measurement_kernels(request: pytest.FixtureRequest) -> Any:
    if request.param == "python":
        return import_module("GenADCS.backends.python.hardware.ADCS_subsystem.sensors.kernels")
    return import_module("GenADCS.backends.rust.hardware.ADCS_subsystem._subsystem")


@pytest.mark.parametrize(
    "name,sensor,args,draw,clean,noisy",
    [
        (
            "vector_measurement", "Magnetometer/Accelerometer",
            (Z, Q, Q, Q, Z, np.eye(3), 10.0, False), DRAW, Z, DRAW,
        ),
        (
            "rate_measurement", "Gyroscope",
            (Z, Q, Q, Z, np.eye(3), 10.0, False), DRAW, Z, DRAW,
        ),
        (
            "scalar_sun_measurement", "CoarseSunSensor",
            (SUN, Q, Q, Q, SUN, 2.0, 0.0, 0.25, 10.0, False), 0.5, 2.0, 2.125,
        ),
        (
            "fine_direction_measurement", "FineSunSensor/FineEarthSensor",
            (SUN, Q, Q, Q, Z[:2], np.eye(2), False), DRAW[:2], Z[:2], DRAW[:2],
        ),
        (
            "gnss_measurement", "GNSS",
            (Z, Z, np.zeros(6), np.eye(6), False), np.arange(6.0), np.zeros(6), np.arange(6.0),
        ),
        (
            "star_tracker_measurement", "AutonomousStarTracker",
            (Q, Q, Q, np.eye(3)), DRAW, Q, DQ,
        ),
    ],
)
def test_noise_draw_required_only_for_noisy_measurements(
    measurement_kernels: Any,
    name: str,
    sensor: str,
    args: tuple[Any, ...],
    draw: Any,
    clean: Any,
    noisy: Any,
) -> None:
    measure = getattr(measurement_kernels, name)
    if name == "scalar_sun_measurement" and measurement_kernels.__name__.endswith(".kernels"):
        draw = np.array([draw])
    for kwargs in ({}, {"noise_draw": None}):
        with pytest.raises(ValueError, match=f"{sensor} requires noise_draw"):
            measure(*args, with_noise=True, **kwargs)
    np.testing.assert_allclose(measure(*args, False), clean)
    np.testing.assert_allclose(measure(*args, False, draw), clean)
    np.testing.assert_allclose(measure(*args, True, draw), noisy)


def test_rotation_noise_always_requires_a_draw(measurement_kernels: Any) -> None:
    rotation = measurement_kernels.small_rotation_noise_quaternion_from_cholesky
    with pytest.raises(ValueError, match="AutonomousStarTracker.*noise_draw"):
        rotation(np.eye(3))
    np.testing.assert_allclose(rotation(np.eye(3), DRAW), DQ)


def test_gnss_checks_widths_before_indexing_the_draw(kernels: Any) -> None:
    with pytest.raises(ValueError, match="GNSS noise_draw"):
        kernels.gnss_measurement(Z, Z, np.zeros(6), np.eye(6), False, True, DRAW)
    with pytest.raises(ValueError, match="GNSS noise_cholesky"):
        kernels.gnss_measurement(Z, Z, np.zeros(6), np.eye(3), False, True, np.zeros(6))


_VECTOR = (Z, Q, Q, 100.0, np.eye(3) * 0.01, Z)
_FINE = (Z, Q, Q, np.eye(2) * 0.01, Z[:2], np.ones(2))


@pytest.mark.parametrize(
    "name,init,read",
    [
        ("Gyroscope", _VECTOR, (Z,)),
        ("Magnetometer", _VECTOR, (Z, Q)),
        ("Accelerometer", _VECTOR, (Z, Z, Q)),
        ("AutonomousStarTracker", _VECTOR, (Q,)),
        ("FineEarthSensor", _FINE, (SUN, Q)),
        ("FineSunSensor", _FINE, (SUN, Q)),
        ("CoarseSunSensor", (Z, Q, Q, SUN, 5.0, 10.0, 0.01, 0.0, 1.0), (SUN, Q)),
        ("GNSS", (np.eye(6), np.zeros(6)), (Z, Z)),
    ],
)
def test_standalone_rust_draws_are_per_object(
    kernels: Any, name: str, init: tuple, read: tuple
) -> None:
    build = getattr(kernels, name)
    first = build(*init)
    second = build(*init)

    # Both start with seed zero. Interleaved calls must not consume each other's draws.
    x0 = first.noisy_biasfree_measurement(*read)
    first.noiseless_biasfree_measurement(*read)
    x1 = first.noisy_biased_measurement(*read)
    assert not np.array_equal(x0, x1)
    np.testing.assert_array_equal(second.noisy_biasfree_measurement(*read), x0)
    np.testing.assert_array_equal(second.noisy_biasfree_measurement(*read), x1)

    second.reset_noise_seed(37)
    distinct = second.noisy_biasfree_measurement(*read)
    assert not np.array_equal(distinct, x0)
    second.reset_noise_seed(37)
    np.testing.assert_array_equal(second.noisy_biasfree_measurement(*read), distinct)
    first.reset_noise_seed(0)
    np.testing.assert_array_equal(first.noisy_biasfree_measurement(*read), x0)
