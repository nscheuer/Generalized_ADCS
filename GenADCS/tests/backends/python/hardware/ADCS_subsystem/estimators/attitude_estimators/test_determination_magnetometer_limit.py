"""QUEST and TRIAD skip a magnetometer reading with an axis at its limit (issue #1038).

A clipped axis makes the reading no longer parallel to the field, so it is
not a direction. The raw reading is tested, before the bias is removed, as
for the gyro. Expected attitudes are built here from a known rotation.
"""

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    attitude_determination,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_config import SensorConfig
from GenADCS.backends.shared._runtime_spec import (
    EST_QUEST,
    EST_TRIAD,
    SENSOR_COARSE_SUN_SENSOR,
    SENSOR_GYROSCOPE,
    SENSOR_MAGNETOMETER,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
Q_TRUE = np.array([0.85, -0.25, 0.35, 0.3]) / np.linalg.norm([0.85, -0.25, 0.35, 0.3])
MAG_REF = np.array([0.3, -0.5, 0.8])


def _dcm(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a scalar-first Hamilton quaternion (as Eigen builds it)."""
    s, v = q[0], q[1:]
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (s * s - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * s * k


A_TRUE = _dcm(Q_TRUE)
SUN_REF = A_TRUE.T @ np.array([0.0, 0.0, 1.0])
MAG_BODY = A_TRUE @ MAG_REF / np.linalg.norm(MAG_REF)
LARGEST = float(np.max(np.abs(MAG_BODY)))


def _config(limits: list[float]) -> SensorConfig:
    """A gyro, magnetometers with these limits, then a coarse Sun sensor on +Z."""
    n = len(limits) + 2
    code = np.array(
        [SENSOR_GYROSCOPE, *[SENSOR_MAGNETOMETER] * len(limits), SENSOR_COARSE_SUN_SENSOR]
    )
    scalars = np.zeros((n, 3))
    scalars[1:-1, 0] = limits
    scalars[-1] = 0.0, 1.0, 0.0
    normal = np.zeros((n, 3))
    normal[-1] = 0.0, 0.0, 1.0
    return SensorConfig(
        code.astype(np.int64),
        np.tile(IDENTITY, (n, 1)),
        np.tile(IDENTITY, (n, 1)),
        np.zeros((n, 6)),
        np.zeros((n, 6, 6)),
        normal,
        np.zeros((n, 2)),
        scalars,
        np.ones(n, np.bool_),
        3 * np.arange(n, dtype=np.int64),
        np.zeros(12, np.int64),
        np.zeros(12, np.int64),
    )


def _step(
    kind: int, config: SensorConfig, magnetometers: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """One tick from a gyro, the given magnetometer readings and a Sun reading."""
    readings = np.concatenate([[0.01, -0.02, 0.03], *magnetometers, [1.0]])
    references = np.stack([MAG_REF, SUN_REF, np.zeros(3)])
    step = cast(
        Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]],
        # The compiled kernel has no type annotations.
        attitude_determination.step_determination,  # pyright: ignore[reportUnknownMemberType]
    )
    q, _w, covariance = step(
        kind,
        IDENTITY.copy(),
        np.zeros(3),
        np.zeros((6, 6)),
        readings,
        config,
        references,
        np.ones(8),
    )
    return np.asarray(q), np.asarray(covariance[:3, :3])


def _error(q: np.ndarray) -> float:
    return 2.0 * np.arccos(min(1.0, abs(float(q @ Q_TRUE))))


@pytest.mark.parametrize("kind", [EST_QUEST, EST_TRIAD])
@pytest.mark.parametrize("limit", [0.0, LARGEST * (1.0 + 1e-9)])
def test_unclipped_magnetometer_is_used(kind: int, limit: float) -> None:
    """With no limit (0) or just above the largest axis, the reading is a direction."""
    q, p = _step(kind, _config([limit]), [MAG_BODY])
    assert _error(q) < 1e-7
    assert np.isfinite(p).all()


@pytest.mark.parametrize("kind", [EST_QUEST, EST_TRIAD])
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_clipped_magnetometer_alone_gives_no_fix(kind: int, scale: float) -> None:
    """At or beyond the limit only the Sun is left: the attitude is held."""
    limit = scale * LARGEST
    q, p = _step(kind, _config([limit]), [np.clip(MAG_BODY, -limit, limit)])
    np.testing.assert_array_equal(q, IDENTITY)
    assert np.isnan(p).all()


@pytest.mark.parametrize("kind", [EST_QUEST, EST_TRIAD])
def test_clipped_magnetometer_is_skipped_beside_a_good_one(kind: int) -> None:
    """The attitude comes from the unlimited magnetometer and the Sun alone."""
    limit = 0.5 * LARGEST
    q, p = _step(kind, _config([0.0, limit]), [MAG_BODY, np.clip(MAG_BODY, -limit, limit)])
    assert _error(q) < 1e-7
    assert np.isfinite(p).all()


def test_limit_is_tested_before_the_bias_is_removed() -> None:
    """A raw axis at the limit is clipped even if calibration brings it inside."""
    limit = LARGEST
    config = _config([limit])
    config.bias[1, :3] = 0.1 * np.sign(MAG_BODY) * LARGEST
    q, p = _step(EST_QUEST, config, [np.clip(MAG_BODY, -limit, limit)])
    np.testing.assert_array_equal(q, IDENTITY)
    assert np.isnan(p).all()
