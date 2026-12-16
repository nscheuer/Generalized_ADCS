"""The fine Sun and Earth heads have two independent half-angles in radians."""

from typing import Any

import numpy as np
import pytest

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _sensor(adcs_api: Any, kind: str, angles: np.ndarray) -> Any:
    cls = getattr(adcs_api.sensors, kind)
    return cls(np.zeros(3), IDENTITY, IDENTITY, np.eye(2), np.zeros(2), angles)


@pytest.mark.parametrize("kind", ("FineSunSensor", "FineEarthSensor"))
@pytest.mark.parametrize("angle", (0.1 * np.pi, np.pi / 2))
def test_valid_half_angles(adcs_api: Any, kind: str, angle: float) -> None:
    sensor = _sensor(adcs_api, kind, np.full(2, angle))
    assert sensor.availability(np.array([0.0, 0.0, 1.0]), IDENTITY)
    assert not sensor.availability(np.array([0.0, 0.0, -1.0]), IDENTITY)
    tangent = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    assert sensor.availability(tangent, IDENTITY) == (angle == np.pi / 2)


@pytest.mark.parametrize("kind", ("FineSunSensor", "FineEarthSensor"))
@pytest.mark.parametrize("axis", (0, 1))
@pytest.mark.parametrize(
    "angle", (-0.1, 0.0, np.nextafter(np.pi / 2, np.inf), 0.6 * np.pi, np.inf, np.nan)
)
def test_invalid_half_angle_on_either_axis(
    adcs_api: Any, kind: str, axis: int, angle: float
) -> None:
    angles = np.full(2, 0.1 * np.pi)
    angles[axis] = angle
    with pytest.raises(ValueError, match="^FOV half-angles must be positive and <= pi/2$"):
        _sensor(adcs_api, kind, angles)
