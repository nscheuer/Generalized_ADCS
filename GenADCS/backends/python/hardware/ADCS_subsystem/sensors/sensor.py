"""Common three-axis sensor configuration.

Vectors are in metres and tesla where applicable. Orientation and misalignment
are scalar-first quaternions rotating body coordinates into sensor coordinates.
"""

from enum import IntEnum
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.bias.bias import Bias, as_bias_model


class StandaloneStream(IntEnum):
    """Stable Philox words for direct reads. The upper bit selects a bias walk."""

    GYROSCOPE = 0x40000100
    MAGNETOMETER = 0x40000101
    AUTONOMOUS_STAR_TRACKER = 0x40000102
    COARSE_SUN_SENSOR = 0x40000103
    FINE_SUN_SENSOR = 0x40000104
    FINE_EARTH_SENSOR = 0x40000105
    GNSS = 0x40000106
    ACCELEROMETER = 0x40000107


def validate_fine_sensor_fov(fov_half_angles: np.ndarray) -> None:
    """Check the two angular limits of a fine Sun or Earth sensor in radians."""
    if not all(0.0 < float(angle) <= np.pi / 2 for angle in fov_half_angles):
        raise ValueError("FOV half-angles must be positive and <= pi/2")


def advance_sensor_bias(
    sensor: Any,
    elapsed_seconds: float,
    standard_normal_draw: ArrayLike | None = None,
) -> None:
    """Advance ``sensor.bias`` by its bias model (drift and random walk)."""
    model = sensor.bias_model
    scalar = np.ndim(sensor.bias) == 0
    model.bias = np.atleast_1d(np.array(sensor.bias, dtype=float))
    stream = int(getattr(sensor, "_measurement_stream", 0)) | 0x80000000
    model.advance(elapsed_seconds, standard_normal_draw, getattr(sensor, "seed", 0), stream)
    sensor.bias = model.bias.item() if scalar else model.bias.copy()


class Sensor:
    """Numba-compatible sensor configuration; noise is a 3x3 covariance.

    ``bias`` is a constant 3-vector or a :class:`~GenADCS.backends.python.bias.Bias`
    model. The sensor owns a copy of the model in ``bias_model``; ``bias`` is
    always the current bias vector.
    """

    def __init__(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        misalignment: np.ndarray,
        saturation_value: float,
        noise: np.ndarray,
        bias: np.ndarray | Bias,
        estimate_bias: bool = False,
        *,
        owner: str | None = None,
    ) -> None:
        if (
            position.shape != (3,)
            or orientation.shape != (4,)
            or misalignment.shape != (4,)
        ):
            raise ValueError("position must have 3 components and quaternions 4")
        if noise.shape != (3, 3) or (not isinstance(bias, Bias) and bias.shape != (3,)):
            raise ValueError("noise must be a 3x3 covariance and bias a 3-vector")
        if np.isnan(saturation_value) or saturation_value <= 0.0:
            raise ValueError("saturation_value must be positive")
        orientation_norm = np.sqrt(np.dot(orientation, orientation))
        misalignment_norm = np.sqrt(np.dot(misalignment, misalignment))
        for norm in (orientation_norm, misalignment_norm):
            if not np.isfinite(norm) or norm == 0.0:
                raise ValueError("quaternion must have nonzero finite norm")
        if not np.isfinite(noise).all():
            raise ValueError("noise covariance must be finite")
        self.position = position
        self.orientation = orientation / orientation_norm
        self.misalignment = misalignment / misalignment_norm
        self.saturation_value = saturation_value
        self.noise = noise
        owner = owner or type(self).__name__
        self.bias_model, self.bias = as_bias_model(bias, 3, owner)
        self.estimate_bias = bool(estimate_bias)
        self.enabled = True

    def advance_bias(
        self, elapsed_seconds: float, standard_normal_draw: ArrayLike | None = None
    ) -> None:
        """Advance the bias by its model: drift plus a random-walk step."""
        advance_sensor_bias(self, elapsed_seconds, standard_normal_draw)

    def availability(self) -> bool:
        return self.enabled
