"""Numba-compatible fine Earth sensor returning two boresight angles."""

import numpy as np

from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    fine_sun_angles,
    fine_sun_attitude_jacobian,
    fine_sun_fisher_information,
)
from GenADCS.backends.python.bias.bias import Bias, as_bias_model
from GenADCS.backends.python.helpers.random.philox import next_draw

from .kernels import fine_direction_available, fine_direction_measurement
from .sensor import StandaloneStream, advance_sensor_bias, validate_fine_sensor_fov


class FineEarthSensor:
    """Two-axis angular Earth sensor.

    In sensor axes (+z along the boresight) it reports
    ``alpha = atan2(e_x, e_z)`` and ``beta = atan2(e_y, e_z)`` for the nadir
    direction ``e`` (toward the Earth's center); both are zero with the Earth's
    center on the boresight. Angles and FOV limits are in radians.
    """

    _measurement_stream = StandaloneStream.FINE_EARTH_SENSOR
    seed = 0

    def __init__(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        misalignment: np.ndarray,
        noise: np.ndarray,
        bias: np.ndarray | Bias,
        fov_half_angles: np.ndarray,
        estimate_bias: bool = False,
    ) -> None:
        if (
            position.shape != (3,)
            or orientation.shape != (4,)
            or misalignment.shape != (4,)
        ):
            raise ValueError("position must be a 3-vector and orientations quaternions")
        if (
            noise.shape != (2, 2)
            or (not isinstance(bias, Bias) and bias.shape != (2,))
            or fov_half_angles.shape != (2,)
        ):
            raise ValueError("noise must be 2x2; bias and FOV must be 2-vectors")
        validate_fine_sensor_fov(fov_half_angles)
        self.position = position
        self.orientation = orientation / np.sqrt(np.dot(orientation, orientation))
        self.misalignment = misalignment / np.sqrt(np.dot(misalignment, misalignment))
        self.noise = noise
        self.noise_cholesky = np.linalg.cholesky(noise)
        self.bias_model, self.bias = as_bias_model(bias, 2, "FineEarthSensor")
        self.estimate_bias = bool(estimate_bias)
        self.fov_half_angles = fov_half_angles
        self.enabled = True

    def advance_bias(
        self, elapsed_seconds: float, standard_normal_draw: np.ndarray | None = None
    ) -> None:
        """Advance the bias by its model: drift plus a random-walk step."""
        advance_sensor_bias(self, elapsed_seconds, standard_normal_draw)

    def _effective_bias(self, earth_inertial: np.ndarray, attitude: np.ndarray) -> np.ndarray:
        """Current bias plus the scale-factor error of the ideal angles."""
        scale = self.bias_model.scale_factor_error
        if not np.any(scale != 0.0):
            return self.bias
        return self.bias + scale * self.noiseless_biasfree_measurement(
            earth_inertial, attitude
        )

    def noiseless_biasfree_measurement(
        self, earth_inertial: np.ndarray, attitude: np.ndarray
    ) -> np.ndarray:
        return fine_direction_measurement(
            earth_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.bias,
            self.noise_cholesky,
            False,
            False,
        )

    def noiseless_biased_measurement(
        self, earth_inertial: np.ndarray, attitude: np.ndarray
    ) -> np.ndarray:
        return fine_direction_measurement(
            earth_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self._effective_bias(earth_inertial, attitude),
            self.noise_cholesky,
            True,
            False,
        )

    def noisy_biasfree_measurement(
        self, earth_inertial: np.ndarray, attitude: np.ndarray
    ) -> np.ndarray:
        return fine_direction_measurement(
            earth_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.bias,
            self.noise_cholesky,
            False,
            True,
            next_draw(self, 2),
        )

    def noisy_biased_measurement(
        self, earth_inertial: np.ndarray, attitude: np.ndarray
    ) -> np.ndarray:
        return fine_direction_measurement(
            earth_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self._effective_bias(earth_inertial, attitude),
            self.noise_cholesky,
            True,
            True,
            next_draw(self, 2),
        )

    def jacobian_bias(self) -> np.ndarray:
        return np.eye(2)

    def jacobian_relative_quaternion(
        self, earth_inertial: np.ndarray, attitude: np.ndarray, delta_quaternion: np.ndarray
    ) -> np.ndarray:
        return fine_sun_attitude_jacobian(
            earth_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            delta_quaternion,
            0,
        )

    def jacobian_relative_mrp(
        self, earth_inertial: np.ndarray, attitude: np.ndarray, delta_mrp: np.ndarray
    ) -> np.ndarray:
        return fine_sun_attitude_jacobian(
            earth_inertial, attitude, self.orientation, self.misalignment, delta_mrp, 1
        )

    def jacobian_relative_angle_vector(
        self, earth_inertial: np.ndarray, attitude: np.ndarray, delta_angle: np.ndarray
    ) -> np.ndarray:
        return fine_sun_attitude_jacobian(
            earth_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            delta_angle,
            2,
        )

    def availability(
        self, earth_inertial: np.ndarray, attitude: np.ndarray, earth_visible: bool = True
    ) -> bool:
        return fine_direction_available(
            earth_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.fov_half_angles,
            self.enabled,
            earth_visible,
        )

    def fisher_information_matrix(
        self, earth_inertial: np.ndarray, attitude: np.ndarray, earth_visible: bool = True
    ) -> np.ndarray:
        if not self.availability(earth_inertial, attitude, earth_visible):
            return np.zeros((3, 3))
        angles = fine_sun_angles(
            earth_inertial, attitude, self.orientation, self.misalignment
        )
        return fine_sun_fisher_information(
            angles, self.noise, self.orientation, self.misalignment
        )
