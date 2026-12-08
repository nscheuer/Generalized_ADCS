"""Numba-compatible three-axis specific-force accelerometer."""

import numpy as np

from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    attitude_vector_jacobian_angle,
    attitude_vector_jacobian_mrp,
    attitude_vector_jacobian_quaternion,
    rotate_inertial_to_sensor,
)
from GenADCS.backends.python.bias.bias import Bias
from GenADCS.backends.python.helpers.random.philox import next_draw

from .kernels import vector_measurement
from .sensor import Sensor, advance_sensor_bias


class Accelerometer:
    """Measures inertial specific force, rotated into sensor/body axes.

    Inputs ``acceleration_inertial`` and ``gravity_inertial`` are combined as
    ``a - g`` (specific force), then transformed using the shared mounting.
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
    ) -> None:
        base = Sensor(
            position, orientation, misalignment, saturation_value, noise, bias,
            estimate_bias=estimate_bias, owner=type(self).__name__,
        )
        self.position = base.position
        self.orientation = base.orientation
        self.misalignment = base.misalignment
        self.saturation_value = base.saturation_value
        self.noise = base.noise
        self.noise_cholesky = np.linalg.cholesky(self.noise)
        self.bias = base.bias
        self.bias_model = base.bias_model
        self.estimate_bias = base.estimate_bias
        self.enabled = base.enabled

    def advance_bias(
        self, elapsed_seconds: float, standard_normal_draw: np.ndarray | None = None
    ) -> None:
        """Advance the bias by its model: drift plus a random-walk step."""
        advance_sensor_bias(self, elapsed_seconds, standard_normal_draw)

    def _effective_bias(
        self, specific_force_inertial: np.ndarray, attitude: np.ndarray
    ) -> np.ndarray:
        """Current bias plus the scale-factor error of the unsaturated ideal value."""
        scale = self.bias_model.scale_factor_error
        if not np.any(scale != 0.0):
            return self.bias
        return self.bias + scale * vector_measurement(
            specific_force_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.bias,
            self.noise_cholesky,
            np.inf,
            False,
            False,
        )

    def noiseless_biasfree_measurement(
        self,
        acceleration_inertial: np.ndarray,
        gravity_inertial: np.ndarray,
        attitude: np.ndarray,
    ) -> np.ndarray:
        return vector_measurement(
            acceleration_inertial - gravity_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.bias,
            self.noise_cholesky,
            self.saturation_value,
            False,
            False,
        )

    def noiseless_biased_measurement(
        self,
        acceleration_inertial: np.ndarray,
        gravity_inertial: np.ndarray,
        attitude: np.ndarray,
    ) -> np.ndarray:
        return vector_measurement(
            acceleration_inertial - gravity_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self._effective_bias(acceleration_inertial - gravity_inertial, attitude),
            self.noise_cholesky,
            self.saturation_value,
            True,
            False,
        )

    def noisy_biasfree_measurement(
        self,
        acceleration_inertial: np.ndarray,
        gravity_inertial: np.ndarray,
        attitude: np.ndarray,
    ) -> np.ndarray:
        return vector_measurement(
            acceleration_inertial - gravity_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.bias,
            self.noise_cholesky,
            self.saturation_value,
            False,
            True,
            next_draw(self, 3),
        )

    def noisy_biased_measurement(
        self,
        acceleration_inertial: np.ndarray,
        gravity_inertial: np.ndarray,
        attitude: np.ndarray,
    ) -> np.ndarray:
        return vector_measurement(
            acceleration_inertial - gravity_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self._effective_bias(acceleration_inertial - gravity_inertial, attitude),
            self.noise_cholesky,
            self.saturation_value,
            True,
            True,
            next_draw(self, 3),
        )

    def jacobian_relative_quaternion(
        self,
        acceleration_inertial: np.ndarray,
        gravity_inertial: np.ndarray,
        attitude: np.ndarray,
        delta_quaternion: np.ndarray,
    ) -> np.ndarray:
        force = rotate_inertial_to_sensor(
            acceleration_inertial - gravity_inertial,
            attitude,
            self.orientation,
            self.misalignment,
        )
        return attitude_vector_jacobian_quaternion(force, delta_quaternion)

    def jacobian_relative_mrp(
        self,
        acceleration_inertial: np.ndarray,
        gravity_inertial: np.ndarray,
        attitude: np.ndarray,
        delta_mrp: np.ndarray,
    ) -> np.ndarray:
        force = rotate_inertial_to_sensor(
            acceleration_inertial - gravity_inertial,
            attitude,
            self.orientation,
            self.misalignment,
        )
        return attitude_vector_jacobian_mrp(force, delta_mrp)

    def jacobian_relative_angle_vector(
        self,
        acceleration_inertial: np.ndarray,
        gravity_inertial: np.ndarray,
        attitude: np.ndarray,
        delta_angle: np.ndarray,
    ) -> np.ndarray:
        force = rotate_inertial_to_sensor(
            acceleration_inertial - gravity_inertial,
            attitude,
            self.orientation,
            self.misalignment,
        )
        return attitude_vector_jacobian_angle(force, delta_angle)

    def jacobian_bias(self) -> np.ndarray:
        return np.eye(3)

    def availability(self) -> bool:
        return self.enabled
