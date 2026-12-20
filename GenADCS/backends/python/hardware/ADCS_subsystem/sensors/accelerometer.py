"""Numba-compatible three-axis specific-force accelerometer."""

import numpy as np

from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    mounted_vector_attitude_jacobian,
)
from GenADCS.backends.python.bias.bias import Bias
from GenADCS.backends.python.helpers.random.philox import next_draw
from GenADCS.backends.shared.validation import noise_cholesky

from .kernels import vector_measurement
from .sensor import Sensor, StandaloneStream, advance_sensor_bias


class Accelerometer:
    """Measures inertial specific force, rotated into sensor/body axes.

    Inputs ``acceleration_inertial`` and ``gravity_inertial`` are combined as
    ``a - g`` (specific force), then transformed using the shared mounting.

    ``noise`` is the 3 x 3 covariance of one reading in (m/s²)². ``bias`` is three
    values or a bias model, and ``saturation_value`` is the largest reading per
    axis, both in m/s² and in sensor axes.
    """

    _measurement_stream = StandaloneStream.ACCELEROMETER
    seed = 0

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
        self.noise_cholesky = noise_cholesky(self.noise)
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
        return mounted_vector_attitude_jacobian(
            acceleration_inertial - gravity_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            delta_quaternion,
            0,
        )

    def jacobian_relative_mrp(
        self,
        acceleration_inertial: np.ndarray,
        gravity_inertial: np.ndarray,
        attitude: np.ndarray,
        delta_mrp: np.ndarray,
    ) -> np.ndarray:
        return mounted_vector_attitude_jacobian(
            acceleration_inertial - gravity_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            delta_mrp,
            1,
        )

    def jacobian_relative_angle_vector(
        self,
        acceleration_inertial: np.ndarray,
        gravity_inertial: np.ndarray,
        attitude: np.ndarray,
        delta_angle: np.ndarray,
    ) -> np.ndarray:
        return mounted_vector_attitude_jacobian(
            acceleration_inertial - gravity_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            delta_angle,
            2,
        )

    def jacobian_bias(self) -> np.ndarray:
        return np.eye(3)

    def availability(self) -> bool:
        return self.enabled
