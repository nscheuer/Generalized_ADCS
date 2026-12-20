"""Compiled three-axis gyroscope measurement model."""

import numpy as np

from GenADCS.backends.python.bias.bias import Bias
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import mounting_dcm
from GenADCS.backends.python.helpers.random.philox import next_draw
from GenADCS.backends.shared.validation import noise_cholesky

from .kernels import rate_measurement
from .sensor import Sensor, StandaloneStream, advance_sensor_bias


class Gyroscope:
    """Three-axis rate sensor with additive sensor-frame bias and covariance.

    ``noise`` is the 3 x 3 covariance of one reading in (rad/s)². ``bias`` is three
    values or a bias model, and ``saturation_value`` is the largest reading per
    axis, both in rad/s and in sensor axes.
    """

    _measurement_stream = StandaloneStream.GYROSCOPE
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
        self, angular_velocity_body: np.ndarray
    ) -> np.ndarray:
        """Current bias plus the scale-factor error of the unsaturated ideal value."""
        scale = self.bias_model.scale_factor_error
        if not np.any(scale != 0.0):
            return self.bias
        return self.bias + scale * rate_measurement(
            angular_velocity_body,
            self.orientation,
            self.misalignment,
            self.bias,
            self.noise_cholesky,
            np.inf,
            False,
            False,
        )

    def noiseless_biasfree_measurement(
        self, angular_velocity_body: np.ndarray
    ) -> np.ndarray:
        return rate_measurement(
            angular_velocity_body,
            self.orientation,
            self.misalignment,
            self.bias,
            self.noise_cholesky,
            self.saturation_value,
            False,
            False,
        )

    def noiseless_biased_measurement(
        self, angular_velocity_body: np.ndarray
    ) -> np.ndarray:
        return rate_measurement(
            angular_velocity_body,
            self.orientation,
            self.misalignment,
            self._effective_bias(angular_velocity_body),
            self.noise_cholesky,
            self.saturation_value,
            True,
            False,
        )

    def noisy_biasfree_measurement(
        self, angular_velocity_body: np.ndarray
    ) -> np.ndarray:
        return rate_measurement(
            angular_velocity_body,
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
        self, angular_velocity_body: np.ndarray
    ) -> np.ndarray:
        return rate_measurement(
            angular_velocity_body,
            self.orientation,
            self.misalignment,
            self._effective_bias(angular_velocity_body),
            self.noise_cholesky,
            self.saturation_value,
            True,
            True,
            next_draw(self, 3),
        )

    def jacobian_angular_velocity(self) -> np.ndarray:
        """Derivative of the ideal, unsaturated sensor rate with respect to body rate."""
        return mounting_dcm(self.orientation, self.misalignment)

    def jacobian_bias(self) -> np.ndarray:
        return np.eye(3)

    def availability(self) -> bool:
        return self.enabled
