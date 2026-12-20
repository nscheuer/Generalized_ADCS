"""Numba-compatible inertial position and velocity GNSS measurement model."""

import numpy as np

from GenADCS.backends.python.bias.bias import Bias, as_bias_model
from GenADCS.backends.python.helpers.random.philox import next_draw
from GenADCS.backends.shared.validation import check_shape, noise_cholesky

from .kernels import gnss_measurement
from .sensor import StandaloneStream, advance_sensor_bias


class GNSS:
    """Six-axis position/velocity sensor with inertial-frame bias and noise.

    ``noise`` is the 6x6 position/velocity covariance. Bias order is position
    (m), then velocity (m/s). Measurement output follows the same ordering.
    """

    _measurement_stream = StandaloneStream.GNSS
    seed = 0

    def __init__(
        self, noise: np.ndarray, bias: np.ndarray | Bias, estimate_bias: bool = False
    ) -> None:
        check_shape("noise", noise, (6, 6))
        if not isinstance(bias, Bias):
            check_shape("bias", bias, (6,))
        self.noise = noise
        self.noise_cholesky = noise_cholesky(noise)
        self.bias_model, self.bias = as_bias_model(bias, 6, "GNSS")
        self.estimate_bias = bool(estimate_bias)
        self.enabled = True

    def advance_bias(
        self, elapsed_seconds: float, standard_normal_draw: np.ndarray | None = None
    ) -> None:
        """Advance the bias by its model: drift plus a random-walk step."""
        advance_sensor_bias(self, elapsed_seconds, standard_normal_draw)

    def _effective_bias(
        self, position_inertial: np.ndarray, velocity_inertial: np.ndarray
    ) -> np.ndarray:
        """Current bias plus the scale-factor error of the ideal position and velocity."""
        scale = self.bias_model.scale_factor_error
        if not np.any(scale != 0.0):
            return self.bias
        return self.bias + scale * np.concatenate(
            (position_inertial, velocity_inertial)
        )

    def noiseless_biasfree_measurement(
        self, position_inertial: np.ndarray, velocity_inertial: np.ndarray
    ) -> np.ndarray:
        return gnss_measurement(
            position_inertial,
            velocity_inertial,
            self.bias,
            self.noise_cholesky,
            False,
            False,
        )

    def noiseless_biased_measurement(
        self, position_inertial: np.ndarray, velocity_inertial: np.ndarray
    ) -> np.ndarray:
        return gnss_measurement(
            position_inertial,
            velocity_inertial,
            self._effective_bias(position_inertial, velocity_inertial),
            self.noise_cholesky,
            True,
            False,
        )

    def noisy_biasfree_measurement(
        self, position_inertial: np.ndarray, velocity_inertial: np.ndarray
    ) -> np.ndarray:
        return gnss_measurement(
            position_inertial,
            velocity_inertial,
            self.bias,
            self.noise_cholesky,
            False,
            True,
            next_draw(self, 6),
        )

    def noisy_biased_measurement(
        self, position_inertial: np.ndarray, velocity_inertial: np.ndarray
    ) -> np.ndarray:
        return gnss_measurement(
            position_inertial,
            velocity_inertial,
            self._effective_bias(position_inertial, velocity_inertial),
            self.noise_cholesky,
            True,
            True,
            next_draw(self, 6),
        )

    def jacobian_relative_quaternion(self) -> np.ndarray:
        return np.zeros((6, 3))

    def jacobian_relative_mrp(self) -> np.ndarray:
        return np.zeros((6, 3))

    def jacobian_relative_angle_vector(self) -> np.ndarray:
        return np.zeros((6, 3))

    def jacobian_position(self) -> np.ndarray:
        result = np.zeros((6, 3))
        result[0:3, 0:3] = np.eye(3)
        return result

    def jacobian_velocity(self) -> np.ndarray:
        result = np.zeros((6, 3))
        result[3:6, 0:3] = np.eye(3)
        return result

    def jacobian_bias(self) -> np.ndarray:
        return np.eye(6)

    def availability(self) -> bool:
        return self.enabled
