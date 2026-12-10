"""Numba-compatible photodiode coarse Sun sensor."""

import numpy as np

from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    coarse_sun_attitude_jacobian,
)
from GenADCS.backends.python.bias.bias import Bias, as_bias_model
from GenADCS.backends.python.helpers.random.philox import next_draw

from .kernels import (
    coarse_sun_available,
    coarse_sun_information,
    scalar_sun_measurement,
)
from .sensor import advance_sensor_bias


class CoarseSunSensor:
    """One photodiode; mounting quaternions map body axes to sensor axes.

    ``normal`` is expressed in sensor coordinates. ``noise_variance`` is the
    scalar measurement variance, and ``fov_half_angle`` is in radians.
    """

    def __init__(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        misalignment: np.ndarray,
        normal: np.ndarray,
        sensitivity: float,
        saturation_value: float,
        noise_variance: float,
        bias: float | Bias,
        fov_half_angle: float,
        estimate_bias: bool = False,
    ) -> None:
        if position.shape != (3,) or normal.shape != (3,):
            raise ValueError("position and normal must have 3 components")
        if orientation.shape != (4,) or misalignment.shape != (4,):
            raise ValueError("orientation and misalignment must be quaternions")
        norm = np.sqrt(np.dot(normal, normal))
        if norm == 0.0 or sensitivity <= 0.0 or saturation_value <= 0.0:
            raise ValueError(
                "normal must be nonzero; sensitivity and saturation positive"
            )
        if (
            noise_variance <= 0.0
            or fov_half_angle <= 0.0
            or fov_half_angle > np.pi / 2.0
        ):
            raise ValueError("noise variance and FOV must be positive; FOV <= pi/2")
        self.position = position
        self.orientation = orientation / np.sqrt(np.dot(orientation, orientation))
        self.misalignment = misalignment / np.sqrt(np.dot(misalignment, misalignment))
        self.normal = normal / norm
        self.sensitivity = sensitivity
        self.saturation_value = saturation_value
        self.noise_variance = noise_variance
        self.noise_std = np.sqrt(noise_variance)
        self.bias_model, self.bias = as_bias_model(bias, 1, "CoarseSunSensor")
        if isinstance(bias, Bias):
            self.bias = self.bias_model.bias.item()
        self.estimate_bias = bool(estimate_bias)
        self.fov_half_angle = fov_half_angle
        self.enabled = True

    def advance_bias(
        self, elapsed_seconds: float, standard_normal_draw: np.ndarray | None = None
    ) -> None:
        """Advance the bias by its model: drift plus a random-walk step."""
        advance_sensor_bias(self, elapsed_seconds, standard_normal_draw)

    def _effective_bias(self, sun_inertial: np.ndarray, attitude: np.ndarray) -> float:
        """Current bias plus the scale-factor error of the unsaturated ideal value."""
        scale = self.bias_model.scale_factor_error[0]
        if scale == 0.0:
            return self.bias
        return self.bias + scale * scalar_sun_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.bias,
            self.noise_std,
            np.inf,
            False,
            False,
        )

    def noiseless_biasfree_measurement(
        self, sun_inertial: np.ndarray, attitude: np.ndarray
    ) -> float:
        return scalar_sun_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.bias,
            self.noise_std,
            self.saturation_value,
            False,
            False,
        )

    def noiseless_biased_measurement(
        self, sun_inertial: np.ndarray, attitude: np.ndarray
    ) -> float:
        return scalar_sun_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self._effective_bias(sun_inertial, attitude),
            self.noise_std,
            self.saturation_value,
            True,
            False,
        )

    def noisy_biasfree_measurement(
        self, sun_inertial: np.ndarray, attitude: np.ndarray
    ) -> float:
        return scalar_sun_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.bias,
            self.noise_std,
            self.saturation_value,
            False,
            True,
            next_draw(self, 1),
        )

    def noisy_biased_measurement(
        self, sun_inertial: np.ndarray, attitude: np.ndarray
    ) -> float:
        return scalar_sun_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self._effective_bias(sun_inertial, attitude),
            self.noise_std,
            self.saturation_value,
            True,
            True,
            next_draw(self, 1),
        )

    def jacobian_bias(self) -> float:
        return 1.0

    def jacobian_relative_quaternion(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, delta_quaternion: np.ndarray
    ) -> np.ndarray:
        return coarse_sun_attitude_jacobian(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            delta_quaternion,
            0,
        )

    def jacobian_relative_mrp(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, delta_mrp: np.ndarray
    ) -> np.ndarray:
        return coarse_sun_attitude_jacobian(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            delta_mrp,
            1,
        )

    def jacobian_relative_angle_vector(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, delta_angle: np.ndarray
    ) -> np.ndarray:
        return coarse_sun_attitude_jacobian(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            delta_angle,
            2,
        )

    def availability(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, sun_visible: bool = True
    ) -> bool:
        return bool(
            coarse_sun_available(
                sun_inertial,
                attitude,
                self.orientation,
                self.misalignment,
                self.normal,
                self.fov_half_angle,
                self.enabled,
                sun_visible,
            )
        )

    def fisher_information_matrix(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, sun_visible: bool = True
    ) -> np.ndarray:
        if not self.availability(sun_inertial, attitude, sun_visible):
            return np.zeros((3, 3))
        return coarse_sun_information(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.noise_variance,
        )
