"""Numba-compatible pair of opposed coarse Sun sensors (0.2.2's ``SunPair``)."""

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.bias.bias import Bias, as_bias_model
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    sun_pair_attitude_jacobian,
)
from GenADCS.backends.python.helpers.random.philox import next_draw

from .kernels import (
    sun_pair_available,
    sun_pair_information,
    sun_pair_scalar_measurement,
)
from .sensor import advance_sensor_bias


def pair_sensitivity(sensitivity: ArrayLike) -> np.ndarray:
    """Return ``(positive, negative)`` hemisphere gains from a scalar or a pair."""
    values = np.atleast_1d(np.asarray(sensitivity, dtype=float))
    if values.shape == (1,):
        values = np.repeat(values, 2)
    if values.shape != (2,):
        raise ValueError("sensitivity must be a scalar or a (positive, negative) pair")
    return values


def _unit(vector: np.ndarray) -> np.ndarray:
    """Normalize the mounting quaternions and sensor axis."""
    vector = np.asarray(vector, dtype=float)
    norm = np.sqrt(np.dot(vector, vector))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("orientation, misalignment and axis must have nonzero finite norms")
    return vector / norm


class CoarseSunSensorPair:
    """Two opposed photodiodes along one axis that give one signed reading.

    The reading is ``k * a . s + b + noise``, where ``a`` is the unit ``axis``
    (in sensor coordinates), ``s`` the unit Sun direction and ``k`` the gain
    of the lit hemisphere: ``sensitivity[0]`` when ``a . s > 0``, otherwise
    ``sensitivity[1]``. A scalar ``sensitivity`` is used for both. Nothing is
    clipped, so readings near ``a . s = 0`` can be negative. There is no field
    of view and no saturation; simulations return NaN in eclipse.
    """

    def __init__(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        misalignment: np.ndarray,
        axis: np.ndarray,
        sensitivity: ArrayLike,
        noise_variance: float,
        bias: float | Bias,
        estimate_bias: bool = False,
    ) -> None:
        if position.shape != (3,) or axis.shape != (3,):
            raise ValueError("position and axis must have 3 components")
        if orientation.shape != (4,) or misalignment.shape != (4,):
            raise ValueError("orientation and misalignment must be quaternions")
        gains = pair_sensitivity(sensitivity)
        if not np.all(np.isfinite(gains)) or np.any(gains <= 0.0):
            raise ValueError("sensitivity must be finite and positive")
        if not np.isfinite(noise_variance) or noise_variance <= 0.0:
            raise ValueError("noise variance must be finite and positive")
        self.position = position
        self.orientation = _unit(orientation)
        self.misalignment = _unit(misalignment)
        self.axis = _unit(axis)
        self.sensitivity = gains
        self.noise_variance = noise_variance
        self.noise_std = np.sqrt(noise_variance)
        self.bias_model, self.bias = as_bias_model(bias, 1, "CoarseSunSensorPair")
        if isinstance(bias, Bias):
            self.bias = self.bias_model.bias.item()
        self.estimate_bias = bool(estimate_bias)
        self.enabled = True

    def advance_bias(
        self, elapsed_seconds: float, standard_normal_draw: np.ndarray | None = None
    ) -> None:
        """Advance the bias by its model: drift plus a random-walk step."""
        advance_sensor_bias(self, elapsed_seconds, standard_normal_draw)

    def _measure(
        self,
        sun_inertial: np.ndarray,
        attitude: np.ndarray,
        bias: float,
        with_bias: bool,
        draw: np.ndarray | None,
    ) -> float:
        return sun_pair_scalar_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.axis,
            self.sensitivity[0],
            self.sensitivity[1],
            bias,
            self.noise_std,
            with_bias,
            draw is not None,
            draw,
        )

    def _effective_bias(self, sun_inertial: np.ndarray, attitude: np.ndarray) -> float:
        """Current bias plus the scale-factor error times the ideal value."""
        scale = self.bias_model.scale_factor_error[0]
        if scale == 0.0:
            return self.bias
        return self.bias + scale * self._measure(
            sun_inertial, attitude, 0.0, False, None
        )

    def noiseless_biasfree_measurement(
        self, sun_inertial: np.ndarray, attitude: np.ndarray
    ) -> float:
        return self._measure(sun_inertial, attitude, self.bias, False, None)

    def noiseless_biased_measurement(
        self, sun_inertial: np.ndarray, attitude: np.ndarray
    ) -> float:
        return self._measure(
            sun_inertial,
            attitude,
            self._effective_bias(sun_inertial, attitude),
            True,
            None,
        )

    def noisy_biasfree_measurement(
        self, sun_inertial: np.ndarray, attitude: np.ndarray
    ) -> float:
        return self._measure(
            sun_inertial, attitude, self.bias, False, next_draw(self, 1)
        )

    def noisy_biased_measurement(
        self, sun_inertial: np.ndarray, attitude: np.ndarray
    ) -> float:
        return self._measure(
            sun_inertial,
            attitude,
            self._effective_bias(sun_inertial, attitude),
            True,
            next_draw(self, 1),
        )

    def jacobian_bias(self) -> float:
        return 1.0

    def _jacobian(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, delta: np.ndarray, kind: int
    ) -> np.ndarray:
        return sun_pair_attitude_jacobian(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.axis,
            self.sensitivity[0],
            self.sensitivity[1],
            delta,
            kind,
        )

    def jacobian_relative_quaternion(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, delta_quaternion: np.ndarray
    ) -> np.ndarray:
        return self._jacobian(sun_inertial, attitude, delta_quaternion, 0)

    def jacobian_relative_mrp(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, delta_mrp: np.ndarray
    ) -> np.ndarray:
        return self._jacobian(sun_inertial, attitude, delta_mrp, 1)

    def jacobian_relative_angle_vector(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, delta_angle: np.ndarray
    ) -> np.ndarray:
        return self._jacobian(sun_inertial, attitude, delta_angle, 2)

    def availability(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, sun_visible: bool = True
    ) -> bool:
        return sun_pair_available(sun_inertial, self.enabled, sun_visible)

    def fisher_information_matrix(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, sun_visible: bool = True
    ) -> np.ndarray:
        if not self.availability(sun_inertial, attitude, sun_visible):
            return np.zeros((3, 3))
        return sun_pair_information(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.axis,
            self.sensitivity[0],
            self.sensitivity[1],
            self.noise_variance,
        )
