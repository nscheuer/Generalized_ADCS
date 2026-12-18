"""Sensor bias model: offset, linear drift, bounded random walk and scale-factor error."""

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.python.helpers.random.philox import (
    standard_normals,
    validate_seed,
)

DEFAULT_SEED = np.uint64(0)


@njit(cache=True, nogil=True)
def add_bias(value: np.ndarray, bias: np.ndarray) -> np.ndarray:
    r"""Add a prepared bias vector within a compiled measurement kernel.

    :param value: Nominal measurement array.
    :type value: numpy.ndarray
    :param bias: Bias array with the same shape as ``value``.
    :type bias: numpy.ndarray
    :return: Biased measurement array.
    :rtype: numpy.ndarray

    """
    return value + bias


@njit(cache=True, nogil=True)
def advance_random_walk_bias(
    current: np.ndarray,
    standard_deviation: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    dt_seconds: float,
    seed: int | np.integer = DEFAULT_SEED,
    tick: int = 0,
    stream: int = 0x80000000,
) -> np.ndarray:
    r"""Advance a bounded vector random walk by elapsed seconds.

    :param current: Current bias vector.
    :type current: numpy.ndarray
    :param standard_deviation: Random-walk diffusion rate per :math:`\sqrt{\text{s}}`.
    :type standard_deviation: numpy.ndarray
    :param lower: Elementwise lower clamp bounds.
    :type lower: numpy.ndarray
    :param upper: Elementwise upper clamp bounds.
    :type upper: numpy.ndarray
    :param dt_seconds: Elapsed time in seconds (must be non-negative).
    :type dt_seconds: float
    :param seed: Philox PRNG seed.
    :type seed: int or numpy.integer
    :param tick: Counter tick for deterministic Philox sampling.
    :type tick: int
    :param stream: Philox stream identifier.
    :type stream: int
    :return: Updated, clamped bias vector.
    :rtype: numpy.ndarray

    """
    if dt_seconds < 0.0:
        raise ValueError("dt_seconds must be nonnegative")
    candidate = current + standard_deviation * np.sqrt(dt_seconds) * standard_normals(
        seed, tick, stream, current.size
    )
    return np.minimum(np.maximum(candidate, lower), upper)


@njit(cache=True, nogil=True)
def advance_bias(
    current: np.ndarray,
    drift_rate: np.ndarray,
    standard_deviation: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    dt_seconds: float,
    draw: np.ndarray,
) -> np.ndarray:
    r"""Advance a drifting, bounded random-walk bias by elapsed seconds.

    .. math::
        b_{k+1} = \operatorname{clip}\left(b_k + \dot{b}\,\Delta t
        + \sigma_b \sqrt{\Delta t}\, z,\ b_{\min},\ b_{\max}\right)

    :param current: Current bias vector :math:`b_k`.
    :type current: numpy.ndarray
    :param drift_rate: Linear drift rate :math:`\dot{b}` per second.
    :type drift_rate: numpy.ndarray
    :param standard_deviation: Random-walk diffusion rate :math:`\sigma_b` per :math:`\sqrt{\text{s}}`.
    :type standard_deviation: numpy.ndarray
    :param lower: Elementwise lower clamp bounds.
    :type lower: numpy.ndarray
    :param upper: Elementwise upper clamp bounds.
    :type upper: numpy.ndarray
    :param dt_seconds: Elapsed time in seconds (must be non-negative).
    :type dt_seconds: float
    :param draw: Standard-normal variates :math:`z`, one per bias component.
    :type draw: numpy.ndarray
    :return: Updated, clamped bias vector.
    :rtype: numpy.ndarray

    """
    if dt_seconds < 0.0:
        raise ValueError("dt_seconds must be nonnegative")
    candidate = (
        current
        + drift_rate * dt_seconds
        + standard_deviation * np.sqrt(dt_seconds) * draw
    )
    return np.minimum(np.maximum(candidate, lower), upper)


class Bias:
    r"""Sensor bias model with an initial value, drift, random walk, bounds and scale factor.

    The bias starts at ``bias`` and, over a time step :math:`\Delta t`, moves by
    ``drift_rate`` :math:`\cdot\,\Delta t` plus a random-walk increment with
    standard deviation ``std_bias`` :math:`\cdot\sqrt{\Delta t}`; it is then
    clipped to ``bounds``. A sensor that owns the model reads
    :math:`(1 + f)\,h + b`, where :math:`h` is the ideal value, :math:`b` the
    current bias and :math:`f` the ``scale_factor_error``.

    Each parameter and each bound must be a scalar or a nonempty vector.

    :param bias: Initial bias value or vector.
    :type bias: ArrayLike
    :param std_bias: Random-walk diffusion rate per :math:`\sqrt{\text{s}}`.
    :type std_bias: ArrayLike
    :param bounds: ``(lower, upper)`` clamp bounds broadcastable to ``bias``.
    :type bounds: tuple[ArrayLike, ArrayLike]
    :param drift_rate: Linear drift rate per second (default ``0.0``); must be finite.
    :type drift_rate: ArrayLike
    :param scale_factor_error: Fractional gain error :math:`f` (default ``0.0``);
        must be finite and greater than ``-1`` so that the gain :math:`1 + f` is positive.
    :type scale_factor_error: ArrayLike

    """

    def __init__(
        self,
        bias: ArrayLike = 0.0,
        std_bias: ArrayLike = 0.0,
        bounds: tuple[ArrayLike, ArrayLike] = (-np.inf, np.inf),
        *,
        drift_rate: ArrayLike = 0.0,
        scale_factor_error: ArrayLike = 0.0,
    ) -> None:
        bias = np.atleast_1d(np.asarray(bias, dtype=float))
        std_bias = np.atleast_1d(np.asarray(std_bias, dtype=float))
        lo, hi = (np.asarray(bound, dtype=float) for bound in bounds)
        drift_rate = np.asarray(drift_rate, dtype=float)
        scale_factor_error = np.asarray(scale_factor_error, dtype=float)
        parameters = (bias, std_bias, lo, hi, drift_rate, scale_factor_error)
        if any(value.size == 0 for value in parameters):
            raise ValueError("bias parameters cannot be empty")
        if any(value.ndim > 1 for value in parameters):
            raise ValueError("bias parameters must be scalar or one-dimensional")
        try:
            bias, std_bias, lo, hi, drift_rate, scale_factor_error = (
                np.broadcast_arrays(
                    bias, std_bias, lo, hi, drift_rate, scale_factor_error
                )
            )
        except ValueError as exc:
            raise ValueError(
                "bias, std_bias, bounds, drift_rate and scale_factor_error must be "
                "broadcastable to the same shape."
            ) from exc
        if np.any(lo > hi):
            raise ValueError(
                "Each lower bound must be <= the corresponding upper bound."
            )
        if not np.all(np.isfinite(drift_rate)):
            raise ValueError("drift_rate must be finite")
        if not np.all(np.isfinite(scale_factor_error) & (scale_factor_error > -1.0)):
            raise ValueError("scale_factor_error must be finite and greater than -1")
        self.bias = bias.copy()
        self.estimated_std_bias = np.zeros_like(bias, dtype=float)
        self.std_bias = std_bias.copy()
        self.last_bias_time = float("nan")
        self.bounds = (lo.copy(), hi.copy())
        self.drift_rate = drift_rate.copy()
        self.scale_factor_error = scale_factor_error.copy()
        self._random_tick = 0

    def __bool__(self) -> bool:
        return not (
            np.all(self.bias == 0.0)
            and np.all(self.std_bias == 0.0)
            and np.all(self.drift_rate == 0.0)
            and np.all(self.scale_factor_error == 0.0)
        )

    def broadcast_to(self, length: int, *, owner: str = "sensor") -> "Bias":
        r"""Broadcast a scalar bias model to match a multi-axis sensor.

        :param length: Target vector length.
        :type length: int
        :param owner: Descriptive name used in dimension-mismatch errors.
        :type owner: str
        :return: Bias model of length ``length``.
        :rtype: Bias

        """
        if self.std_bias.size == length:
            return self.copy()
        if self.std_bias.size != 1:
            raise ValueError(
                f"{owner} bias model has {self.std_bias.size} entries for a {length}-output sensor"
            )

        def repeat(value: ArrayLike) -> np.ndarray:
            array = np.asarray(value, dtype=float).reshape(-1)
            return np.full(length, array[0]) if array.size == 1 else array.copy()

        return Bias(
            repeat(self.bias),
            repeat(self.std_bias),
            (repeat(self.bounds[0]), repeat(self.bounds[1])),
            drift_rate=repeat(self.drift_rate),
            scale_factor_error=repeat(self.scale_factor_error),
        )

    def copy(self) -> "Bias":
        r"""Return an independent deep copy of this bias model.

        :return: Copied bias instance.
        :rtype: Bias

        """
        result = Bias(
            self.bias,
            self.std_bias,
            self.bounds,
            drift_rate=self.drift_rate,
            scale_factor_error=self.scale_factor_error,
        )
        result.estimated_std_bias = self.estimated_std_bias.copy()
        result._random_tick = self._random_tick
        return result

    def process_covariance(self, dt: float = 1.0) -> np.ndarray:
        r"""Compute the discrete-time process noise covariance matrix.

        :param dt: Time step in seconds (must be finite and non-negative).
        :type dt: float
        :return: Diagonal process covariance matrix.
        :rtype: numpy.ndarray

        """
        dt = float(dt)
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be finite and non-negative")
        return self.process_psd() * dt

    def process_psd(self) -> np.ndarray:
        r"""Compute the continuous-time process noise power spectral density matrix.

        :return: Diagonal PSD matrix with entries :math:`\sigma_{b,i}^2`.
        :rtype: numpy.ndarray

        """
        return np.diagflat(self.std_bias * self.std_bias)

    def advance(
        self,
        elapsed_seconds: float,
        standard_normal_draw: ArrayLike | None = None,
        seed: int | np.integer = 0,
        stream: int = 0x80000000,
    ) -> None:
        r"""Advance the bias by ``elapsed_seconds`` of drift and random walk.

        :param elapsed_seconds: Elapsed time in seconds; nothing happens for values ``<= 0``.
        :type elapsed_seconds: float
        :param standard_normal_draw: Standard-normal variates, one per component.
            ``None`` draws them from the Philox stream of this model.
        :type standard_normal_draw: ArrayLike or None
        :param seed: Philox seed used when no draw is given.
        :type seed: int or numpy.integer
        :param stream: Philox stream identifier used when no draw is given.
        :type stream: int

        """
        elapsed_seconds = float(elapsed_seconds)
        if not elapsed_seconds > 0.0:
            return
        if standard_normal_draw is None:
            draw = standard_normals(
                validate_seed(seed), self._random_tick, stream, self.bias.size
            )
            self._random_tick += 1
        else:
            draw = np.asarray(standard_normal_draw, dtype=float).reshape(-1)
            if draw.size != self.bias.size:
                raise ValueError(
                    "one standard-normal variate is required per bias component"
                )
        self.bias = advance_bias(
            self.bias.reshape(-1),
            self.drift_rate.reshape(-1),
            self.std_bias.reshape(-1),
            np.ascontiguousarray(self.bounds[0]).reshape(-1),
            np.ascontiguousarray(self.bounds[1]).reshape(-1),
            elapsed_seconds,
            draw,
        ).reshape(self.bias.shape)

    def _update_bias(
        self,
        j2000: float,
        rng: np.random.Generator | None = None,
        seed: int | np.integer = 0,
        stream: int = 0x80000000,
    ) -> None:
        j2000 = float(j2000)
        if not np.isfinite(self.last_bias_time):
            self.last_bias_time = j2000
            return
        dt_centuries = j2000 - self.last_bias_time
        if dt_centuries <= 0.0:
            return
        dt_sec = dt_centuries * 36525.0 * 86400.0
        self.advance(
            dt_sec,
            None if rng is None else rng.standard_normal(self.bias.size),
            seed,
            stream,
        )
        self.last_bias_time = j2000

    def get_bias(self, j2000: float) -> float | np.ndarray:
        r"""Return the current bias value.

        :param j2000: Epoch in Julian centuries past J2000.0 (unused; kept for interface compatibility).
        :type j2000: float
        :return: Scalar float for 1-element bias, otherwise the bias array.
        :rtype: float or numpy.ndarray

        """
        return self.bias.item() if self.bias.size == 1 else self.bias

    def apply(
        self,
        value: ArrayLike,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        r"""Apply the current bias to a measurement vector.

        :param value: Measurement vector of shape ``(n,)``, including ``(1,)`` for one channel.
        :type value: ArrayLike
        :param dt: Time step in seconds (kept for interface compatibility).
        :type dt: float
        :param rng: Optional NumPy random generator (unused by base ``Bias``).
        :type rng: numpy.random.Generator or None
        :return: Biased measurement array.
        :rtype: numpy.ndarray

        """
        value = np.asarray(value, dtype=np.float64)
        if value.ndim != 1 or value.shape != self.bias.shape:
            raise ValueError("value and bias must have matching shapes")
        if np.any(self.scale_factor_error != 0.0):
            return add_bias(value, self.bias + self.scale_factor_error * value)
        return add_bias(value, self.bias)


def as_bias_model(
    value: "Bias | ArrayLike", length: int, owner: str = "sensor"
) -> tuple[Bias, Any]:
    r"""Return the bias model a sensor owns and its current bias value.

    A :class:`Bias` (or one of its named subclasses) is copied and broadcast to
    the sensor width; a plain constant bias becomes a fixed model and is
    returned unchanged as the current value.

    :param value: Bias model, or a constant bias with ``length`` components.
    :type value: Bias or ArrayLike
    :param length: Sensor output width.
    :type length: int
    :param owner: Sensor name used in dimension-mismatch errors.
    :type owner: str
    :return: ``(model, current bias)``.
    :rtype: tuple[Bias, Any]

    """
    if isinstance(value, Bias):
        model = value.broadcast_to(length, owner=owner)
        return model, model.bias.copy()
    return Bias(value).broadcast_to(length, owner=owner), value


__all__ = ["Bias", "advance_bias", "as_bias_model"]
