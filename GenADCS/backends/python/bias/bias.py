"""Bounded random-walk bias model."""

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.python.helpers.random.philox import (
    standard_normals,
    validate_seed,
)

DEFAULT_SEED = np.uint64(0)


@njit(cache=True)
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


@njit(cache=True)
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


class Bias:
    r"""Bias with a configurable initial value, random-walk rate, and bounds.

    :param bias: Initial bias value or array.
    :type bias: ArrayLike
    :param std_bias: Random-walk diffusion rate per :math:`\sqrt{\text{s}}`.
    :type std_bias: ArrayLike
    :param bounds: ``(lower, upper)`` clamp bounds broadcastable to ``bias``.
    :type bounds: tuple[ArrayLike, ArrayLike]

    """

    def __init__(
        self,
        bias: ArrayLike = 0.0,
        std_bias: ArrayLike = 0.0,
        bounds: tuple[ArrayLike, ArrayLike] = (-np.inf, np.inf),
    ) -> None:
        bias = np.atleast_1d(np.asarray(bias, dtype=float))
        std_bias = np.atleast_1d(np.asarray(std_bias, dtype=float))
        lo, hi = (np.asarray(bound, dtype=float) for bound in bounds)
        try:
            bias, std_bias, lo, hi = np.broadcast_arrays(bias, std_bias, lo, hi)
        except ValueError as exc:
            raise ValueError(
                "bias, std_bias, and bounds must be broadcastable to the same shape."
            ) from exc
        if np.any(lo > hi):
            raise ValueError(
                "Each lower bound must be <= the corresponding upper bound."
            )
        self.bias = bias.copy()
        self.estimated_std_bias = np.zeros_like(bias, dtype=float)
        self.std_bias = std_bias.copy()
        self.last_bias_time = float("nan")
        self.bounds = (lo.copy(), hi.copy())
        self._random_tick = 0

    def __bool__(self) -> bool:
        return not (np.all(self.bias == 0.0) and np.all(self.std_bias == 0.0))

    def broadcast_to(self, length: int, *, owner: str = "sensor") -> "Bias":
        r"""Broadcast a scalar bias model to match a multi-axis sensor.

        :param length: Target vector length.
        :type length: int
        :param owner: Descriptive name used in dimension-mismatch errors.
        :type owner: str
        :return: Bias model of length ``length``.
        :rtype: Bias

        """
        if self.std_bias.size == length or type(self) is not Bias:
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
        )

    def copy(self) -> "Bias":
        r"""Return an independent deep copy of this bias model.

        :return: Copied bias instance.
        :rtype: Bias

        """
        result = Bias(self.bias, self.std_bias, self.bounds)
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
        if rng is None:
            draw = standard_normals(
                validate_seed(seed), self._random_tick, stream, self.bias.size
            ).reshape(self.bias.shape)
            self.bias = self.bias + self.std_bias * np.sqrt(dt_sec) * draw
            self._random_tick += 1
        else:
            self.bias = rng.normal(loc=self.bias, scale=self.std_bias * np.sqrt(dt_sec))
        self.bias = np.clip(self.bias, self.bounds[0], self.bounds[1])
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

        :param value: Nominal measurement array matching the bias shape.
        :type value: ArrayLike
        :param dt: Time step in seconds (kept for interface compatibility).
        :type dt: float
        :param rng: Optional NumPy random generator (unused by base ``Bias``).
        :type rng: numpy.random.Generator or None
        :return: Biased measurement array.
        :rtype: numpy.ndarray

        """
        value = np.asarray(value, dtype=np.float64)
        if value.shape != self.bias.shape:
            raise ValueError("value and bias must have matching shapes")
        return add_bias(value, self.bias)


__all__ = ["Bias"]
