"""Noise configuration and cached numerical kernels for compiled simulation."""

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.python.helpers.random.philox import next_draw, standard_normals

DEFAULT_SEED = np.uint64(0)


@njit(cache=True, nogil=True)
def gaussian_sample(
    cholesky_factor: np.ndarray, seed: int | np.integer = DEFAULT_SEED, tick: int = 0
) -> np.ndarray:
    r"""Draw correlated zero-mean Gaussian noise using a prepared Cholesky factor.

    :param cholesky_factor: Lower-triangular Cholesky factor :math:`L` of the covariance matrix.
    :type cholesky_factor: numpy.ndarray
    :param seed: Random seed for Philox PRNG.
    :type seed: int | numpy.integer
    :param tick: Simulation tick counter for deterministic sampling.
    :type tick: int
    :return: Correlated zero-mean Gaussian noise vector.
    :rtype: numpy.ndarray

    """
    return cholesky_factor @ standard_normals(seed, tick, 0, cholesky_factor.shape[0])


@njit(cache=True, nogil=True)
def add_gaussian_noise(
    value: np.ndarray,
    cholesky_factor: np.ndarray,
    seed: int | np.integer = DEFAULT_SEED,
    tick: int = 0,
) -> np.ndarray:
    r"""Add correlated zero-mean Gaussian noise to a vector.

    :param value: Nominal input vector.
    :type value: numpy.ndarray
    :param cholesky_factor: Lower-triangular Cholesky factor :math:`L` of the covariance matrix.
    :type cholesky_factor: numpy.ndarray
    :param seed: Random seed for Philox PRNG.
    :type seed: int | numpy.integer
    :param tick: Simulation tick counter for deterministic sampling.
    :type tick: int
    :return: Noisy vector ``value + L @ z``.
    :rtype: numpy.ndarray

    """
    return value + gaussian_sample(cholesky_factor, seed, tick)


class Noise:
    r"""Gaussian covariance noise; ``cholesky_factor`` enters compiled kernels."""

    def __init__(self, covariance: ArrayLike | None = None) -> None:
        r"""Initialize covariance noise model.

        :param covariance: Square positive-definite covariance matrix, or ``None`` for an unconfigured base model.
        :type covariance: ArrayLike | None
        :raises ValueError: If ``covariance`` is not a square 2D matrix.

        """
        if covariance is None:
            self.covariance = None
            self.cholesky_factor = None
            return
        covariance = np.asarray(covariance, dtype=np.float64)
        if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
            raise ValueError("covariance must be a square matrix")
        self.cholesky_factor = np.linalg.cholesky(covariance)
        self.covariance = covariance

    def apply(
        self,
        value: ArrayLike,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        r"""Apply additive correlated Gaussian noise to ``value``.

        :param value: Nominal input vector whose length matches the covariance dimension.
        :type value: ArrayLike
        :param dt: Time step in seconds (unused for white covariance noise).
        :type dt: float
        :param rng: Optional NumPy random generator; if ``None``, uses internal Philox draw.
        :type rng: numpy.random.Generator | None
        :return: Noisy vector.
        :rtype: numpy.ndarray
        :raises NotImplementedError: If no covariance is configured.
        :raises ValueError: If ``value`` length does not match covariance dimension.

        """
        factor = getattr(self, "cholesky_factor", None)
        if factor is None:
            raise NotImplementedError(
                "configure a covariance or use a concrete noise model"
            )
        value = np.asarray(value, dtype=np.float64)
        if value.shape != (factor.shape[0],):
            raise ValueError("value length must match noise covariance")
        if rng is not None:
            return value + factor @ rng.standard_normal(value.size)
        return value + factor @ next_draw(self, value.size)
