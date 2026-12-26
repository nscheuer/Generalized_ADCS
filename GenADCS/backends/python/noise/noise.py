"""Noise configuration and cached numerical kernels for compiled simulation."""

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.python.helpers.random.philox import next_draw, standard_normals, validate_seed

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


def _broadcast_vector(value: ArrayLike, size: int, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.size == 1:
        vector = np.full(size, vector[0])
    if vector.shape != (size,):
        raise ValueError(f"{name} must be a scalar or match the covariance dimension")
    return np.ascontiguousarray(vector)


def _readonly_view(matrix: np.ndarray | None) -> np.ndarray | None:
    if matrix is None:
        return None
    # A deep copy of a NumPy array can be writable again. Freeze the owner
    # before exposing a view, including on copied noise models.
    matrix.setflags(write=False)
    return matrix.view()


class Noise:
    r"""Gaussian covariance noise; ``cholesky_factor`` enters compiled kernels.

    The applied perturbation is :math:`n = \mathrm{clip}(\mu + L z,\ n_{\min},
    n_{\max})` with :math:`z \sim \mathcal{N}(0, I)`, so ``apply`` returns
    ``value + n``. ``mean`` (:math:`\mu`) and ``bounds`` default to a zero
    mean and no clipping. The bounds clip the noise sample, not the output.
    """

    def __init__(
        self,
        covariance: ArrayLike | None = None,
        mean: ArrayLike | None = None,
        bounds: tuple[ArrayLike, ArrayLike] | None = None,
    ) -> None:
        r"""Initialize covariance noise model.

        :param covariance: Finite symmetric positive-definite covariance matrix, or ``None`` for an unconfigured base model.
        :type covariance: ArrayLike | None
        :param mean: Constant noise offset, a scalar or one value per axis; ``None`` for zero mean.
        :type mean: ArrayLike | None
        :param bounds: ``(lower, upper)`` limits on the noise sample, each a scalar or one value per axis (``±inf`` allowed); ``None`` for no clipping.
        :type bounds: tuple[ArrayLike, ArrayLike] | None
        :raises ValueError: If the covariance, mean or bounds are invalid.

        """
        self.mean = None
        self.bounds = None
        if covariance is None:
            if mean is not None or bounds is not None:
                raise ValueError("mean and bounds require a covariance")
            self._covariance: np.ndarray | None = None
            self._cholesky_factor: np.ndarray | None = None
            return
        matrix = np.array(covariance, dtype=np.float64, copy=True)
        if (
            matrix.ndim != 2
            or matrix.shape[0] == 0
            or matrix.shape[0] != matrix.shape[1]
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("covariance must be a finite non-empty square matrix")
        if np.any(matrix.diagonal() <= 0):
            raise np.linalg.LinAlgError("covariance must be positive definite")
        # Check each pair in correlation units. A noisy third axis must
        # not mask a mismatch between two much quieter axes.
        sigma = np.sqrt(matrix.diagonal())
        with np.errstate(over="ignore"):
            if np.any(np.abs(matrix - matrix.T) > 1e-12 * np.outer(sigma, sigma)):
                raise ValueError("covariance must be symmetric")
        factor = np.linalg.cholesky(matrix)
        self._covariance = matrix
        self._cholesky_factor = factor
        size = matrix.shape[0]
        if mean is not None:
            mean = _broadcast_vector(mean, size, "mean")
            if not np.all(np.isfinite(mean)):
                raise ValueError("mean must be finite")
            self.mean = mean
        if bounds is not None:
            if len(bounds) != 2:
                raise ValueError("bounds must be a (lower, upper) pair")
            lower = _broadcast_vector(bounds[0], size, "lower bound")
            upper = _broadcast_vector(bounds[1], size, "upper bound")
            if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
                raise ValueError("bounds must not be NaN")
            if np.any(lower > upper):
                raise ValueError("each lower bound must be <= the upper bound")
            self.bounds = (lower, upper)

    @property
    def covariance(self) -> np.ndarray | None:
        """Read-only covariance. Replace the noise object to change the distribution."""
        return _readonly_view(self._covariance)

    @property
    def cholesky_factor(self) -> np.ndarray | None:
        """Read-only lower triangle used for sampling."""
        return _readonly_view(self._cholesky_factor)

    @property
    def seed(self) -> int:
        """The seed of standalone draws. Setting it restarts the sequence."""
        return getattr(self, "_seed", 0)

    @seed.setter
    def seed(self, value: int | np.integer) -> None:
        self._seed = int(validate_seed(value))
        self._random_tick = 0

    def _shape(self, sample: np.ndarray) -> np.ndarray:
        mean = getattr(self, "mean", None)
        if mean is not None:
            sample = mean + sample
        bounds = getattr(self, "bounds", None)
        if bounds is not None:
            sample = np.clip(sample, bounds[0], bounds[1])
        return sample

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
        :return: Noisy vector ``value + clip(mean + L z, lower, upper)``.
        :rtype: numpy.ndarray
        :raises NotImplementedError: If no covariance is configured.
        :raises ValueError: If ``value`` length does not match covariance dimension.

        """
        factor = getattr(self, "_cholesky_factor", None)
        if factor is None:
            raise NotImplementedError(
                f"{type(self).__name__}.apply() has no Gaussian covariance. "
                "Use Noise(covariance=...) for direct sampling."
            )
        value = np.asarray(value, dtype=np.float64)
        if value.shape != (factor.shape[0],):
            raise ValueError("value length must match noise covariance")
        if rng is not None:
            return value + self._shape(factor @ rng.standard_normal(value.size))
        return value + self._shape(factor @ next_draw(self, value.size))
