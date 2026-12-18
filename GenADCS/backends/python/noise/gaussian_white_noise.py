from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.helpers.random.philox import next_draw

from .noise import Noise


@dataclass(slots=True)
class GaussianWhiteNoise(Noise):
    r"""Independent zero-mean Gaussian white noise configuration.

    ``apply`` draws the same numbers as ``Noise(sigma**2 * np.eye(n))`` with
    the same seed.

    :param standard_deviation: Standard deviation :math:`\sigma` of each independent component.
    :type standard_deviation: float
    :raises ValueError: If ``standard_deviation`` is negative or not finite.

    """

    standard_deviation: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.standard_deviation) or self.standard_deviation < 0.0:
            raise ValueError("standard_deviation must be finite and non-negative")

    def apply(
        self,
        value: ArrayLike,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        r"""Add independent zero-mean Gaussian noise to every element of ``value``.

        :param value: Nominal input; it is flattened to a vector.
        :type value: ArrayLike
        :param dt: Time step in seconds (unused for white noise).
        :type dt: float
        :param rng: Optional NumPy random generator; if ``None``, the object's own seeded draws are used.
        :type rng: numpy.random.Generator | None
        :return: Noisy vector ``value + sigma z``.
        :rtype: numpy.ndarray

        """
        value = np.asarray(value, dtype=np.float64).ravel()
        if rng is not None:
            draw = rng.standard_normal(value.size)
        else:
            draw = next_draw(self, value.size)
        return value + self.standard_deviation * draw
