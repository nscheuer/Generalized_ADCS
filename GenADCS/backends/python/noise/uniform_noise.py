from dataclasses import dataclass

import numpy as np

from .noise import Noise


@dataclass(slots=True)
class UniformNoise(Noise):
    r"""Additive uniform noise configuration on a closed interval :math:`[a, b]`.

    :param lower: Lower bound :math:`a`.
    :type lower: float
    :param upper: Upper bound :math:`b`.
    :type upper: float
    :raises ValueError: If a bound is not finite or ``lower > upper``.

    """

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.lower) and np.isfinite(self.upper)):
            raise ValueError("uniform noise bounds must be finite")
        if self.lower > self.upper:
            raise ValueError("lower must be less than or equal to upper")
