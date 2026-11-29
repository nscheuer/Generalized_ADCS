from dataclasses import dataclass

from .noise import Noise


@dataclass(slots=True)
class UniformNoise(Noise):
    r"""Additive uniform noise configuration on a closed interval :math:`[a, b]`.

    :param lower: Lower bound :math:`a`.
    :type lower: float
    :param upper: Upper bound :math:`b`.
    :type upper: float

    """

    lower: float
    upper: float
