from dataclasses import dataclass

from .noise import Noise


@dataclass(slots=True)
class GaussianWhiteNoise(Noise):
    r"""Independent zero-mean Gaussian white noise configuration.

    :param standard_deviation: Standard deviation :math:`\sigma` of each independent component.
    :type standard_deviation: float

    """

    standard_deviation: float
