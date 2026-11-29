from dataclasses import dataclass

from .noise import Noise


@dataclass(slots=True)
class GaussMarkovNoise(Noise):
    r"""First-order Gauss-Markov exponentially correlated noise configuration.

    :param standard_deviation: Steady-state standard deviation :math:`\sigma`.
    :type standard_deviation: float
    :param correlation_time: Correlation time constant :math:`\tau` in seconds.
    :type correlation_time: float

    """

    standard_deviation: float
    correlation_time: float
