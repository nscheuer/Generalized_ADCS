from dataclasses import dataclass

from .bias import Bias


@dataclass(slots=True)
class RandomWalkBias(Bias):
    r"""Additive random-walk sensor bias model.

    Pass it as the ``bias`` of a sensor; scalars are repeated on every axis.

    :param standard_deviation: Random-walk diffusion rate per :math:`\sqrt{\text{s}}`.
    :type standard_deviation: float
    :param initial_value: Initial scalar bias value (default ``0.0``).
    :type initial_value: float

    """

    standard_deviation: float
    initial_value: float = 0.0

    def __post_init__(self) -> None:
        Bias.__init__(self, self.initial_value, self.standard_deviation)
