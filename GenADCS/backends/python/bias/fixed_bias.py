from dataclasses import dataclass

from .bias import Bias


@dataclass(slots=True)
class FixedBias(Bias):
    r"""Constant additive sensor bias model.

    Pass it as the ``bias`` of a sensor; a scalar value is repeated on every axis.

    :param value: Constant scalar bias value.
    :type value: float

    """

    value: float

    def __post_init__(self) -> None:
        Bias.__init__(self, self.value)
