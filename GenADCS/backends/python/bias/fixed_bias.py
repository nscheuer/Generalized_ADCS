from dataclasses import dataclass

from .bias import Bias


@dataclass(slots=True)
class FixedBias(Bias):
    r"""Constant additive sensor bias model.

    :param value: Constant scalar bias value.
    :type value: float

    """

    value: float
