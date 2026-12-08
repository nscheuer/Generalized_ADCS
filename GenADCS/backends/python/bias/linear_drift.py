from dataclasses import dataclass

from .bias import Bias


@dataclass(slots=True)
class LinearDrift(Bias):
    r"""Additive sensor bias that grows linearly with time.

    After an elapsed time :math:`t` the bias is ``initial_value + rate * t``.
    Pass it as the ``bias`` of a sensor; scalars are repeated on every axis.

    :param rate: Drift rate in sensor output units per second.
    :type rate: float
    :param initial_value: Initial scalar bias value (default ``0.0``).
    :type initial_value: float

    """

    rate: float
    initial_value: float = 0.0

    def __post_init__(self) -> None:
        Bias.__init__(self, self.initial_value, drift_rate=self.rate)
