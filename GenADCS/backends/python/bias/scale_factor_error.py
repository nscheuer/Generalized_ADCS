from dataclasses import dataclass

from .bias import Bias


@dataclass(slots=True)
class ScaleFactorError(Bias):
    r"""Fractional gain error of a sensor.

    A sensor that owns this model reads ``(1 + fraction)`` times the ideal
    value. Pass it as the ``bias`` of a sensor; a scalar is repeated on every axis.

    :param fraction: Fractional scale-factor error (``0.01`` is a 1 % gain error).
    :type fraction: float

    """

    fraction: float

    def __post_init__(self) -> None:
        Bias.__init__(self, scale_factor_error=self.fraction)
