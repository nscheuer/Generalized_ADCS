from dataclasses import dataclass

from .noise import Noise


@dataclass(slots=True)
class FlickerNoise(Noise):
    r"""1/f flicker (pink) noise configuration.

    :param amplitude: Characteristic flicker noise amplitude.
    :type amplitude: float

    """

    amplitude: float
