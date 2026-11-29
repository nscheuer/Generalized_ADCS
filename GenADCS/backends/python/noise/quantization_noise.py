from dataclasses import dataclass

from .noise import Noise


@dataclass(slots=True)
class QuantizationNoise(Noise):
    r"""Bounded-step quantization noise configuration.

    :param step_size: Quantization step size :math:`\Delta`.
    :type step_size: float

    """

    step_size: float
