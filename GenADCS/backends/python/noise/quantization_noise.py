from dataclasses import dataclass

import numpy as np

from .noise import Noise


@dataclass(slots=True)
class QuantizationNoise(Noise):
    r"""Bounded-step quantization noise configuration.

    :param step_size: Quantization step size :math:`\Delta`.
    :type step_size: float
    :raises ValueError: If ``step_size`` is negative or not finite.

    """

    step_size: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.step_size) or self.step_size < 0.0:
            raise ValueError("step_size must be finite and non-negative")
