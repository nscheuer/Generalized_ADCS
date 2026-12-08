"""Turn 0.2.2 single-axis channel lists into 3.0 three-axis sensors."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.bias import Bias

from .._common import IDENTITY_QUATERNION, per_sensor, triad_mountings


def build_triads(
    sensor_type: type,
    axes: ArrayLike,
    saturation_value: float,
    std_noise: ArrayLike,
    bias: ArrayLike = 0.0,
    std_bias: ArrayLike = 0.0,
    bounds: tuple[ArrayLike, ArrayLike] = (-np.inf, np.inf),
    *,
    bias_override: Any = None,
    noise_override: Any = None,
    estimate_bias: bool = False,
) -> list[Any]:
    """One three-axis sensor per triad of ``axes`` rows.

    ``std_noise``, ``bias``, ``std_bias`` and ``bounds`` are per channel (one
    entry per row of ``axes``, or a scalar), as 0.2.2 set them per channel.
    Each sensor gets noise covariance ``diag(std_noise**2)`` and a
    :class:`Bias` over its three channels. ``bias_override`` and
    ``noise_override`` hold one entry per sensor (a ``Bias`` or 3-vector, and
    a 3x3 covariance).
    """
    mountings = triad_mountings(axes)
    count = len(mountings)
    n = 3 * count
    std_noise, bias, std_bias, lower, upper = (
        np.broadcast_to(np.asarray(value, dtype=float), (n,))
        for value in (std_noise, bias, std_bias, bounds[0], bounds[1])
    )
    biases = per_sensor(bias_override, count, "bias")
    noises = per_sensor(noise_override, count, "noise")
    sensors = []
    for i, mounting in enumerate(mountings):
        part = slice(3 * i, 3 * i + 3)
        sensor_bias = (
            Bias(bias[part].copy(), std_bias[part].copy(), (lower[part].copy(), upper[part].copy()))
            if biases is None
            else _bias(biases[i])
        )
        noise = (
            np.diag(std_noise[part] ** 2) if noises is None else np.asarray(noises[i], dtype=float)
        )
        sensors.append(
            sensor_type(
                np.zeros(3),
                mounting,
                IDENTITY_QUATERNION.copy(),
                saturation_value,
                noise,
                sensor_bias,
                estimate_bias,
            )
        )
    return sensors


def _bias(value: Any) -> Any:
    return value if isinstance(value, Bias) else np.asarray(value, dtype=float)
