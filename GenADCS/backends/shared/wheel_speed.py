"""Wheel-mounted speed encoders shared by all three simulation backends."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _scalar(value: Any, name: str) -> float:
    """Read a scalar or the one-element vector used by a native bias model."""
    data = np.asarray(value)
    if data.shape not in ((), (1,)) or data.dtype.kind not in "iuf":
        raise ValueError(f"WheelSpeedSensor.{name} must be a real scalar")
    return float(data.item())


@dataclass(slots=True, kw_only=True, eq=False)
class WheelSpeedSensor:
    """An encoder measuring rotor speed relative to its housing, in rad/s.

    Attach to a wheel with ``ReactionWheel(..., speed_sensor=...)``. The
    encoder has its own ``enabled`` flag because a disconnected motor can
    still spin. The sensor is sampled on the spacecraft's ADCS clock.

    ``noise`` is the variance of the independent Gaussian reading error
    in (rad/s)². ``resolution`` is the quantization interval in rad/s, or zero
    for continuous readings. ``bias`` accepts a constant in rad/s or a
    single-axis bias model. For example, ``RandomWalkBias(0.001)`` adds a
    wandering bias with diffusion of 0.001 rad/s per square root second,
    independently of reading noise. Use ``Bias`` to combine random walk,
    drift, bounds and scale-factor error. The simulation copies the
    starting values into separate state for every wheel and run.
    As for a gyroscope, ``bias`` holds the current offset and ``bias_model``
    holds an independent copy of the model parameters. Each wheel gets its
    own encoder copy. Edit ``wheel.speed_sensor`` to change one wheel.
    """

    noise: float = 0.0
    bias: Any = 0.0
    resolution: float = 0.0
    enabled: bool = True
    bias_model: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from GenADCS.backends.python.bias import Bias

        self.noise = _scalar(self.noise, "noise")
        self.resolution = _scalar(self.resolution, "resolution")
        # Canonicalize the native scalar and one-element array representations.
        model = self.bias
        if hasattr(model, "std_bias"):
            lower, upper = model.bounds
            self.bias_model = Bias(
                _scalar(model.bias, "bias"),
                _scalar(model.std_bias, "std_bias"),
                (_scalar(lower, "lower"), _scalar(upper, "upper")),
                drift_rate=_scalar(model.drift_rate, "drift_rate"),
                scale_factor_error=_scalar(model.scale_factor_error, "scale_factor_error"),
            )
        else:
            self.bias_model = Bias(_scalar(model, "bias"))
        self.bias = float(self.bias_model.bias.item())
        _settings(self)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, WheelSpeedSensor) and _settings(self) == _settings(other)


def _settings(sensor: WheelSpeedSensor) -> tuple[float, ...]:
    """Validate again at setup so edits between runs are respected."""
    if type(sensor.enabled) not in (bool, np.bool_):
        raise TypeError("WheelSpeedSensor.enabled must be a boolean")
    for name in ("noise", "resolution"):
        value = _scalar(getattr(sensor, name), name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"WheelSpeedSensor.{name} must be finite and nonnegative")

    model = sensor.bias_model
    initial = _scalar(sensor.bias, "bias")
    drift = _scalar(model.drift_rate, "drift_rate")
    walk = _scalar(model.std_bias, "std_bias")
    scale = _scalar(model.scale_factor_error, "scale_factor_error")
    lower, upper = (_scalar(x, "bounds") for x in model.bounds)
    if not math.isfinite(initial) or not math.isfinite(drift):
        raise ValueError("WheelSpeedSensor bias and drift_rate must be finite")
    if not math.isfinite(walk) or walk < 0:
        raise ValueError("WheelSpeedSensor.std_bias must be finite and nonnegative")
    if not math.isfinite(scale) or scale <= -1:
        raise ValueError("WheelSpeedSensor.scale_factor_error must be finite and greater than -1")
    if not lower <= initial <= upper:
        raise ValueError("WheelSpeedSensor bias must be inside its bounds")
    return (
        float(sensor.enabled),
        initial,
        drift,
        walk,
        math.sqrt(sensor.noise),
        sensor.resolution,
        scale,
        lower,
        upper,
    )


def owned_speed_sensor(sensor: object) -> WheelSpeedSensor | None:
    """Keep per-wheel edits isolated, even if several rotors use the same template."""
    if sensor is None:
        return None
    if type(sensor) is not WheelSpeedSensor:
        raise TypeError("speed_sensor must be a WheelSpeedSensor or None")
    return copy.deepcopy(sensor)


def speed_config(wheels: Sequence[Any]) -> NDArray[np.float64]:
    """Pack rotor inertia, enable, bias, drift, diffusion, noise std, resolution, scale and bounds."""
    rows = np.empty((len(wheels), 10), dtype=np.float64)
    for i, wheel in enumerate(wheels):
        sensor = getattr(wheel, "speed_sensor", None)
        if sensor is None:
            raise ValueError(
                f"ReactionWheel[{i}] needs a WheelSpeedSensor for measured wheel momentum"
            )
        if not isinstance(sensor, WheelSpeedSensor):
            raise TypeError(f"ReactionWheel[{i}].speed_sensor must be a WheelSpeedSensor")
        inertia = float(wheel.rotational_inertia)
        if not math.isfinite(inertia) or inertia <= 0.0:
            raise ValueError(f"ReactionWheel[{i}].rotational_inertia must be finite and positive")
        rows[i] = (inertia, *_settings(sensor))
    return rows
