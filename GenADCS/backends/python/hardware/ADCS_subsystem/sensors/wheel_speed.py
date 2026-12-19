"""Wheel electronics on the ADCS clock, independent of the motor's enable mask."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.random.philox import standard_normals

# Reserve separate counter ranges for wheel readout and bias. Neither depends
# on the number of other sensors or on which fields the user records.
_SPEED_STREAM = 0x20000000
_WALK_STREAM = 0xA0000000

# Columns packed by shared.wheel_speed.speed_config. Integer globals are
# constants in the compiled sampler.
_INERTIA, _ENABLED, _INITIAL, _DRIFT, _DIFFUSION, _NOISE, _RESOLUTION, _SCALE, _LOWER, _UPPER = (
    range(10)
)


class WheelTelemetry(NamedTuple):
    """One encoder sample per rotor, shared by all onboard consumers."""

    config: np.ndarray
    bias: np.ndarray
    speed: np.ndarray
    controller_inertia: np.ndarray
    momentum: np.ndarray


def prepare_wheel_telemetry(satellite: Any, model_satellite: Any) -> WheelTelemetry:
    config = getattr(satellite, "_wheel_speed_config", None)
    if config is None:
        config = np.empty((0, 10))
        inertia = np.empty(0)
    else:
        model = satellite if model_satellite is None else model_satellite
        inertia = np.array([w.rotational_inertia for w in model.adcs.reaction_wheels])
        if inertia.size != len(config):
            raise ValueError("wheel telemetry requires one model rotor per physical wheel")
    # OBC transitions run before the first sample.
    return WheelTelemetry(
        config,
        config[:, _INITIAL].copy(),
        np.full(len(config), np.nan),
        inertia,
        np.full(len(config), np.nan),
    )


@njit(cache=True, nogil=True)
def _advance_bias(
    config: np.ndarray, bias: np.ndarray, seed: int | np.uint64, tick: int, dt: float
) -> None:
    if tick == 0:
        return
    for i in range(bias.size):
        row = config[i]
        value = bias[i] + row[_DRIFT] * dt
        if row[_DIFFUSION] != 0.0:
            value += (
                row[_DIFFUSION]
                * math.sqrt(dt)
                * standard_normals(seed, tick, _WALK_STREAM + i, 1)[0]
            )
        bias[i] = min(max(value, row[_LOWER]), row[_UPPER])


@njit(cache=True, nogil=True)
def _read_speed(
    row: np.ndarray, momentum: float, bias: float, seed: int | np.uint64, tick: int, i: int
) -> float:
    if not row[_ENABLED]:
        return np.nan
    reading = (1.0 + row[_SCALE]) * (momentum / row[_INERTIA]) + bias
    if row[_NOISE] != 0.0:
        reading += row[_NOISE] * standard_normals(seed, tick, _SPEED_STREAM + i, 1)[0]
    if row[_RESOLUTION] > 0.0:
        # Round half counts away from zero on every backend.
        counts = abs(reading) / row[_RESOLUTION]
        if counts < 2.0**52:
            whole = math.floor(counts)
            reading = math.copysign(
                (whole + int(counts - whole >= 0.5)) * row[_RESOLUTION], reading
            )
    if not math.isfinite(reading):
        raise ValueError("non-finite wheel speed reading")
    return reading


@njit(cache=True, nogil=True)
def sample_wheel_speeds(
    telemetry: WheelTelemetry, state: np.ndarray, seed: int | np.uint64, tick: int, dt: float
) -> None:
    """Sample relative shaft speed once, then apply the controller's calibration."""
    config, bias, speed, inertia, momentum = telemetry
    if not speed.size:
        return
    _advance_bias(config, bias, seed, tick, dt)
    for i in range(speed.size):
        speed[i] = _read_speed(config[i], state[13 + i], bias[i], seed, tick, i)
        momentum[i] = inertia[i] * speed[i]


@njit(cache=True, nogil=True)
def recorded_speeds(
    config: np.ndarray, ticks: np.ndarray, vectors: np.ndarray, seed: int | np.uint64, dt: float
) -> np.ndarray:
    """Rebuild optional readings from saved rotor states and tick-keyed errors.

    Bias advances at every intervening sample, including unrecorded samples.
    No extra per-tick history is needed in a long propagation.
    """
    bias = config[:, _INITIAL].copy()
    result = np.full((ticks.size, bias.size), np.nan)
    last = 0
    for row in range(ticks.size):
        tick = ticks[row]
        if tick < 0:
            continue
        for k in range(last + 1, tick + 1):
            _advance_bias(config, bias, seed, k, dt)
        last = tick
        for i in range(bias.size):
            result[row, i] = _read_speed(config[i], vectors[row, 13 + i], bias[i], seed, tick, i)
    return result
