"""Separate the sensor clock from storage for requested result rows."""

import math

import numpy as np
from numba import njit


def history_stride(sensor_every: int, output_every: int) -> int:
    """Number of sensor ticks between intersections with the output grid."""
    return output_every // math.gcd(sensor_every, output_every)


def history_rows(full_steps: int, sensor_every: int, stride: int) -> int:
    """Include t=0 and two rolling rows only when ticks can be discarded."""
    if not sensor_every:
        return 1
    # A missing-reading counter needs both the previous and the current tick.
    return 1 + full_steps // sensor_every // stride + (2 if stride > 1 else 0)


@njit(cache=True, inline="always")
def history_index(tick: int, stride: int, rows: int) -> int:
    """Keep intersections in order, alternating scratch rows for other ticks."""
    if stride == 1:
        return tick
    if tick % stride == 0:
        return tick // stride
    return rows - 1 - tick % 2


@njit(cache=True, inline="always")
def prepare_history_row(
    tick: int, stride: int, clean: np.ndarray, reading: np.ndarray, estimates: np.ndarray
) -> int:
    """Clear recycled rows before disabled sensors or inactive filters skip writes."""
    row = history_index(tick, stride, clean.shape[0])
    if stride > 1 and row >= clean.shape[0] - 2:
        clean[row, :] = np.nan
        reading[row, :] = np.nan
        estimates[row, :] = np.nan
    return row
