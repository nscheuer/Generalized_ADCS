"""World Magnetic Model 2025 (WMM2025), valid 2025-01-01 to 2029-12-31."""

from functools import lru_cache
from os import PathLike
from pathlib import Path

import numpy as np
from numba import njit

from ....helpers.math.time.conversions import calendar_to_jd
from .._spherical_harmonics import schmidt_table
from ..magnetic_field_model import MagneticFieldModel, _check_field_inputs, _field_kernel
from ..magnetic_field_model import field_and_rate_kernel

_KERNEL_DIR = (
    Path(__file__).resolve().parents[5]
    / "kernels/environment/magnetic_field_model/wmm"
)


@lru_cache(maxsize=4)
def read_cof(path: str | PathLike[str]) -> tuple[float, np.ndarray, np.ndarray]:
    """Read a NOAA WMM2025 ``.COF`` file and fold in Schmidt factors.

    Returns the model epoch [decimal year] and ``g``/``h`` of shape
    ``(2, 13, 13)``: index 0 is the main field [nT], index 1 the annual
    secular variation [nT/yr].
    """
    with open(path, encoding="ascii") as source:
        header = source.readline().split()
        if len(header) < 2 or header[1] != "WMM-2025":
            raise ValueError(f"{path} is not a WMM-2025 coefficient file")
        epoch = float(header[0])
        g = np.zeros((2, 13, 13))
        h = np.zeros_like(g)
        seen: set[tuple[int, int]] = set()
        for line in source:
            values = line.split()
            if not values or values[0].startswith("999"):
                break
            if len(values) < 6:
                raise ValueError(f"Malformed WMM coefficient row in {path}")
            n, m = int(values[0]), int(values[1])
            if n < 1 or n > 12 or m < 0 or m > n or (n, m) in seen:
                raise ValueError(f"Invalid WMM coefficient in {path}")
            seen.add((n, m))
            g[0, n, m], h[0, n, m], g[1, n, m], h[1, n, m] = map(float, values[2:6])
    if epoch != 2025.0 or len(seen) != 90:
        raise ValueError(f"Incomplete WMM-2025 coefficient file: {path}")
    scale = schmidt_table(12)
    return epoch, np.ascontiguousarray(g * scale), np.ascontiguousarray(h * scale)


@njit(cache=True, nogil=True)
def _decimal_year_and_length(epoch_jd: float) -> tuple[float, float]:
    """Decimal year and the length [days] of the calendar year it falls in."""
    year = int(np.floor(2000.0 + (epoch_jd - 2451544.5) / 365.25))
    start = calendar_to_jd(year, 1, 1)
    if epoch_jd < start:
        year -= 1
        start = calendar_to_jd(year, 1, 1)
    end = calendar_to_jd(year + 1, 1, 1)
    if epoch_jd >= end:
        year += 1
        start = end
        end = calendar_to_jd(year + 1, 1, 1)
    return year + (epoch_jd - start) / (end - start), end - start


@njit(cache=True, nogil=True)
def decimal_year(epoch_jd: float) -> float:
    """UTC Julian date to calendar year plus elapsed fraction of that year."""
    return _decimal_year_and_length(epoch_jd)[0]


@njit(cache=True, nogil=True)
def wmm_field_inertial_tesla(
    position_inertial_m: np.ndarray,
    epoch_jd: float,
    epoch: float,
    g: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """Compiled scalar GCRF field [T]; coefficients are loaded by WMM."""
    dt = decimal_year(epoch_jd) - epoch
    if dt < 0.0 or dt >= 5.0:
        raise ValueError("WMM2025 is valid from 2025-01-01 through 2029-12-31")
    return _field_kernel(
        position_inertial_m, epoch_jd, g[0] + dt * g[1], h[0] + dt * h[1], 12
    )


@njit(cache=True, nogil=True)
def wmm_field_and_rate_inertial_tesla(
    position_inertial_m: np.ndarray,
    velocity_inertial_m_s: np.ndarray,
    epoch_jd: float,
    epoch: float,
    g: np.ndarray,
    h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compiled GCRF field [T] and its time derivative [T/s].

    The secular variation is per decimal year, so its rate per second
    divides by the length of the current calendar year.
    """
    year, length_days = _decimal_year_and_length(epoch_jd)
    dt = year - epoch
    if dt < 0.0 or dt >= 5.0:
        raise ValueError("WMM2025 is valid from 2025-01-01 through 2029-12-31")
    per_second = 1.0 / (length_days * 86400.0)
    return field_and_rate_kernel(
        position_inertial_m,
        velocity_inertial_m_s,
        epoch_jd,
        g[0] + dt * g[1],
        h[0] + dt * h[1],
        g[1] * per_second,
        h[1] * per_second,
        12,
    )


class WMM(MagneticFieldModel):
    """NOAA WMM2025 using bundled coefficients and UTC Julian date input."""

    def __init__(self) -> None:
        epoch, self._g, self._h = read_cof(str(_KERNEL_DIR / "WMM2025.COF"))
        self._epochs = np.array([epoch])

    def field_inertial_tesla(
        self, position_inertial_m: np.ndarray, epoch_jd: float
    ) -> np.ndarray:
        position = np.asarray(position_inertial_m, dtype=np.float64)
        _check_field_inputs(position, float(epoch_jd))
        return wmm_field_inertial_tesla(
            position,
            float(epoch_jd),
            self._epochs[0],
            self._g,
            self._h,
        )

    def field_and_rate_inertial_tesla(
        self,
        position_inertial_m: np.ndarray,
        velocity_inertial_m_s: np.ndarray,
        epoch_jd: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        position = np.asarray(position_inertial_m, dtype=np.float64)
        velocity = np.asarray(velocity_inertial_m_s, dtype=np.float64)
        _check_field_inputs(position, float(epoch_jd))
        _check_field_inputs(velocity, float(epoch_jd))
        return wmm_field_and_rate_inertial_tesla(
            position,
            velocity,
            float(epoch_jd),
            self._epochs[0],
            self._g,
            self._h,
        )
