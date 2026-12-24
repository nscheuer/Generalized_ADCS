"""Normalized sensor field-of-view descriptors for 3-D visualization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)

__all__ = ["SensorFOV", "sensor_fov"]


@dataclass(frozen=True, eq=False)
class SensorFOV:
    """Field of view of a directional sensor in body coordinates."""

    boresight_body: np.ndarray
    fov_half_rad: float
    fov_half_y_rad: Optional[float] = None
    assumed: bool = False
    bidirectional: bool = False
    exclusion: bool = False

    def __eq__(self, other: object) -> bool:
        # See AttitudeState: array fields need np.array_equal for a bool result.
        if not isinstance(other, SensorFOV):
            return NotImplemented
        return (
            np.array_equal(np.asarray(self.boresight_body), np.asarray(other.boresight_body))
            and self.fov_half_rad == other.fov_half_rad
            and self.fov_half_y_rad == other.fov_half_y_rad
            and self.assumed == other.assumed
            and self.bidirectional == other.bidirectional
            and self.exclusion == other.exclusion
        )

    __hash__ = None  # type: ignore[assignment]


def _sensor_to_body_dcm(sensor: Any) -> np.ndarray:
    q = np.asarray(getattr(sensor, "orientation", (1.0, 0.0, 0.0, 0.0)), dtype=float)
    norm = float(np.linalg.norm(q))
    if norm > 0.0:
        q = q / norm
    return np.asarray(quaternion_to_dcm(q), dtype=float).T


def sensor_fov(sensor: Any) -> Optional[SensorFOV]:
    """Normalize a GenADCS sensor's field of view to body-frame boresight & half-angles."""
    name = type(sensor).__name__
    R_bs = _sensor_to_body_dcm(sensor)
    if name == "AutonomousStarTracker":
        boresight = R_bs @ np.array([0.0, 0.0, 1.0])
        return SensorFOV(
            boresight_body=boresight,
            fov_half_rad=float(sensor.fov_half_angle),
            exclusion=True,
        )
    if name == "CoarseSunSensor":
        normal = np.asarray(sensor.normal, dtype=float)
        n_norm = float(np.linalg.norm(normal))
        if n_norm > 0.0:
            normal = normal / n_norm
        boresight = R_bs @ normal
        return SensorFOV(
            boresight_body=boresight,
            fov_half_rad=float(sensor.fov_half_angle),
        )
    if name in ("FineSunSensor", "FineEarthSensor"):
        boresight = R_bs @ np.array([0.0, 0.0, 1.0])
        fov = np.asarray(sensor.fov_half_angles, dtype=float)
        return SensorFOV(
            boresight_body=boresight,
            fov_half_rad=float(fov[0]),
            fov_half_y_rad=float(fov[1]),
        )
    return None
