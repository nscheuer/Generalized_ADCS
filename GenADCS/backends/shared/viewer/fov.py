"""Normalized sensor field-of-view descriptors for 3-D visualization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)

__all__ = ["SensorFOV", "sensor_fov"]


@dataclass(frozen=True)
class SensorFOV:
    """Field of view of a directional sensor in body coordinates."""

    boresight_body: np.ndarray
    fov_half_rad: float
    fov_half_y_rad: Optional[float] = None
    assumed: bool = False
    bidirectional: bool = False
    exclusion: bool = False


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
    if name == "CoarseSunSensorPair":
        # Two opposed photodiodes along ``axis``: each sees a hemisphere, so
        # the pair covers the whole sky (+axis lit side, -axis back side).
        axis = np.asarray(sensor.axis, dtype=float)
        a_norm = float(np.linalg.norm(axis))
        if a_norm > 0.0:
            axis = axis / a_norm
        return SensorFOV(
            boresight_body=R_bs @ axis,
            fov_half_rad=float(np.pi / 2.0),
            bidirectional=True,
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
