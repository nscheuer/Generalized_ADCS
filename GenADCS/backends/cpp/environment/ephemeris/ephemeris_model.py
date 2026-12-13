"""Python names backed by the native C++ ephemeris kernels."""
from .._environment import (
    BODY_EARTH, BODY_MOON, BODY_SUN, DE421, SUN_RADIUS_M, eclipse_state,
    ephemeris_position, ephemeris_velocity,
)

EphemerisModel = DE421

__all__ = [
    "BODY_EARTH", "BODY_MOON", "BODY_SUN", "EphemerisModel", "SUN_RADIUS_M",
    "eclipse_state", "ephemeris_position", "ephemeris_velocity",
]
