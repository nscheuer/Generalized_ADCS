"""Earth parameters shared by orbit setup and propagation.

The values are generated from tools/runtime_spec.json, the single source for all
three backends: EARTH_MU_M3_S2 is the TT-compatible EGM2008 GM (IERS Conventions
(2010), section 6.1), EARTH_GRAVITY_RADIUS_M the EGM2008 reference radius that
scales the zonal coefficients, and EARTH_EQUATORIAL_RADIUS_M the WGS 84
semi-major axis for geometry and altitude.
"""

from ._runtime_spec import (
    EARTH_EQUATORIAL_RADIUS_M,
    EARTH_GRAVITY_RADIUS_M,
    EARTH_MU_M3_S2,
    EARTH_ROTATION_RATE_RAD_S,
    WGS84_INVERSE_FLATTENING,
)

__all__ = [
    "EARTH_EQUATORIAL_RADIUS_M",
    "EARTH_GRAVITY_RADIUS_M",
    "EARTH_MU_M3_S2",
    "EARTH_ROTATION_RATE_RAD_S",
    "WGS84_INVERSE_FLATTENING",
]
