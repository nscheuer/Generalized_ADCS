from GenADCS.backends.shared.earth_constants import (
    EARTH_EQUATORIAL_RADIUS_M,
    EARTH_MU_M3_S2,
)

from .planetary_body import PlanetaryBody


class Earth(PlanetaryBody):
    """Earth with TT-compatible GM (m³/s²) and the WGS 84 equatorial radius (m)."""

    def __init__(self) -> None:
        # GM: the TT-compatible value, 3.986004415e14 m^3/s^2 (IERS Conventions
        # (2010), sec. 1.2 and 6.1), which is also the GM of the EGM2008 zonal
        # coefficients, so the central and zonal terms use one value.
        # Radius: the WGS 84 semi-major axis, for altitude, eclipse and limb
        # geometry. The zonal coefficients carry their own reference radius.
        super().__init__("Earth", EARTH_MU_M3_S2, EARTH_EQUATORIAL_RADIUS_M)
