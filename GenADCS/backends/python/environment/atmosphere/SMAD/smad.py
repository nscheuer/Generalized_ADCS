"""Tabulated SMAD atmosphere with log-linear density interpolation.

The default table holds 25 reference densities from 0 to 1000 km, taken from
*Space Mission Analysis and Design* (J. R. Wertz and W. J. Larson, eds.,
3rd ed., Microcosm Press and Kluwer Academic Publishers, 1999,
ISBN 978-0-7923-5901-2). The values are the ones GenADCS 0.2.2 shipped.

Between nodes the logarithm of density is interpolated linearly in altitude,
so density is exponential with a constant scale height in each interval.
Below the first node the first density is returned. At and above the last
node the density decays with the scale height of the last interval,
``H = (h[-1] - h[-2]) / ln(rho[-2] / rho[-1])``.

Altitude is spherical, ``|r| - 6378.1363 km``. Date and position direction do
not change the density. Positions are metres and density is kg/m³.
"""

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray

from ..atmospheric_model import AtmosphericModel

SMAD_ALTITUDE_KM = np.array(
    [
        0.0, 100.0, 150.0, 175.0, 200.0, 225.0, 250.0, 275.0, 300.0, 325.0,
        350.0, 375.0, 400.0, 450.0, 500.0, 550.0, 600.0, 650.0, 700.0, 750.0,
        800.0, 850.0, 900.0, 950.0, 1000.0,
    ]
)
SMAD_DENSITY_KG_M3 = np.array(
    [
        1.2, 5.69e-7, 2.02e-9, 7.66e-10, 2.90e-10, 1.46e-10, 7.30e-11,
        4.10e-11, 2.30e-11, 1.38e-11, 8.33e-12, 5.24e-12, 3.29e-12,
        1.39e-12, 6.15e-13, 2.84e-13, 1.37e-13, 6.87e-14, 3.63e-14,
        2.02e-14, 1.21e-14, 7.69e-15, 5.24e-15, 3.78e-15, 2.86e-15,
    ]
)
#: Spherical Earth radius used for the SMAD altitude [km] (GenADCS 0.2.2 ``R_e``).
SMAD_EARTH_RADIUS_KM = 6378.1363


@njit(cache=True, nogil=True)
def smad_density_altitude(
    altitude_km: float,
    altitude_table_km: NDArray[np.float64],
    log_density_table: NDArray[np.float64],
) -> float:
    r"""Tabulated density [kg/m³] at an altitude [km].

    :param altitude_km: Altitude above the spherical Earth [km].
    :type altitude_km: float
    :param altitude_table_km: Strictly increasing node altitudes [km].
    :type altitude_table_km: NDArray[np.float64]
    :param log_density_table: Natural logarithm of node densities [ln(kg/m³)].
    :type log_density_table: NDArray[np.float64]

    :return: Atmospheric density [kg/m³].
    :rtype: float

    """
    last = altitude_table_km.shape[0] - 1
    top = altitude_table_km[last]
    if altitude_km >= top:
        scale_height = (top - altitude_table_km[last - 1]) / (
            log_density_table[last - 1] - log_density_table[last]
        )
        return np.exp(log_density_table[last]) * np.exp(
            -(altitude_km - top) / scale_height
        )
    return np.exp(np.interp(altitude_km, altitude_table_km, log_density_table))


@njit(cache=True, nogil=True)
def smad_density_altitudes(
    altitudes_km: NDArray[np.float64],
    altitude_table_km: NDArray[np.float64],
    log_density_table: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""Tabulated density [kg/m³] at each altitude of a 1-D array [km]."""
    result = np.empty(altitudes_km.shape[0])
    for i in range(altitudes_km.shape[0]):
        result[i] = smad_density_altitude(
            altitudes_km[i], altitude_table_km, log_density_table
        )
    return result


@njit(cache=True, nogil=True)
def smad_density(
    position_inertial_m: NDArray[np.float64],
    epoch_jd: float,
    altitude_table_km: NDArray[np.float64],
    log_density_table: NDArray[np.float64],
) -> float:
    r"""Tabulated density [kg/m³] at an ECI position [m]; the epoch is unused.

    :param position_inertial_m: Inertial position vector in ECI coordinates [m].
    :type position_inertial_m: NDArray[np.float64]
    :param epoch_jd: UTC Julian date (ignored, kept for the common interface).
    :type epoch_jd: float
    :param altitude_table_km: Strictly increasing node altitudes [km].
    :type altitude_table_km: NDArray[np.float64]
    :param log_density_table: Natural logarithm of node densities [ln(kg/m³)].
    :type log_density_table: NDArray[np.float64]

    :return: Atmospheric density [kg/m³].
    :rtype: float

    """
    radius_km = (
        np.sqrt(
            position_inertial_m[0] * position_inertial_m[0]
            + position_inertial_m[1] * position_inertial_m[1]
            + position_inertial_m[2] * position_inertial_m[2]
        )
        / 1000.0
    )
    return smad_density_altitude(
        radius_km - SMAD_EARTH_RADIUS_KM, altitude_table_km, log_density_table
    )


class SMADAtmosphere(AtmosphericModel):
    r"""Tabulated SMAD density profile, evaluated from spacecraft position.

    :param altitude_range: Optional node altitudes [km]; defaults to the SMAD table.
    :type altitude_range: ArrayLike | None
    :param rho_range: Optional node densities [kg/m³]; defaults to the SMAD table.
    :type rho_range: ArrayLike | None

    :raises ValueError: If the samples are not finite, positive and strictly
        increasing in altitude, or density does not fall over the last interval.

    """

    def __init__(
        self, altitude_range: ArrayLike | None = None, rho_range: ArrayLike | None = None
    ) -> None:
        self.altitude_range = np.array(
            SMAD_ALTITUDE_KM if altitude_range is None else altitude_range,
            dtype=np.float64,
        )
        self.rho_range = np.array(
            SMAD_DENSITY_KG_M3 if rho_range is None else rho_range, dtype=np.float64
        )
        altitude, rho = self.altitude_range, self.rho_range
        if (
            altitude.ndim != 1
            or rho.shape != altitude.shape
            or altitude.size < 2
            or not np.all(np.isfinite(altitude))
            or not np.all(np.isfinite(rho))
            or np.any(np.diff(altitude) <= 0)
            or np.any(altitude < 0)
            or np.any(rho <= 0)
        ):
            raise ValueError(
                "altitude and density samples must be finite, positive, and strictly ordered"
            )
        if rho[-1] >= rho[-2]:
            raise ValueError(
                "density must decrease over the last altitude interval to extrapolate above it"
            )
        self._log_rho = np.ascontiguousarray(np.log(rho))
        self.altitude_range = np.ascontiguousarray(altitude)

    @property
    def log_density(self) -> NDArray[np.float64]:
        r"""Natural logarithm of the node densities [ln(kg/m³)]."""
        return self._log_rho

    def interpolate(self, altitude_km: ArrayLike) -> float | NDArray[np.float64]:
        r"""Density [kg/m³] at one or more altitudes [km].

        :param altitude_km: Altitude or array of altitudes [km].
        :type altitude_km: ArrayLike

        :return: Density; a float for a scalar input, else an array of the same shape.
        :rtype: float | NDArray[np.float64]

        """
        altitude = np.asarray(altitude_km, dtype=np.float64)
        if altitude.ndim == 0:
            return float(
                smad_density_altitude(float(altitude), self.altitude_range, self._log_rho)
            )
        flat = np.ascontiguousarray(altitude.reshape(-1))
        return smad_density_altitudes(flat, self.altitude_range, self._log_rho).reshape(
            altitude.shape
        )

    def density(
        self, position_inertial_m: ArrayLike, epoch_jd: float | None = None
    ) -> float | NDArray[np.float64]:
        r"""Density [kg/m³] at ECI positions [m]; the epoch is unused.

        :param position_inertial_m: Position ``(3,)`` or positions ``(N, 3)`` in ECI [m].
        :type position_inertial_m: ArrayLike
        :param epoch_jd: UTC Julian date (ignored, kept for the common interface).
        :type epoch_jd: float | None

        :return: Density; a float for one position, else an ``(N,)`` array.
        :rtype: float | NDArray[np.float64]

        """
        del epoch_jd
        position = np.asarray(position_inertial_m, dtype=np.float64)
        if position.ndim not in (1, 2) or position.shape[-1] != 3:
            raise ValueError("position_inertial_m must have shape (3,) or (N, 3)")
        altitude = np.linalg.norm(position, axis=-1) / 1000.0 - SMAD_EARTH_RADIUS_KM
        return self.interpolate(altitude)

    def __repr__(self) -> str:
        return f"SMADAtmosphere(n={self.altitude_range.size})"
