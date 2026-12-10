"""NRLMSISE-00 density from an inertial position and Julian date.

Positions are metres, Julian dates are UTC, and density is kg/m³. The model
uses default F10.7 = F10.7A = 150 sfu and Ap = 4 when indices are omitted.
The numerical model and coefficient tables are implemented in Numba modules.
"""

import numpy as np
from numba import njit
from numpy.typing import NDArray

from GenADCS.backends.python.helpers.math.frames import gcrf_position_to_geodetic
from GenADCS.backends.python.helpers.math.time import (
    day_of_year,
    jd_to_utc_calendar_fields,
    utc_jd_to_tt_jd,
)

from ..atmospheric_model import AtmosphericModel
from ._nrlmsise00_core import msis_gtd7


@njit(cache=True, nogil=True)
def nrlmsise00_density_geodetic(
    day_of_year_utc: int,
    seconds_utc: float,
    altitude_km: float,
    latitude_deg: float,
    longitude_deg: float,
    f107: float = 150.0,
    f107a: float = 150.0,
    ap: float = 4.0,
    effective_density: bool = True,
) -> float:
    r"""NRLMSISE-00 atmospheric mass density at a geodetic location and UTC time.

    :param day_of_year_utc: UTC day of year (1-366).
    :type day_of_year_utc: int
    :param seconds_utc: Seconds of day in UTC [s].
    :type seconds_utc: float
    :param altitude_km: Geodetic altitude [km].
    :type altitude_km: float
    :param latitude_deg: Geodetic latitude [deg].
    :type latitude_deg: float
    :param longitude_deg: Geodetic longitude [deg].
    :type longitude_deg: float
    :param f107: Preceding day's 10.7 cm solar radio flux [sfu].
    :type f107: float
    :param f107a: 81-day centered average F10.7 solar flux [sfu].
    :type f107a: float
    :param ap: Daily geomagnetic Ap index.
    :type ap: float
    :param effective_density: Include anomalous oxygen in drag density (``gtd7d``) if True.
    :type effective_density: bool

    :return: Atmospheric mass density [kg/m³].
    :rtype: float

    """
    local_solar_time = (seconds_utc / 3600.0 + longitude_deg / 15.0) % 24.0
    ap_history = np.full(7, -1.0)
    return msis_gtd7(
        day_of_year_utc,
        seconds_utc,
        altitude_km,
        latitude_deg,
        longitude_deg,
        local_solar_time,
        f107a,
        f107,
        ap,
        ap_history,
        effective_density,
    ).d[5]


@njit(cache=True, nogil=True)
def nrlmsise00_density(
    position_inertial_m: NDArray[np.float64],
    epoch_jd: float,
    f107: float = 150.0,
    f107a: float = 150.0,
    ap: float = 4.0,
    effective_density: bool = True,
    ap_array: NDArray[np.float64] | None = None,
) -> float:
    r"""NRLMSISE-00 mass density [kg/m³] at an ECI position [m].

    ``f107`` is the preceding day's flux; ``f107a`` is the 81-day mean.
    The default includes anomalous oxygen in the drag density (``gtd7d``).
    Set ``effective_density=False`` for ordinary ``gtd7`` mass density.
    A seven-value ``ap_array`` enables the reference storm-time mode.

    :param position_inertial_m: Inertial position vector in ECI coordinates [m].
    :type position_inertial_m: NDArray[np.float64]
    :param epoch_jd: UTC Julian date.
    :type epoch_jd: float
    :param f107: Preceding day's 10.7 cm solar radio flux [sfu].
    :type f107: float
    :param f107a: 81-day centered average F10.7 solar flux [sfu].
    :type f107a: float
    :param ap: Daily geomagnetic Ap index.
    :type ap: float
    :param effective_density: Include anomalous oxygen in drag density if True.
    :type effective_density: bool
    :param ap_array: Optional 7-element geomagnetic Ap history array.
    :type ap_array: NDArray[np.float64] | None

    :return: Atmospheric mass density [kg/m³].
    :rtype: float

    """
    year, month, day, sec = jd_to_utc_calendar_fields(epoch_jd)
    doy = day_of_year(year, month, day)
    # JD input is UTC. DUT1 is unavailable here, so UT1≈UTC for this
    # low-order atmosphere location calculation.
    jd_tt = utc_jd_to_tt_jd(epoch_jd) if epoch_jd >= 2441317.5 else epoch_jd
    lat, lon, alt_km = gcrf_position_to_geodetic(position_inertial_m, epoch_jd, jd_tt)
    lst = (sec / 3600.0 + lon / 15.0) % 24.0
    if ap_array is None:
        ap_history = np.full(7, -1.0)
    else:
        if len(ap_array) != 7:
            raise ValueError("ap_array must contain seven Ap values")
        ap_history = ap_array
    return msis_gtd7(
        doy, sec, alt_km, lat, lon, lst, f107a, f107, ap, ap_history, effective_density
    ).d[5]


class NRLMSISE00(AtmosphericModel):
    """Full NRLMSISE-00 neutral-atmosphere density and co-rotation velocity."""

    density = staticmethod(nrlmsise00_density)
    density_geodetic = staticmethod(nrlmsise00_density_geodetic)


NRMLSISE = NRLMSISE00
