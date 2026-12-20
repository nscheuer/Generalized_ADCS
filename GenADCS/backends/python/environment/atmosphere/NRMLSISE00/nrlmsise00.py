"""NRLMSISE-00 density from an inertial position and Julian date.

Positions are metres, Julian dates are UTC, and density is kg/m³. The model
uses default F10.7 = F10.7A = 150 sfu and Ap = 4 when indices are omitted.
:class:`NRLMSISE00` can instead pin indices or look them up by date in a
recorded :class:`~GenADCS.backends.python.environment.atmosphere.space_weather.SpaceWeather`
table. The numerical model and coefficient tables are implemented in Numba
modules.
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
from ..space_weather.space_weather import SpaceWeather, space_weather_indices
from ._nrlmsise00_core import msis_gtd7


@njit(cache=True, nogil=True)
def _checked_density(density: float) -> float:
    if not np.isfinite(density) or density < 0.0:
        raise ValueError("NRLMSISE-00 returned a negative or nonfinite density")
    return density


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
    ap_array: NDArray[np.float64] | None = None,
) -> float:
    r"""NRLMSISE-00 atmospheric mass density at a geodetic location and UTC time.

    A seven-value ``ap_array`` enables the reference storm-time mode.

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
    :param ap_array: Optional 7-element geomagnetic Ap history array.
    :type ap_array: NDArray[np.float64] | None

    :return: Atmospheric mass density [kg/m³].
    :rtype: float

    """
    local_solar_time = (seconds_utc / 3600.0 + longitude_deg / 15.0) % 24.0
    if ap_array is None:
        ap_history = np.full(7, -1.0)
    else:
        if len(ap_array) != 7:
            raise ValueError("ap_array must contain seven Ap values")
        # Checked before the mode selection: a NaN first entry would select daily Ap.
        if not np.all(np.isfinite(ap_array)):
            raise ValueError("ap_array must contain finite values")
        ap_history = ap_array
    density = msis_gtd7(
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
    return _checked_density(density)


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
        # Checked before the mode selection: a NaN first entry would select daily Ap.
        if not np.all(np.isfinite(ap_array)):
            raise ValueError("ap_array must contain finite values")
        ap_history = ap_array
    density = msis_gtd7(
        doy, sec, alt_km, lat, lon, lst, f107a, f107, ap, ap_history, effective_density
    ).d[5]
    return _checked_density(density)


class NRLMSISE00(AtmosphericModel):
    """Full NRLMSISE-00 neutral-atmosphere density and co-rotation velocity.

    With no arguments the model uses F10.7 = F10.7A = 150 sfu and Ap = 4.
    Pass ``space_weather`` to look the indices up by date in a recorded
    table, and ``f107``, ``f107a`` or ``ap`` to pin single indices. Each
    index is the pinned value if given, else the recorded value for the UTC
    day, else :attr:`FALLBACK_F107`, :attr:`FALLBACK_F107A` or
    :attr:`FALLBACK_AP`. :meth:`density` and simulations warn when they leave
    the record or use a day whose F10.7 was not observed.
    :meth:`density_geodetic` takes explicit indices (default 150/150/4) and
    ignores this model's settings, because a day of year does not fix a date.

    Source: J. M. Picone et al., J. Geophys. Res. 107(A12), 1468 (2002),
    doi:10.1029/2002JA009430.
    """

    #: F10.7 [sfu] used when ``f107`` is not pinned and no record covers the
    #: date. With :attr:`FALLBACK_F107A` and :attr:`FALLBACK_AP` this is the
    #: NRLMSISE-00 reference case: moderate solar and quiet geomagnetic
    #: activity.
    FALLBACK_F107: float = 150.0
    #: 81-day mean F10.7 [sfu] used when ``f107a`` is neither pinned nor recorded.
    FALLBACK_F107A: float = 150.0
    #: Daily Ap used when ``ap`` is neither pinned nor recorded.
    FALLBACK_AP: float = 4.0

    density_geodetic = staticmethod(nrlmsise00_density_geodetic)

    def __init__(
        self,
        *,
        f107: float | None = None,
        f107a: float | None = None,
        ap: float | None = None,
        space_weather: SpaceWeather | None = None,
    ) -> None:
        r"""Choose how the solar and geomagnetic indices are found.

        :param f107: Pinned previous-day F10.7 [sfu].
        :type f107: float | None
        :param f107a: Pinned 81-day mean F10.7 [sfu].
        :type f107a: float | None
        :param ap: Pinned daily Ap.
        :type ap: float | None
        :param space_weather: Recorded daily indices.
        :type space_weather: SpaceWeather | None
        :raises TypeError: If ``space_weather`` is not a ``SpaceWeather``.
        :raises ValueError: If a pinned index is not finite.
        """
        if space_weather is not None and not isinstance(space_weather, SpaceWeather):
            raise TypeError("space_weather must be a SpaceWeather")
        for name, value in (("f107", f107), ("f107a", f107a), ("ap", ap)):
            if value is not None and not np.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        self.f107 = None if f107 is None else float(f107)
        self.f107a = None if f107a is None else float(f107a)
        self.ap = None if ap is None else float(ap)
        self.space_weather = space_weather

    def indices(self, epoch_jd: float) -> tuple[float, float, float]:
        r"""F10.7, F10.7A and daily Ap used at a UTC epoch.

        :param epoch_jd: UTC Julian date.
        :type epoch_jd: float
        :return: ``(f107, f107a, ap)``.
        :rtype: tuple[float, float, float]
        """
        from GenADCS.backends.shared.space_weather import space_weather_runtime

        arrays = space_weather_runtime(self)
        return space_weather_indices(
            float(epoch_jd),
            arrays["sw_start_jd"],
            arrays["sw_f107"],
            arrays["sw_f107a"],
            arrays["sw_ap"],
            arrays["sw_pinned"],
            arrays["sw_fallback"],
        )

    def density(
        self,
        position_inertial_m: NDArray[np.float64],
        epoch_jd: float,
        f107: float | None = None,
        f107a: float | None = None,
        ap: float | None = None,
        effective_density: bool = True,
        ap_array: NDArray[np.float64] | None = None,
    ) -> float:
        r"""NRLMSISE-00 mass density [kg/m³] with this model's indices.

        Explicit ``f107``, ``f107a`` or ``ap`` arguments override the
        configured value for this call only. Like 0.2.2, it warns when an
        unpinned index falls outside the record (fallback values) or on a
        day whose F10.7 was interpolated or predicted.

        :param position_inertial_m: Inertial position vector in ECI coordinates [m].
        :type position_inertial_m: NDArray[np.float64]
        :param epoch_jd: UTC Julian date.
        :type epoch_jd: float
        :param f107: Optional previous-day F10.7 [sfu].
        :type f107: float | None
        :param f107a: Optional 81-day mean F10.7 [sfu].
        :type f107a: float | None
        :param ap: Optional daily Ap.
        :type ap: float | None
        :param effective_density: Include anomalous oxygen if True.
        :type effective_density: bool
        :param ap_array: Optional 7-element geomagnetic Ap history array.
        :type ap_array: NDArray[np.float64] | None
        :return: Atmospheric mass density [kg/m³].
        :rtype: float
        """
        configured = self.indices(epoch_jd)
        if self.space_weather is not None:
            from GenADCS.backends.shared.space_weather import warn_space_weather_use

            pins = tuple(
                own if given is None else given
                for own, given in zip((self.f107, self.f107a, self.ap), (f107, f107a, ap))
            )
            warn_space_weather_use(self, epoch_jd, epoch_jd, pins)
        return nrlmsise00_density(
            np.asarray(position_inertial_m, dtype=np.float64),
            float(epoch_jd),
            configured[0] if f107 is None else float(f107),
            configured[1] if f107a is None else float(f107a),
            configured[2] if ap is None else float(ap),
            effective_density,
            None if ap_array is None else np.asarray(ap_array, dtype=np.float64),
        )

    def __repr__(self) -> str:
        return (
            f"NRLMSISE00(f107={self.f107}, f107a={self.f107a}, ap={self.ap}, "
            f"space_weather={self.space_weather!r})"
        )


NRMLSISE = NRLMSISE00
