"""Differential solar and lunar gravity using an Earth-centered ephemeris."""

import numpy as np
from numba import njit

from GenADCS.backends.python.environment.ephemeris import (
    BODY_MOON,
    BODY_SUN,
    EphemerisModel,
    ephemeris_position,
)
from GenADCS.backends.python.hardware.satellite_geometry import SatelliteGeometry
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd

# Sun: the DE405 value (header constants GMS and AU). Moon: the DE421 value,
# 4902.800076 km^3/s^2 (Folkner, Williams and Boggs, "The Planetary and Lunar
# Ephemeris DE 421," IPN Progress Report 42-178, 2009, Table 1). DE421 is the
# ephemeris these are used with; its solar GM is 1.7e-10 larger.
SUN_MU_M3_S2 = 1.32712440018e20
MOON_MU_M3_S2 = 4.902800076e12
KM_TO_M = 1000.0


@njit(cache=True, nogil=True)
def lunisolar_acceleration(
    position_i: np.ndarray,
    sun_position_i: np.ndarray,
    moon_position_i: np.ndarray,
    sun_mu: float,
    moon_mu: float,
) -> np.ndarray:
    r"""Return third-body acceleration [m/s^2] in inertial axes.

    Positions are Earth-centered inertial metres. The indirect term accounts
    for acceleration of the Earth-centered origin by each third body.

    :param position_i: Spacecraft inertial position [m].
    :type position_i: np.ndarray
    :param sun_position_i: Sun inertial position [m].
    :type sun_position_i: np.ndarray
    :param moon_position_i: Moon inertial position [m].
    :type moon_position_i: np.ndarray
    :param sun_mu: Solar gravitational parameter [m^3/s^2].
    :type sun_mu: float
    :param moon_mu: Lunar gravitational parameter [m^3/s^2].
    :type moon_mu: float

    :return: Combined third-body acceleration in inertial coordinates [m/s^2].
    :rtype: np.ndarray
    """
    acceleration = np.zeros(3, dtype=np.float64)
    for body_position, mu in ((sun_position_i, sun_mu), (moon_position_i, moon_mu)):
        relative = body_position - position_i
        body_distance = np.sqrt(np.dot(body_position, body_position))
        relative_distance = np.sqrt(np.dot(relative, relative))
        if body_distance == 0.0 or relative_distance == 0.0:
            raise ValueError("third-body distance must be nonzero")
        acceleration += mu * (
            relative / relative_distance**3 - body_position / body_distance**3
        )
    return acceleration


@njit(cache=True, nogil=True)
def _lunisolar_force_from_ephemeris(
    position_i: np.ndarray,
    epoch_utc_jd: float,
    segments: np.ndarray,
    times: np.ndarray,
    data: np.ndarray,
    mass: float,
) -> np.ndarray:
    epoch_tdb = utc_jd_to_tdb_jd(epoch_utc_jd)
    sun_i = KM_TO_M * ephemeris_position(BODY_SUN, epoch_tdb, segments, times, data)
    moon_i = KM_TO_M * ephemeris_position(BODY_MOON, epoch_tdb, segments, times, data)
    return mass * lunisolar_acceleration(
        position_i,
        sun_i,
        moon_i,
        SUN_MU_M3_S2,
        MOON_MU_M3_S2,
    )


class LunisolarForceModel:
    """Solar and lunar third-body force using prepared ephemeris arrays.

    The ephemeris and spacecraft mass are captured at construction, so the
    hot path only passes numerical values into the compiled evaluator.
    """

    def __init__(
        self, geometry: SatelliteGeometry, ephemeris: EphemerisModel | None
    ) -> None:
        if ephemeris is None or not all(
            hasattr(ephemeris, name) for name in ("_segments", "_times", "_data")
        ):
            raise ValueError(
                "lunisolar force requires an ephemeris with prepared SPK arrays"
            )
        self.mass = float(geometry.mass)
        if not np.isfinite(self.mass) or self.mass <= 0.0:
            raise ValueError("geometry.mass must be finite and positive")
        self.ephemeris = ephemeris
        self.segments = ephemeris.segments
        self.times = ephemeris.times
        self.data = ephemeris.data

    def __getstate__(self) -> dict:
        """Pickle the ephemeris reference instead of the copied arrays."""
        return {"mass": self.mass, "ephemeris": self.ephemeris}

    def __setstate__(self, state: dict) -> None:
        self.mass = state["mass"]
        self.ephemeris = state["ephemeris"]
        self.segments = self.ephemeris.segments
        self.times = self.ephemeris.times
        self.data = self.ephemeris.data

    def evaluate(self, position_i: np.ndarray, epoch_utc_jd: float) -> np.ndarray:
        r"""Evaluate solar and lunar third-body force in inertial coordinates [N].

        :param position_i: Spacecraft inertial position [m].
        :type position_i: np.ndarray
        :param epoch_utc_jd: UTC epoch in Julian days.
        :type epoch_utc_jd: float

        :return: Third-body gravitational force in inertial coordinates [N].
        :rtype: np.ndarray
        """
        position_i = np.ascontiguousarray(position_i, dtype=np.float64)
        if position_i.shape != (3,) or not np.all(np.isfinite(position_i)):
            raise ValueError("position_i must be a finite inertial 3-vector")
        return _lunisolar_force_from_ephemeris(
            position_i,
            float(epoch_utc_jd),
            self.segments,
            self.times,
            self.data,
            self.mass,
        )
