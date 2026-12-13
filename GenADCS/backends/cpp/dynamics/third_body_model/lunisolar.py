from GenADCS.backends.cpp.dynamics._dynamics import lunisolar_acceleration
"""Differential solar and lunar gravity using an Earth-centered ephemeris."""

import numpy as np
from numba import njit

from GenADCS.backends.cpp.environment.ephemeris import BODY_MOON, BODY_SUN, ephemeris_position
from GenADCS.backends.cpp.helpers.math.time.conversions import utc_jd_to_tdb_jd

# Sun: the DE405 value (header constants GMS and AU). Moon: the DE421 value,
# 4902.800076 km^3/s^2 (Folkner, Williams and Boggs, "The Planetary and Lunar
# Ephemeris DE 421," IPN Progress Report 42-178, 2009, Table 1). DE421 is the
# ephemeris these are used with; its solar GM is 1.7e-10 larger.
SUN_MU_M3_S2 = 1.32712440018e20
MOON_MU_M3_S2 = 4.902800076e12
KM_TO_M = 1000.0



def _lunisolar_force_from_ephemeris(position_i, epoch_utc_jd, segments, times, data, mass):
    epoch_tdb = utc_jd_to_tdb_jd(epoch_utc_jd)
    sun_i = KM_TO_M * ephemeris_position(BODY_SUN, epoch_tdb, segments, times, data)
    moon_i = KM_TO_M * ephemeris_position(BODY_MOON, epoch_tdb, segments, times, data)
    return mass * lunisolar_acceleration(
        position_i, sun_i, moon_i, SUN_MU_M3_S2, MOON_MU_M3_S2,
    )


class LunisolarForceModel:
    """Solar and lunar third-body force using prepared ephemeris arrays.

    The ephemeris and spacecraft mass are captured at construction, so the
    hot path only passes numerical values into the compiled evaluator.
    """

    def __init__(self, geometry, ephemeris):
        if ephemeris is None or not hasattr(ephemeris, "position"):
            raise ValueError("lunisolar force requires an ephemeris with position()")
        self.mass = float(geometry.mass)
        if not np.isfinite(self.mass) or self.mass <= 0.0:
            raise ValueError("geometry.mass must be finite and positive")
        self.ephemeris = ephemeris

    def evaluate(self, position_i, epoch_utc_jd):
        position_i = np.ascontiguousarray(position_i, dtype=np.float64)
        if position_i.shape != (3,) or not np.all(np.isfinite(position_i)):
            raise ValueError("position_i must be a finite inertial 3-vector")
        epoch_tdb = utc_jd_to_tdb_jd(float(epoch_utc_jd))
        sun_i = KM_TO_M * self.ephemeris.position(BODY_SUN, epoch_tdb)
        moon_i = KM_TO_M * self.ephemeris.position(BODY_MOON, epoch_tdb)
        return self.mass * lunisolar_acceleration(position_i, sun_i, moon_i, SUN_MU_M3_S2, MOON_MU_M3_S2)
