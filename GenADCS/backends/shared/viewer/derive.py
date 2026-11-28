__all__ = ["derive_environment", "j2000_to_jd_tt"]

from typing import Any, Dict

import numpy as np

from GenADCS.backends.python.environment.ephemeris import BODY_MOON, BODY_SUN, DE421
from GenADCS.backends.python.helpers.math.frames.conversions import gcrf_to_ecef_matrix
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    dcm_to_quaternion,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd
from GenADCS.backends.shared.viewer.interp import quat_continuity


def j2000_to_jd_tt(j2000: np.ndarray | float) -> np.ndarray | float:
    """Convert Julian centuries since J2000.0 to a TT Julian date."""
    return np.asarray(j2000, dtype=float) * 36525.0 + 2451545.0


def derive_environment(ephem: Any, jd_tt: np.ndarray) -> Dict[str, np.ndarray]:
    """Sun, Moon and Earth orientation at many epochs.

    :param ephem: GenADCS ephemeris (e.g. :class:`DE421`) or ``None``.
    :param jd_tt: Julian dates, shape ``(N,)``.
    :return: ``r_sun`` and ``r_moon`` in km ``(N, 3)``; ``R_itrs_gcrs``
        ``(N, 3, 3)`` with ``v_itrs = R @ v_gcrs``; ``q_itrs_gcrs`` ``(N, 4)``.
    """
    jd_arr = np.atleast_1d(np.asarray(jd_tt, dtype=float))
    n = jd_arr.size
    if ephem is None:
        ephem = DE421()
    r_sun = np.empty((n, 3), dtype=float)
    r_moon = np.empty((n, 3), dtype=float)
    R = np.empty((n, 3, 3), dtype=float)
    for i, jd in enumerate(jd_arr):
        tdb = utc_jd_to_tdb_jd(float(jd))
        r_sun[i] = np.asarray(ephem.position(BODY_SUN, tdb), dtype=float)
        r_moon[i] = np.asarray(ephem.position(BODY_MOON, tdb), dtype=float)
        R[i] = gcrf_to_ecef_matrix(float(jd), float(tdb))
    q = quat_continuity(np.array([dcm_to_quaternion(np.ascontiguousarray(Ri)) for Ri in R]))
    return {"r_sun": r_sun, "r_moon": r_moon, "R_itrs_gcrs": R, "q_itrs_gcrs": q}
