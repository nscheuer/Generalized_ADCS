"""``gcrf_to_ecef_matrix_rate``: the exact rate of the Earth-orientation matrix.

The rate differentiates every term of the model (IAU 1976 precession, the
nutation series, the equation of the equinoxes, GMST82) with polar motion
held fixed (issue #882). Each backend is checked against Richardson-
extrapolated central differences of its own ``gcrf_to_ecef_matrix`` over
power-of-two fractions of a day, so every sampled Julian date is exact, at
seeded random epochs and polar-motion angles.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from GenADCS.tests.conformance._numerical_rate import time_derivative

TT_MINUS_UT1_DAYS = 69.184 / 86400.0


def _check(frames: Any, jd_ut1: float, xp: float, yp: float, tolerance: float) -> None:
    jd_tt = jd_ut1 + TT_MINUS_UT1_DAYS
    rate = np.asarray(frames.gcrf_to_ecef_matrix_rate(jd_ut1, jd_tt, xp, yp))
    expected, _ = time_derivative(
        lambda _t, ut1: frames.gcrf_to_ecef_matrix(ut1, ut1 - jd_ut1 + jd_tt, xp, yp),
        jd_ut1,
        log2_base_step_days=-4,
        num_steps=6,
    )
    assert np.abs(rate - expected).max() <= tolerance * np.abs(expected).max()
    # The rate is the Earth's spin about the pole, to first order.
    matrix = np.asarray(frames.gcrf_to_ecef_matrix(jd_ut1, jd_tt, xp, yp))
    assert abs(abs((rate @ matrix.T)[1, 0]) - 7.2921159e-5) < 1e-11


def test_rate_near_j2000(frames: Any) -> None:
    """Near J2000 the GMST argument is small and the reference good to 1e-13."""
    rng = np.random.default_rng(882)
    for _ in range(5):
        jd = 2451545.0 + rng.uniform(-2.0, 2.0)
        xp, yp = rng.uniform(-1.5e-6, 1.5e-6, size=2)
        _check(frames, jd, xp, yp, 1e-11)


def test_rate_at_random_epochs(frames: Any) -> None:
    """1990-2035, where the reference is limited by its own rounding.

    The GMST82 seconds since J2000 (up to 1.1e9) carry about 1e-7 s of
    rounding, a few parts in 1e10 of the rate over the 1.5 h to 3 min steps.
    """
    rng = np.random.default_rng(883)
    for _ in range(10):
        jd = rng.uniform(2447892.5, 2464693.5)
        xp, yp = rng.uniform(-1.5e-6, 1.5e-6, size=2)
        _check(frames, jd, xp, yp, 3e-9)


def test_rate_is_consistent_with_the_inverse(frames: Any) -> None:
    jd_ut1 = 2460800.375
    jd_tt = jd_ut1 + TT_MINUS_UT1_DAYS
    rate = np.asarray(frames.gcrf_to_ecef_matrix_rate(jd_ut1, jd_tt))
    matrix = np.asarray(frames.gcrf_to_ecef_matrix(jd_ut1, jd_tt))
    # d(R R^T)/dt = 0: R' R^T is antisymmetric.
    product = rate @ matrix.T
    np.testing.assert_allclose(product + product.T, 0.0, atol=1e-18)
