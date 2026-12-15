import itertools
from typing import Any

import numpy as np
import pytest

SEC = 86400.0


def test_tai_tt_fixed_offset(time_api: Any) -> None:
    tai = 2459000.123456
    tt = time_api.tai_jd_to_tt_jd(tai)
    assert (tt - tai) * SEC == pytest.approx(32.184, abs=2e-5)
    assert time_api.tt_jd_to_tai_jd(tt) == pytest.approx(tai, abs=2e-10)


def test_utc_tai_leap_step_contract(time_api: Any) -> None:
    epochs = [
        2441317.5,
        2441499.5,
        2441683.5,
        2442048.5,
        2442413.5,
        2442778.5,
        2443144.5,
        2443509.5,
        2443874.5,
        2444239.5,
        2444786.5,
        2445151.5,
        2445516.5,
        2446247.5,
        2447161.5,
        2447892.5,
        2448257.5,
        2448804.5,
        2449169.5,
        2449534.5,
        2450083.5,
        2450630.5,
        2451179.5,
        2453736.5,
        2454832.5,
        2456109.5,
        2457204.5,
        2457754.5,
    ]
    for index, jd in enumerate(epochs):
        tai = time_api.utc_jd_to_tai_jd(jd)
        assert (tai - jd) * SEC == pytest.approx(10.0 + index, abs=2e-5)
        if index:
            assert (tai - time_api.utc_jd_to_tai_jd(jd - 1e-6)) * SEC == pytest.approx(
                1.0864, abs=2e-4
            )
    with pytest.raises(ValueError):
        time_api.utc_jd_to_tai_jd(2441317.5 - 1e-5)


@pytest.mark.parametrize("jd", [np.nan, np.inf, -np.inf])
def test_utc_tai_rejects_nonfinite_dates(time_api: Any, jd: float) -> None:
    with pytest.raises(ValueError):
        time_api.utc_jd_to_tai_jd(jd)
    with pytest.raises(ValueError):
        time_api.tai_jd_to_utc_jd(jd)


def test_ut1_dut1_forward_inverse_and_all_scale_paths(time_api: Any) -> None:
    utc = time_api.calendar_to_jd(2022, 9, 17, 3, 4, 5.0)
    dut1 = -0.137
    ut1 = time_api.utc_jd_to_ut1_jd(utc, dut1)
    assert (ut1 - utc) * SEC == pytest.approx(dut1, abs=2e-5)
    tai = time_api.utc_jd_to_tai_jd(utc)
    tt = time_api.utc_jd_to_tt_jd(utc)
    tdb = time_api.utc_jd_to_tdb_jd(utc)
    assert time_api.tai_jd_to_utc_jd(tai) == pytest.approx(utc, abs=2e-10)
    assert time_api.tt_jd_to_utc_jd(tt) == pytest.approx(utc, abs=2e-10)
    assert time_api.tdb_jd_to_utc_jd(tdb) == pytest.approx(utc, abs=3e-10)
    assert time_api.ut1_jd_to_utc_jd(ut1, dut1) == pytest.approx(utc, abs=2e-10)
    assert time_api.ut1_jd_to_tai_jd(ut1, dut1) == pytest.approx(tai, abs=2e-10)
    assert time_api.ut1_jd_to_tt_jd(ut1, dut1) == pytest.approx(tt, abs=3e-10)
    assert time_api.ut1_jd_to_tdb_jd(ut1, dut1) == pytest.approx(tdb, abs=4e-10)
    assert time_api.tdb_jd_to_ut1_jd(tdb, dut1) == pytest.approx(ut1, abs=4e-10)


def test_tdb_correction_stays_small_and_varies_smoothly(time_api: Any) -> None:
    vals: list[float] = [
        (
            time_api.tt_jd_to_tdb_jd(2451545.0 + i * 365.25 / 99)
            - (2451545.0 + i * 365.25 / 99)
        )
        * SEC
        for i in range(100)
    ]
    assert max(map(abs, vals)) < 0.002
    assert max(vals) - min(vals) > 0.002
    assert max(abs(a - b) for a, b in itertools.pairwise(vals)) < 0.001


def _mean_anomaly(tt_jd: np.ndarray) -> np.ndarray:
    return np.deg2rad(357.53 + 0.9856003 * (tt_jd - 2451545.0))


def test_tdb_minus_tt_matches_circular_179_two_term_form(time_api: Any) -> None:
    """TDB - TT = 0.001657 sin g + 0.000014 sin 2g seconds.

    Coefficients from USNO Circular 179 (Kaplan 2005), eq. 2.6, terms 1 and 3.
    A Julian date near 2.45e6 resolves 4.7e-10 day (40 microseconds), which is
    coarser than the second coefficient. So the coefficients are recovered by
    a least-squares fit over 20000 epochs from 1990 to 2050, where the rounding
    averages to about 0.2 microsecond. The 0.000022 s that the code had on
    sin 2g before this test would fail it by 8 microseconds.
    """
    tt = np.linspace(2447892.5, 2469807.5, 20000)
    correction = np.array([time_api.tt_jd_to_tdb_jd(float(x)) - x for x in tt]) * SEC
    g = _mean_anomaly(tt)
    expected = 0.001657 * np.sin(g) + 0.000014 * np.sin(2.0 * g)
    # Pointwise: one Julian-date rounding step.
    assert np.max(np.abs(correction - expected)) < 4.1e-5
    basis = np.column_stack([np.sin(g), np.cos(g), np.sin(2.0 * g), np.cos(2.0 * g)])
    fitted = np.linalg.lstsq(basis, correction, rcond=None)[0]
    np.testing.assert_allclose(fitted, [0.001657, 0.0, 0.000014, 0.0], rtol=0, atol=1e-6)


def test_tdb_minus_tt_two_term_form_is_exact_away_from_rounding(time_api: Any) -> None:
    """The same formula, evaluated where a Julian date resolves 1e-11 s.

    Julian dates of a few days are far outside any use of the series; they
    serve only to read the implemented expression without the 40 microsecond
    rounding of a present-day Julian date.
    """
    tt = np.linspace(0.5, 3.5, 301)
    correction = np.array([time_api.tt_jd_to_tdb_jd(float(x)) - x for x in tt]) * SEC
    g = _mean_anomaly(tt)
    expected = 0.001657 * np.sin(g) + 0.000014 * np.sin(2.0 * g)
    np.testing.assert_allclose(correction, expected, rtol=0, atol=1e-10)
