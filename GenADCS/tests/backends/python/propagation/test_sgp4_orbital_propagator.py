"""Python (Numba) SGP4/SDP4 kernel, TLE I/O, TLE fit and propagator.

Expected values never come from GenADCS: TEME rows are sgp4 2.27 ``Satrec``
(the Vallado et al. 2006 C++ code) on SGP4-VER.TLE cases, GCRF rows are
Skyfield 1.55 ``EarthSatellite.at``; see ``tests/conformance/propagation/sgp4_reference.py``.
"""

import math
import warnings

import numpy as np
import pytest

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.propagation import SGP4OrbitalPropagator, fit_tle
from GenADCS.backends.python.propagation.orbital_propagators._sgp4_kernel import (
    INIT_ERROR,
    NO_UNKOZAI,
    error_message,
    sgp4_gcrf,
    sgp4_teme,
)
from GenADCS.backends.python.propagation.orbital_propagators._tle import (
    average_bstar,
    bstar_field,
    format_tle,
    parse_tle,
    tle_checksum,
    tle_record,
)
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State
from GenADCS.tests.conformance.propagation.sgp4_reference import GCRF_CASES, TEME_CASES

ARCSEC = math.pi / 648000.0
LEO = TEME_CASES[7]  # 28057, near-circular polar LEO


@pytest.mark.parametrize("case", TEME_CASES, ids=lambda c: c[0][2:7])
def test_kernel_matches_reference_c_code(case) -> None:
    line1, line2, rows = case
    record, _ = tle_record(line1, line2, verify_checksum=False)
    for tsince, error, r_ref, v_ref in rows:
        code, r, v = sgp4_teme(record, tsince)
        assert code == error
        if r_ref is not None:
            np.testing.assert_allclose(r, r_ref, rtol=0, atol=1e-6)
            np.testing.assert_allclose(v, v_ref, rtol=0, atol=1e-9)


@pytest.mark.parametrize("case", GCRF_CASES, ids=lambda c: f"{c[0][2:7]}-{c[2]}")
def test_gcrf_matches_skyfield(case) -> None:
    # The package frame model is within 0.17 arcsec of Skyfield's IAU 2000A.
    line1, line2, jd, r_ref, v_ref = case
    record, _ = tle_record(line1, line2)
    code, r, v = sgp4_gcrf(record, jd)
    assert code == 0
    assert np.linalg.norm(r - r_ref) < 0.17 * ARCSEC * np.linalg.norm(r_ref) + 1.0
    assert np.linalg.norm(v - v_ref) < 0.17 * ARCSEC * np.linalg.norm(v_ref) + 1e-3


def test_checksum_parse_and_alpha5() -> None:
    line1, line2 = TEME_CASES[0][:2]
    assert (tle_checksum(line1), tle_checksum(line2)) == (3, 7)  # published digits
    elements = parse_tle(line1, line2)
    assert elements["satnum"] == 5
    assert elements["inclo"] == pytest.approx(math.radians(34.2682), abs=1e-15)
    assert elements["ecco"] == pytest.approx(0.1859667, abs=1e-15)
    assert elements["bstar"] == pytest.approx(0.28098e-4, abs=1e-18)
    assert elements["epoch_jd"] == pytest.approx(2451543.5 + 179.78495062, abs=1e-9)
    with pytest.raises(ValueError, match="checksum"):
        parse_tle(line1[:68] + "4", line2)
    with pytest.raises(ValueError, match="do not match"):
        parse_tle(line1, line2.replace("00005", "00006"))
    alpha5 = parse_tle("1 A0005" + line1[7:], "2 A0005" + line2[7:], verify_checksum=False)
    assert alpha5["satnum"] == 100005


@pytest.mark.parametrize(
    ("value", "field"),
    [
        (0.0, " 00000-0"),
        (0.28098e-4, " 28098-4"),
        (-0.11606e-3, "-11606-3"),
        (0.999996e-3, " 10000-2"),  # rounds to 100000 and carries
        (0.5, " 50000+0"),
    ],
)
def test_bstar_field(value: float, field: str) -> None:
    assert bstar_field(value) == field


def test_format_parse_round_trip() -> None:
    lines = format_tle(
        2451723.28495062, math.radians(34.2682), math.radians(348.7242), 0.1859667,
        math.radians(331.7664), math.radians(19.3264), 10.82419157,
        bstar=0.28098e-4, satellite_number=5,
    )
    assert lines == (
        "1 00005U 00000A   00179.78495062  .00000000  00000-0  28098-4 0  9994",
        "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157000007",
    )
    e = parse_tle(*lines)
    again = format_tle(
        e["epoch_jd"], e["inclo"], e["nodeo"], e["ecco"], e["argpo"], e["mo"],
        e["no_kozai"] * 1440.0 / (2 * math.pi), bstar=e["bstar"], satellite_number=5,
    )
    assert again == lines
    with pytest.raises(ValueError, match="bstar"):
        bstar_field(1e12)


def test_average_bstar_by_hand() -> None:
    # Six 0.01 m^2 faces, Cd 2.2, 1 kg: 0.5 * 0.15696615 * 0.033.
    assert average_bstar(np.full(6, 0.01), np.full(6, 2.2), 1.0) == pytest.approx(
        0.002589941475, abs=1e-15
    )
    with pytest.raises(ValueError, match="mass"):
        average_bstar(np.full(6, 0.01), np.full(6, 2.2), 0.0)


@pytest.mark.parametrize("index", [0, 7, 3], ids=["00005", "28057", "11801"])
def test_fit_recovers_the_original_tle(index: int) -> None:
    line1, line2, _ = TEME_CASES[index]
    original = parse_tle(line1, line2)
    record, epoch = tle_record(line1, line2)
    _, r, v = sgp4_gcrf(record, epoch)
    orbit = OrbitalState.from_cartesian(r, v, epoch)
    lines, residual, passes = fit_tle(orbit, original["bstar"])
    assert 1 <= passes <= 20
    assert residual <= max(20.0, np.linalg.norm(r) * math.radians(1e-4))
    fitted = parse_tle(*lines)
    assert abs(fitted["inclo"] - original["inclo"]) <= math.radians(2e-4)
    assert abs(fitted["ecco"] - original["ecco"]) <= 5e-7
    assert abs(fitted["no_kozai"] - original["no_kozai"]) * 1440 / (2 * math.pi) <= 2e-6


def test_fit_equatorial_circular_orbit_is_regular() -> None:
    mu, radius = 3.986004415e14, 7.0e6
    orbit = OrbitalState.from_cartesian([radius, 0, 0], [0, math.sqrt(mu / radius), 0], 2461000.5)
    _, residual, _ = fit_tle(orbit)
    assert residual <= 20.0


def test_nonpositive_mean_motion_returns_reference_error_two() -> None:
    record, _ = tle_record(LEO[0], LEO[1])
    record[NO_UNKOZAI] = 0.0
    code, _, _ = sgp4_teme(record, 0.0)
    assert code == 2
    assert error_message(code) == "SGP4 error 2: mean motion is not positive"


@pytest.mark.parametrize("code", [-1, 0, 5, 7])
def test_unassigned_error_codes_have_a_reason(code: int) -> None:
    assert error_message(code) == f"SGP4 error {code}: unknown"


def test_error_codes() -> None:
    bad = TEME_CASES[10]  # 33334: mean motion 1e-5 rev/day
    record, _ = tle_record(bad[0], bad[1], verify_checksum=False)
    assert int(record[INIT_ERROR]) == bad[2][0][1] == 3
    with pytest.raises(ValueError, match="SGP4 error 3"):
        OrbitalState.from_tle(bad[0][:68] + str(tle_checksum(bad[0])), bad[1])


def _state(orbit: OrbitalState) -> State:
    return State(AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), orbit)


def test_propagator_integrate_and_step_use_absolute_time() -> None:
    line1, line2, rows = LEO
    record, epoch = tle_record(line1, line2)
    prop = SGP4OrbitalPropagator(60.0, (line1, line2))
    assert prop.bstar == parse_tle(line1, line2)["bstar"]
    assert prop.epoch_jd == epoch
    # A placeholder orbit is replaced by SGP4 at the epoch.
    state = _state(OrbitalState.from_cartesian([7e6, 0, 0], [0, 7.5e3, 0], epoch))
    times, values = prop.integrate(state, Environment(), DynamicsConfig(), 86400.0, 1440)
    np.testing.assert_array_equal(times, [0.0, 86400.0])
    for row, tsince in ((0, 0.0), (1, 1440.0)):
        _, r, v = sgp4_gcrf(record, epoch + tsince / 1440.0)
        np.testing.assert_allclose(values[row, 7:10], r, rtol=0, atol=1e-3)
    stepped = prop.step(state, Environment(), DynamicsConfig())
    assert stepped.orbit.julian_date == epoch + 60.0 / 86400.0
    # sgp4 2.27 Satrec.sgp4_tsince at 0 and 1 minute for 28057, in metres.
    # Allow 5 mm for the change of the TEME-to-GCRF rotation over a minute.
    distance = np.linalg.norm(stepped.orbit.position - values[0, 7:10])
    assert distance == pytest.approx(447890.607264648, rel=0, abs=0.005)


def test_propagator_fits_when_no_tle_is_given() -> None:
    line1, line2, _ = LEO
    record, epoch = tle_record(line1, line2)
    _, r, v = sgp4_gcrf(record, epoch)
    orbit = OrbitalState.from_cartesian(r, v, epoch)
    prop = SGP4OrbitalPropagator(60.0)
    with pytest.warns(UserWarning, match="B\\* is set to 0"):
        prop.bind(orbit)
    assert prop.bstar == 0.0 and prop.fit_passes >= 1
    assert prop.fit_residual_m <= 20.0
    explicit = SGP4OrbitalPropagator(60.0, bstar=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explicit.bind(orbit, bstar=5e-3)
    assert explicit.bstar == 1e-4  # the constructor value wins over the drag model


def test_propagator_validation() -> None:
    with pytest.raises(ValueError, match="dt"):
        SGP4OrbitalPropagator(0.0)
    with pytest.raises(ValueError, match="bstar applies only"):
        SGP4OrbitalPropagator(10.0, LEO[:2], bstar=1e-4)
    with pytest.raises(ValueError, match="fit_iterations"):
        SGP4OrbitalPropagator(10.0, fit_iterations=0)
    with pytest.raises(ValueError, match="fit_tol_m"):
        SGP4OrbitalPropagator(10.0, fit_tol_m=-1.0)
    with pytest.raises(ValueError, match="SGP4 error 3"):
        bad = TEME_CASES[10]
        SGP4OrbitalPropagator(10.0, (bad[0][:68] + str(tle_checksum(bad[0])), bad[1]))
