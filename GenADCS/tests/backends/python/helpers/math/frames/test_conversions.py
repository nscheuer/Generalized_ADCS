import numpy as np
import pytest

from GenADCS.backends.python.helpers.math.frames import (
    convert_vector,
    ecef_to_gcrf_matrix,
    ecef_to_geodetic,
    ecef_to_teme_matrix,
    frame_rotation,
    gcrf_position_to_geodetic,
    gcrf_to_ecef_matrix,
    gcrf_to_lvlh_matrix,
    gcrf_to_teme_matrix,
    teme_to_ecef_matrix,
    teme_to_gcrf_matrix,
)

JD = 2451545.0
ARCSEC = np.pi / (180.0 * 3600.0)

# (jd_ut1, jd_tt, GCRF->ITRS, GCRF->TEME) from skyfield 1.55, computed offline
# with its built-in timescale: t = ts.tt_jd(jd_tt), jd_ut1 = t.ut1,
# skyfield.framelib.itrs.rotation_at(t) (no polar-motion table) and
# skyfield.sgp4lib.TEME.rotation_at(t). Epochs: 2000-01-01T12, 2020-01-01T00
# and 2026-12-02T06 TT. skyfield uses IAU 2000A/2006 and this library uses
# IAU-76/80 with four nutation terms; the two differ by at most 0.17 arcsec
# over 1990-2031.
SKYFIELD_EARTH_ORIENTATION = (
    (
        2451544.999261239,
        2451545.0,
        (
            (0.176980589721, -0.984214341667, -0.000022793665),
            (0.984214341562, 0.176980588974, 0.000031477293),
            (-0.000026946367, -0.000028004722, 0.999999999245),
        ),
        (
            (0.999999999637, 0.000000010210, 0.000026946367),
            (-0.000000010964, 0.999999999608, 0.000028004722),
            (-0.000026946367, -0.000028004722, 0.999999999245),
        ),
    ),
    (
        2458849.499197209,
        2458849.5,
        (
            (-0.166351627745, 0.986066441408, 0.000330266197),
            (-0.986064644616, -0.166351955121, 0.001882462611),
            (0.001911173636, -0.000012513101, 0.999998173628),
        ),
        (
            (0.999988172929, -0.004472278729, -0.001911210485),
            (0.004472294476, 0.999989999233, 0.000003965652),
            (0.001911173636, -0.000012513101, 0.999998173628),
        ),
    ),
    (
        2461376.7492002402,
        2461376.75,
        (
            (-0.942437252261, 0.334373911254, 0.002472453014),
            (-0.334372686583, -0.942440495081, 0.000905372172),
            (0.002632872677, 0.000026535705, 0.999996533633),
        ),
        (
            (0.999978415592, -0.006019752732, -0.002632665236),
            (0.006019662006, 0.999981880772, -0.000042384375),
            (0.002632872677, 0.000026535705, 0.999996533633),
        ),
    ),
)


def _rotation_angle_arcsec(actual: np.ndarray, expected: tuple) -> float:
    error = np.asarray(actual) @ np.asarray(expected).T
    axial = np.array(
        (
            error[2, 1] - error[1, 2],
            error[0, 2] - error[2, 0],
            error[1, 0] - error[0, 1],
        )
    )
    angle = np.arctan2(0.5 * np.linalg.norm(axial), 0.5 * (np.trace(error) - 1.0))
    return float(angle / ARCSEC)


@pytest.mark.parametrize("frame", ["GCRF", "ECEF", "TEME", "LVLH", "BODY"])
def test_frame_rotation_is_orthonormal_with_required_context(frame: str) -> None:
    context = {
        "jd_ut1": JD,
        "jd_tt": JD,
        "position_gcrf": np.array([7e6, 0, 0.0]),
        "velocity_gcrf": np.array([0, 7500, 0.0]),
        "q_body_from_gcrf": [1, 0, 0, 0],
    }
    matrix = frame_rotation("GCRF", frame, **context)
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=2e-12)
    assert np.linalg.det(matrix) == pytest.approx(1.0, abs=2e-12)


@pytest.mark.parametrize(
    "frame,kwargs",
    [
        ("ECEF", {}),
        ("TEME", {"jd_ut1": JD}),
        ("LVLH", {}),
        ("BODY", {}),
    ],
)
def test_required_frame_context_errors(frame: str, kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        frame_rotation("GCRF", frame, **kwargs)


def test_frame_names_are_case_insensitive_and_same_frame_is_identity() -> None:
    np.testing.assert_array_equal(frame_rotation("gcrf", "GCRF"), np.eye(3))
    np.testing.assert_array_equal(frame_rotation("TEME", "teme"), np.eye(3))


def test_unsupported_frame_names_raise_value_error() -> None:
    with pytest.raises(ValueError, match="unsupported source frame"):
        frame_rotation("BAD", "GCRF")
    with pytest.raises(ValueError, match="unsupported target frame"):
        frame_rotation("GCRF", "BAD")


def test_frame_rotations_compose_and_inverse() -> None:
    kw = {"jd_ut1": JD + 0.25, "jd_tt": JD + 0.25, "xp": 1e-6, "yp": -2e-6}
    r_ge = frame_rotation("GCRF", "ECEF", **kw)
    r_et = frame_rotation("ECEF", "TEME", **kw)
    r_gt = frame_rotation("GCRF", "TEME", **kw)
    np.testing.assert_allclose(r_et @ r_ge, r_gt, atol=2e-12)
    np.testing.assert_allclose(frame_rotation("ECEF", "GCRF", **kw), r_ge.T, atol=2e-12)


def test_vector_conversion_agrees_with_rotation_and_roundtrips() -> None:
    context = {"jd_ut1": JD, "jd_tt": JD}
    vector = np.array([1.0, -2, 3])
    converted = convert_vector(vector, "GCRF", "ECEF", **context)
    np.testing.assert_allclose(
        converted, frame_rotation("GCRF", "ECEF", **context) @ vector
    )
    np.testing.assert_allclose(
        convert_vector(converted, "ECEF", "GCRF", **context), vector, atol=2e-12
    )


@pytest.mark.parametrize("vector", ([1, 2], [1, np.nan, 3], [np.inf, 0, 0]))
def test_convert_vector_rejects_nonfinite_or_wrong_shape(vector: list[float]) -> None:
    with pytest.raises(ValueError, match="finite 3-vector"):
        convert_vector(vector, "GCRF", "GCRF")


def test_lvlh_axes_and_degenerate_orbits() -> None:
    matrix = gcrf_to_lvlh_matrix(np.array([7e6, 0, 0.0]), np.array([0, 7500, 0.0]))
    np.testing.assert_allclose(matrix, np.eye(3), atol=1e-15)
    with pytest.raises(ValueError, match="nonzero position"):
        gcrf_to_lvlh_matrix(np.array([0.0, 0, 0]), np.array([0.0, 1, 0]))
    with pytest.raises(ValueError, match="angular momentum"):
        gcrf_to_lvlh_matrix(np.array([1.0, 0, 0]), np.array([2.0, 0, 0]))
    with pytest.raises(ValueError, match="3-vectors"):
        gcrf_to_lvlh_matrix(np.array([1.0, 2]), np.array([1.0, 2, 3]))


def test_named_matrix_helpers_are_transposes_and_compositions() -> None:
    r_ge = gcrf_to_ecef_matrix(JD, JD)
    r_eg = ecef_to_gcrf_matrix(JD, JD)
    r_gt = gcrf_to_teme_matrix(JD)
    r_tg = teme_to_gcrf_matrix(JD)
    r_te = teme_to_ecef_matrix(JD)
    r_et = ecef_to_teme_matrix(JD)
    np.testing.assert_allclose(r_eg, r_ge.T, atol=1e-14)
    np.testing.assert_allclose(r_tg, r_gt.T, atol=1e-14)
    np.testing.assert_allclose(r_et, r_te.T, atol=1e-14)
    np.testing.assert_allclose(r_te @ r_gt, r_ge, atol=2e-12)


@pytest.mark.parametrize(
    "jd_ut1,jd_tt,gcrf_to_itrs,gcrf_to_teme", SKYFIELD_EARTH_ORIENTATION
)
def test_earth_orientation_matches_skyfield_reference(
    jd_ut1: float, jd_tt: float, gcrf_to_itrs: tuple, gcrf_to_teme: tuple
) -> None:
    ecef = gcrf_to_ecef_matrix(jd_ut1, jd_tt)
    teme = gcrf_to_teme_matrix(jd_tt)
    assert _rotation_angle_arcsec(ecef, gcrf_to_itrs) < 0.5
    assert _rotation_angle_arcsec(teme, gcrf_to_teme) < 0.5


def test_polar_motion_puts_the_pole_at_xp_minus_yp_in_ecef() -> None:
    # IERS Conventions (2010), ch. 5: (xp, yp) locate the CIP in the
    # terrestrial frame, with y towards 90 deg W, so the TEME/PEF pole maps to
    # (xp, -yp) to first order.
    xp, yp = 0.3 * ARCSEC, 0.4 * ARCSEC
    pole = teme_to_ecef_matrix(JD, xp, yp) @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(pole[:2], (xp, -yp), rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    "position,expected",
    [
        ([6378137.0, 0.0, 0.0], (0.0, 0.0, 0.0)),
        ([0.0, 6378137.0, 0.0], (0.0, 90.0, 0.0)),
        ([0.0, 0.0, 6356752.314245], (90.0, 0.0, 0.0)),
        ([0.0, 0.0, -6356752.314245], (-90.0, 0.0, 0.0)),
    ],
)
def test_ecef_to_geodetic_reference_points(
    position: list[float], expected: tuple[float, float, float]
) -> None:
    actual = ecef_to_geodetic(position)
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_ecef_to_geodetic_altitude_and_longitude_quadrants() -> None:
    lat, lon, alt = ecef_to_geodetic(np.array([6379137.0, 0.0, 0.0]))
    assert lat == pytest.approx(0, abs=1e-10)
    assert lon == pytest.approx(0, abs=1e-10)
    assert alt == pytest.approx(1.0, abs=1e-8)
    assert ecef_to_geodetic(np.array([-6378137.0, 0, 0]))[1] == pytest.approx(180.0)
    assert ecef_to_geodetic(np.array([0.0, -6378137, 0]))[1] == pytest.approx(-90.0)


def test_gcrf_position_to_geodetic_is_ecef_rotation_then_conversion() -> None:
    position = np.array([6378137.0, 0, 0])
    result = gcrf_position_to_geodetic(position, JD, JD)
    expected = ecef_to_geodetic(gcrf_to_ecef_matrix(JD, JD) @ position)
    np.testing.assert_allclose(result, expected, atol=1e-9)


def test_jit_kernels_handle_noncontiguous_vectors() -> None:
    r = np.array([7e6, 8.0, 0.0, 9.0, 0.0, 10.0])[::2]
    v = np.array([0.0, 8.0, 7500.0, 9.0, 0.0, 10.0])[::2]
    assert r.shape == (3,) and v.shape == (3,)
    matrix = gcrf_to_lvlh_matrix(r, v)
    assert matrix.shape == (3, 3)
    assert np.all(np.isfinite(matrix))
