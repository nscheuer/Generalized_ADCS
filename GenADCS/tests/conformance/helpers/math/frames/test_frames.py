from typing import Any

import numpy as np
import pytest

ARCSEC = np.pi / (180.0 * 3600.0)

# (jd_ut1, jd_tt, GCRF->ITRS, GCRF->TEME) from skyfield 1.55, computed offline
# with its built-in timescale: t = ts.tt_jd(jd_tt), jd_ut1 = t.ut1,
# skyfield.framelib.itrs.rotation_at(t) (no polar-motion table) and
# skyfield.sgp4lib.TEME.rotation_at(t). Epochs: 2000-01-01T12, 2020-01-01T00
# and 2026-12-02T06 TT. skyfield uses IAU 2000A/2006 and GenADCS uses IAU-76/80
# with four nutation terms; the two differ by at most 0.17 arcsec over
# 1990-2031.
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


def _rotation_angle_arcsec(actual: Any, expected: Any) -> float:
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


def test_body_transform_and_covariance_contract(frames: Any) -> None:
    q = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
    v = np.array([1.0, 0.0, 0.0])
    result = frames.inertial_to_body(v, q)
    np.testing.assert_allclose(result, [0.0, 1.0, 0.0], atol=2e-14)
    np.testing.assert_allclose(frames.body_to_inertial(result, q), v, atol=2e-14)
    dcm = frames.inertial_to_body_matrix(q)
    np.testing.assert_allclose(dcm @ dcm.T, np.eye(3), atol=2e-14)
    cov = np.diag([1.0, 2.0, 3.0])
    np.testing.assert_allclose(
        frames.transform_covariance(cov, dcm), dcm @ cov @ dcm.T, atol=2e-14
    )


@pytest.mark.parametrize(
    "bad",
    [np.array([1.0, 2.0]), np.array([np.nan, 0.0, 0.0]), np.array([np.inf, 0.0, 0.0])],
)
def test_vector_argument_validation(frames: Any, bad: Any) -> None:
    with pytest.raises(ValueError):
        frames.convert_vector(bad, "GCRF", "GCRF")
    with pytest.raises(ValueError):
        frames.ecef_to_geodetic(bad)
    with pytest.raises(ValueError):
        frames.gcrf_position_to_geodetic(bad, 2451545.0, 2451545.0)


def test_frame_rotation_context_and_inverse_contract(frames: Any) -> None:
    context = {"jd_ut1": 2451545.0, "jd_tt": 2451545.0, "xp": 1e-6, "yp": -2e-6}
    matrix = frames.frame_rotation("GCRF", "ECEF", **context)
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=2e-12)
    np.testing.assert_allclose(
        frames.frame_rotation("ECEF", "GCRF", **context), matrix.T, atol=2e-12
    )
    np.testing.assert_array_equal(frames.frame_rotation("gcrf", "GCRF"), np.eye(3))
    with pytest.raises(ValueError):
        frames.frame_rotation("GCRF", "ECEF")
    with pytest.raises(ValueError):
        frames.frame_rotation("GCRF", "ECEF", jd_tt=2451545.0)
    with pytest.raises(ValueError):
        frames.frame_rotation("ECEF", "GCRF", jd_tt=2451545.0)
    with pytest.raises(ValueError):
        frames.frame_rotation("GCRF", "TEME", jd_ut1=2451545.0)
    with pytest.raises(ValueError):
        frames.frame_rotation("TEME", "GCRF", jd_ut1=2451545.0)
    with pytest.raises(ValueError):
        frames.frame_rotation("unsupported", "GCRF")
    with pytest.raises(ValueError):
        frames.frame_rotation("TEME", "ECEF", jd_ut1=2451545.0, jd_tt=np.nan)
    with pytest.raises(ValueError):
        frames.frame_rotation("ECEF", "TEME", jd_ut1=2451545.0, jd_tt=np.nan)


@pytest.mark.parametrize(
    "jd_ut1,jd_tt,gcrf_to_itrs,gcrf_to_teme", SKYFIELD_EARTH_ORIENTATION
)
def test_earth_fixed_and_teme_rotations_match_skyfield(
    frames: Any, jd_ut1: float, jd_tt: float, gcrf_to_itrs: Any, gcrf_to_teme: Any
) -> None:
    ecef = frames.frame_rotation("GCRF", "ECEF", jd_ut1=jd_ut1, jd_tt=jd_tt)
    teme = frames.frame_rotation("GCRF", "TEME", jd_tt=jd_tt)
    teme_to_gcrf = frames.frame_rotation("TEME", "GCRF", jd_tt=jd_tt)
    assert _rotation_angle_arcsec(ecef, gcrf_to_itrs) < 0.5
    assert _rotation_angle_arcsec(teme, gcrf_to_teme) < 0.5
    assert _rotation_angle_arcsec(teme_to_gcrf, np.asarray(gcrf_to_teme).T) < 0.5


def test_polar_motion_puts_the_pole_at_xp_minus_yp(frames: Any) -> None:
    # IERS Conventions (2010), ch. 5: (xp, yp) locate the CIP in the
    # terrestrial frame, with y towards 90 deg W, so the TEME/PEF pole maps to
    # (xp, -yp) to first order.
    xp, yp = 0.3 * ARCSEC, 0.4 * ARCSEC
    context = {"jd_ut1": 2451545.0, "jd_tt": 2451545.0, "xp": xp, "yp": yp}
    pole = frames.frame_rotation("TEME", "ECEF", **context) @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(pole[:2], (xp, -yp), rtol=0, atol=1e-13)


def test_polar_motion_matches_skyfield(frames: Any) -> None:
    # skyfield 1.55 itrs.rotation_at(t) at the 2026 epoch above, with a
    # constant polar_motion_table of xp = 0.2 arcsec, yp = 0.35 arcsec.
    gcrf_to_itrs = np.array(
        (
            (-0.942437249687, 0.334373911337, 0.002473422638),
            (-0.334372691109, -0.942440495104, 0.000903675330),
            (0.002633219111, 0.000024612309, 0.999996532770),
        )
    )
    jd_ut1, jd_tt, _, gcrf_to_teme = SKYFIELD_EARTH_ORIENTATION[2]
    context = {
        "jd_ut1": jd_ut1,
        "jd_tt": jd_tt,
        "xp": 0.2 * ARCSEC,
        "yp": 0.35 * ARCSEC,
    }
    ecef = frames.frame_rotation("GCRF", "ECEF", **context)
    teme_to_ecef = frames.frame_rotation("TEME", "ECEF", **context)
    assert _rotation_angle_arcsec(ecef, gcrf_to_itrs) < 0.5
    assert (
        _rotation_angle_arcsec(teme_to_ecef, gcrf_to_itrs @ np.asarray(gcrf_to_teme).T)
        < 0.5
    )


def test_lvlh_excludes_radial_velocity_from_along_track(frames: Any) -> None:
    # R is +Y, transverse velocity is +Z, and angular momentum is +X.
    matrix = frames.gcrf_to_lvlh_matrix(
        np.array([0.0, 7e6, 0.0]), np.array([0.0, 1000.0, 7500.0])
    )
    np.testing.assert_allclose(matrix, [[0, 1, 0], [0, 0, 1], [1, 0, 0]], atol=1e-14)


def test_lvlh_and_geodetic_public_contract(frames: Any) -> None:
    np.testing.assert_allclose(
        frames.gcrf_to_lvlh_matrix(
            np.array([7e6, 0.0, 0.0]), np.array([0.0, 7500.0, 0.0])
        ),
        np.eye(3),
        atol=1e-14,
    )
    for position, latitude in (
        (np.array([6378137.0, 0.0, 0.0]), 0.0),
        (np.array([0.0, 0.0, 6356752.314245]), 90.0),
        (np.array([0.0, 0.0, -6356752.314245]), -90.0),
    ):
        result = np.asarray(frames.ecef_to_geodetic(position))
        assert result.shape == (3,)
        assert result[0] == pytest.approx(latitude, abs=2e-6)


@pytest.mark.parametrize(
    "latitude,longitude,height_km",
    [
        (0.0, 107.0, 35786.0),
        (40.0, -122.0, -0.4),
        (-63.0, 90.0, 0.0),
        (89.9999, 33.0, 400.0),
        (-89.999999, -70.0, 0.0),
        (89.999999999, 33.0, 400.0),
        (-89.999999999999, -70.0, 800.0),
        (90.0, 0.0, 400.0),
        (-90.0, 0.0, 0.0),
    ],
)
@pytest.mark.parametrize("via_gcrf", [False, True], ids=["ecef", "gcrf"])
def test_geodetic_height_through_poles(
    frames: Any, latitude: float, longitude: float, height_km: float, via_gcrf: bool
) -> None:
    # Independent WGS84 forward calculation. Use colatitude to retain the
    # tiny distance from the axis and make that distance zero at either pole.
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    colatitude = np.deg2rad(90.0 - abs(latitude))
    sin_lat = np.sign(latitude) * np.cos(colatitude)
    cos_lat = np.sin(colatitude)
    n = a / np.sqrt(1.0 - e2 * sin_lat**2)
    rho = (n + 1000.0 * height_km) * cos_lat
    z = (n * (1.0 - e2) + 1000.0 * height_km) * sin_lat
    lon = np.deg2rad(longitude)
    xyz = np.array([rho * np.cos(lon), rho * np.sin(lon), z])
    if via_gcrf:
        context = (2461376.7492002402, 2461376.75, 1e-6, -2e-6)
        position = frames.ecef_to_gcrf_matrix(*context) @ xyz
        result = frames.gcrf_position_to_geodetic(position, *context)
    else:
        result = frames.ecef_to_geodetic(xyz)

    lat_deg, lon_deg, alt_km = result
    assert lat_deg == pytest.approx(latitude, abs=1e-10)
    assert alt_km == pytest.approx(height_km, abs=1e-8)  # 10 micrometres
    # Longitude has no unique value on the axis. Its effect on position
    # elsewhere decreases with the radius of the parallel.
    if rho > 0.0:
        delta = np.deg2rad(lon_deg - longitude)
        assert 2.0 * rho * abs(np.sin(delta / 2.0)) < 1e-5
