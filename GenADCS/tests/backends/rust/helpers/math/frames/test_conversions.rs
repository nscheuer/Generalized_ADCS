use super::*;
use pyo3::IntoPyObjectExt;

#[test]
fn frame_matrices_are_orthogonal_and_inverse_pairs() {
    Python::attach(|py| {
        let jd = 2451545.0;
        let a = gcrf_to_ecef_matrix(py, jd, jd, 1e-6, -2e-6).unwrap();
        let b = ecef_to_gcrf_matrix(py, jd, jd, 1e-6, -2e-6).unwrap();
        let a = matrix(py, a.bind(py), "gcrf_to_ecef").unwrap();
        let b = matrix(py, b.bind(py), "ecef_to_gcrf").unwrap();
        assert!((a * a.transpose() - M::identity()).norm() < 2e-12);
        assert!((b - a.transpose()).norm() < 1e-14);
        let a = gcrf_to_teme_matrix(py, jd).unwrap();
        let b = teme_to_gcrf_matrix(py, jd).unwrap();
        assert!(
            (matrix(py, b.bind(py), "b").unwrap()
                - matrix(py, a.bind(py), "a").unwrap().transpose())
            .norm()
                < 1e-14
        );
    });
}

#[test]
fn lvlh_axes_and_degenerate_orbits() {
    Python::attach(|py| {
        let p = vec![7e6, 0., 0.].into_py_any(py).unwrap();
        let v = vec![0., 7500., 0.].into_py_any(py).unwrap();
        let result = gcrf_to_lvlh_matrix(py, p.bind(py), v.bind(py)).unwrap();
        assert!((matrix(py, result.bind(py), "lvlh").unwrap() - M::identity()).norm() < 1e-14);
        let zero = vec![0.; 3].into_py_any(py).unwrap();
        assert!(gcrf_to_lvlh_matrix(py, zero.bind(py), v.bind(py)).is_err());
        assert!(gcrf_to_lvlh_matrix(py, p.bind(py), p.bind(py)).is_err());
    });
}

#[test]
fn context_errors_vector_roundtrip_and_frame_parse() {
    Python::attach(|py| {
        assert!(frame_rotation(py, "GCRF", "ECEF", None, None, 0., 0., None, None, None).is_err());
        assert!(frame_rotation(
            py,
            "GCRF",
            "TEME",
            Some(2451545.),
            None,
            0.,
            0.,
            None,
            None,
            None
        )
        .is_err());
        assert!(frame_rotation(py, "GCRF", "LVLH", None, None, 0., 0., None, None, None).is_err());
        assert!(frame_rotation(py, "GCRF", "BODY", None, None, 0., 0., None, None, None).is_err());
        assert!(
            frame_rotation(py, "GCRF", "invalid", None, None, 0., 0., None, None, None).is_err()
        );
        assert!(
            frame_rotation(py, "invalid", "GCRF", None, None, 0., 0., None, None, None).is_err()
        );
        for (ut1, tt, xp, yp, argument) in [
            (f64::NAN, 2451545., 0., 0., "jd_ut1"),
            (2451545., f64::INFINITY, 0., 0., "jd_tt"),
            (2451545., 2451545., f64::INFINITY, 0., "xp"),
            (2451545., 2451545., 0., f64::NEG_INFINITY, "yp"),
        ] {
            let err = gcrf_to_ecef_matrix(py, ut1, tt, xp, yp).unwrap_err();
            assert!(err.is_instance_of::<PyValueError>(py));
            assert!(err.to_string().contains(argument));
        }
        let v = vec![1., -2., 3.].into_py_any(py).unwrap();
        let converted = convert_vector(
            py,
            v.bind(py),
            "GCRF",
            "ECEF",
            Some(2451545.),
            Some(2451545.),
            0.,
            0.,
            None,
            None,
            None,
        )
        .unwrap();
        let back = convert_vector(
            py,
            converted.bind(py),
            "ECEF",
            "GCRF",
            Some(2451545.),
            Some(2451545.),
            0.,
            0.,
            None,
            None,
            None,
        )
        .unwrap();
        let values: Vec<f64> = back
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!(
            (values[0] - 1.).abs() < 2e-12
                && (values[1] + 2.).abs() < 2e-12
                && (values[2] - 3.).abs() < 2e-12
        );
    });
}

#[test]
fn geodetic_reference_points_and_gcrf_conversion() {
    Python::attach(|py| {
        let equator_arg = vec![6378137., 0., 0.].into_py_any(py).unwrap();
        let equator = ecef_to_geodetic(py, equator_arg.bind(py)).unwrap();
        let values: Vec<f64> = equator
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!(values[0].abs() < 1e-10 && values[1].abs() < 1e-10 && values[2].abs() < 1e-9);
        let pole_arg = vec![0., 0., 6356752.314245].into_py_any(py).unwrap();
        let pole = ecef_to_geodetic(py, pole_arg.bind(py)).unwrap();
        let values: Vec<f64> = pole
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!((values[0] - 90.).abs() < 1e-8 && values[2].abs() < 1e-6);
        let south_arg = vec![0., 0., -6356752.314245].into_py_any(py).unwrap();
        let south = ecef_to_geodetic(py, south_arg.bind(py)).unwrap();
        let values: Vec<f64> = south
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!((values[0] + 90.).abs() < 1e-8 && values[2].abs() < 1e-6);
        for (position, longitude) in [
            (vec![0., -6378137., 0.], -90.),
            (vec![-6378137., 0., 0.], 180.),
        ] {
            let arg = position.into_py_any(py).unwrap();
            let result = ecef_to_geodetic(py, arg.bind(py)).unwrap();
            let values: Vec<f64> = result
                .bind(py)
                .call_method0("tolist")
                .unwrap()
                .extract()
                .unwrap();
            assert!((values[1] - longitude).abs() < 1e-10);
        }
        let invalid = vec![f64::INFINITY, 0., 0.].into_py_any(py).unwrap();
        assert!(ecef_to_geodetic(py, invalid.bind(py)).is_err());
        let direct = gcrf_position_to_geodetic(
            py,
            vec![6378137., 0., 0.].into_py_any(py).unwrap().bind(py),
            2451545.,
            2451545.,
            0.,
            0.,
        )
        .unwrap();
        assert_eq!(
            direct
                .bind(py)
                .getattr("shape")
                .unwrap()
                .extract::<(usize,)>()
                .unwrap(),
            (3,)
        );
    });
}

const ARCSECOND: f64 = PI / (180. * 3600.);

// (jd_ut1, jd_tt, GCRF->ITRS rows, GCRF->TEME rows) from skyfield 1.55,
// computed offline with its built-in timescale: t = ts.tt_jd(jd_tt),
// jd_ut1 = t.ut1, skyfield.framelib.itrs.rotation_at(t) (no polar-motion table)
// and skyfield.sgp4lib.TEME.rotation_at(t). Epochs: 2000-01-01T12,
// 2020-01-01T00 and 2026-12-02T06 TT. skyfield uses IAU 2000A/2006 and this
// library uses IAU-76/80 with four nutation terms; the two differ by at most
// 0.17 arcsec over 1990-2031.
type EarthOrientationRow = (f64, f64, [[f64; 3]; 3], [[f64; 3]; 3]);
const SKYFIELD_EARTH_ORIENTATION: [EarthOrientationRow; 3] = [
    (
        2451544.999261239,
        2451545.0,
        [
            [0.176980589721, -0.984214341667, -0.000022793665],
            [0.984214341562, 0.176980588974, 0.000031477293],
            [-0.000026946367, -0.000028004722, 0.999999999245],
        ],
        [
            [0.999999999637, 0.000000010210, 0.000026946367],
            [-0.000000010964, 0.999999999608, 0.000028004722],
            [-0.000026946367, -0.000028004722, 0.999999999245],
        ],
    ),
    (
        2458849.499197209,
        2458849.5,
        [
            [-0.166351627745, 0.986066441408, 0.000330266197],
            [-0.986064644616, -0.166351955121, 0.001882462611],
            [0.001911173636, -0.000012513101, 0.999998173628],
        ],
        [
            [0.999988172929, -0.004472278729, -0.001911210485],
            [0.004472294476, 0.999989999233, 0.000003965652],
            [0.001911173636, -0.000012513101, 0.999998173628],
        ],
    ),
    (
        2461376.7492002402,
        2461376.75,
        [
            [-0.942437252261, 0.334373911254, 0.002472453014],
            [-0.334372686583, -0.942440495081, 0.000905372172],
            [0.002632872677, 0.000026535705, 0.999996533633],
        ],
        [
            [0.999978415592, -0.006019752732, -0.002632665236],
            [0.006019662006, 0.999981880772, -0.000042384375],
            [0.002632872677, 0.000026535705, 0.999996533633],
        ],
    ),
];

fn rotation_angle_arcsec(actual: M, expected: M) -> f64 {
    let error = actual * expected.transpose();
    let axial = (error[(2, 1)] - error[(1, 2)])
        .hypot(error[(0, 2)] - error[(2, 0)])
        .hypot(error[(1, 0)] - error[(0, 1)]);
    (0.5 * axial).atan2(0.5 * (error.trace() - 1.)) / ARCSECOND
}

#[test]
fn earth_orientation_matches_skyfield_reference() {
    for (jd_ut1, jd_tt, itrs, teme) in SKYFIELD_EARTH_ORIENTATION {
        let ecef = gcrf_to_ecef_matrix_native(jd_ut1, jd_tt, 0., 0.);
        assert!(rotation_angle_arcsec(ecef, M::from_fn(|i, j| itrs[i][j])) < 0.5);
        let teme_actual = gcrf_to_teme_matrix_native(jd_tt);
        assert!(rotation_angle_arcsec(teme_actual, M::from_fn(|i, j| teme[i][j])) < 0.5);
    }
}

#[test]
fn polar_motion_puts_the_pole_at_xp_minus_yp() {
    // IERS Conventions (2010), ch. 5: (xp, yp) locate the CIP in the
    // terrestrial frame, with y towards 90 deg W, so the TEME/PEF pole maps to
    // (xp, -yp) to first order.
    let (xp, yp) = (0.3 * ARCSECOND, 0.4 * ARCSECOND);
    let pole = mv(teme_to_ecef_matrix_native(2451545., xp, yp), [0., 0., 1.]);
    assert!((pole[0] - xp).abs() < 1e-13);
    assert!((pole[1] + yp).abs() < 1e-13);
}

#[test]
fn gcrf_to_ecef_rate_matches_richardson_differences() {
    // Power-of-two day steps keep every Julian date exact. Near J2000 the
    // reference is good to 1e-13; at current epochs the rounding of the 8e8 s
    // GMST argument limits it to a few parts in 1e10.
    let (xp, yp) = (1e-6, -2e-6);
    for (jd_ut1, tolerance) in [(2451545.25, 1e-11), (2460800.375, 1e-8)] {
        let jd_tt = jd_ut1 + 69.184 / 86400.0;
        let (matrix, rate) = gcrf_to_ecef_matrix_and_rate_native(jd_ut1, jd_tt, xp, yp);
        assert!((matrix - gcrf_to_ecef_matrix_native(jd_ut1, jd_tt, xp, yp)).norm() < 1e-15);
        assert_eq!(rate, gcrf_to_ecef_matrix_rate_native(jd_ut1, jd_tt, xp, yp));
        let levels = 5;
        let mut table: Vec<Vec<M>> = Vec::new();
        for i in 0..levels {
            let h = 2f64.powi(-6 - i);
            let mut row = vec![
                (gcrf_to_ecef_matrix_native(jd_ut1 + h, jd_tt + h, xp, yp)
                    - gcrf_to_ecef_matrix_native(jd_ut1 - h, jd_tt - h, xp, yp))
                    / (2.0 * h * 86400.0),
            ];
            let mut factor = 4.0;
            for j in 1..=i as usize {
                let next =
                    row[j - 1] + (row[j - 1] - table[i as usize - 1][j - 1]) / (factor - 1.0);
                row.push(next);
                factor *= 4.0;
            }
            table.push(row);
        }
        let numeric = *table.last().unwrap().last().unwrap();
        assert!((rate - numeric).abs().max() < tolerance * rate.abs().max());
        // Dominated by the Earth's spin about the pole.
        assert!(((rate * matrix.transpose())[(1, 0)].abs() - 7.2921e-5).abs() < 1e-8);
    }
}
