use super::*;
use pyo3::IntoPyObjectExt;

#[test]
fn cartesian_values_and_validation() {
    Python::attach(|py| {
        let p = vec![7e6, 0.0, 0.0].into_py_any(py).unwrap();
        let v = vec![0.0, 7500.0, 0.0].into_py_any(py).unwrap();
        let orbit =
            OrbitalState::from_cartesian(py, p.bind(py), v.bind(py), 2451545.0, None).unwrap();
        assert_eq!(orbit.position.unwrap()[0], 7e6);
        assert_eq!(orbit.velocity.unwrap()[1], 7500.0);
        p.bind(py).set_item(0, 1.0).unwrap();
        assert_eq!(orbit.position.unwrap()[0], 7e6);
        assert!(
            OrbitalState::from_cartesian(py, p.bind(py), v.bind(py), f64::INFINITY, None).is_err()
        );
        let bad = vec![f64::NAN, 0.0, 0.0].into_py_any(py).unwrap();
        assert!(OrbitalState::from_cartesian(py, bad.bind(py), v.bind(py), 1.0, None).is_err());
    });
}

#[test]
fn keplerian_converts_to_cartesian() {
    Python::attach(|py| {
        let a = 7_000_000.0;
        let circular =
            OrbitalState::from_keplerian(py, a, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, None).unwrap();
        assert!(circular.position.is_none());
        assert!(circular.velocity.is_none());
        let pos: Vec<f64> = circular.position(py).unwrap().extract(py).unwrap();
        let vel: Vec<f64> = circular.velocity(py).unwrap().extract(py).unwrap();
        let expected_v = (crate::orbital_state::EARTH_MU / a).sqrt();
        assert!((pos[0] - a).abs() < 1e-6);
        assert!(pos[1].abs() < 1e-9 && pos[2].abs() < 1e-9);
        assert!(vel[0].abs() < 1e-9 && vel[2].abs() < 1e-9);
        assert!((vel[1] - expected_v).abs() < 1e-9);

        let e = 0.01;
        let inc = 0.2;
        let orbit = OrbitalState::from_keplerian(py, a, e, inc, 0.3, 0.4, 0.5, 1.0, None).unwrap();
        assert_eq!(orbit.keplerian_elements.unwrap()[0], a);
        let pos: Vec<f64> = orbit.position(py).unwrap().extract(py).unwrap();
        let vel: Vec<f64> = orbit.velocity(py).unwrap().extract(py).unwrap();
        let r = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
        let v2 = vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2];
        let expected_v2 = crate::orbital_state::EARTH_MU * (2.0 / r - 1.0 / a);
        assert!((v2 - expected_v2).abs() < 1e-6);

        let hx = pos[1] * vel[2] - pos[2] * vel[1];
        let hy = pos[2] * vel[0] - pos[0] * vel[2];
        let hz = pos[0] * vel[1] - pos[1] * vel[0];
        let h = (hx * hx + hy * hy + hz * hz).sqrt();
        let expected_h = (crate::orbital_state::EARTH_MU * a * (1.0 - e * e)).sqrt();
        assert!((h - expected_h).abs() < 1e-3);
        assert!(((hz / h).acos() - inc).abs() < 1e-12);

        let invalid =
            OrbitalState::from_keplerian(py, a, -0.1, 0.0, 0.0, 0.0, 0.0, 1.0, None).unwrap();
        assert!(invalid.position(py).is_err());
        assert!(invalid.velocity(py).is_err());
    });
}

#[test]
fn pure_rust_keplerian_to_cartesian() {
    let orbit = crate::orbital_state::OrbitalState::new_keplerian(
        [
            7_000_000.0,
            0.0,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::FRAC_PI_2,
            0.0,
            0.0,
        ],
        2451545.0,
    )
    .unwrap();
    let (pos, vel) = orbit.cartesian().unwrap();
    let expected_v = (crate::orbital_state::EARTH_MU / 7_000_000.0).sqrt();
    assert!(pos[0].abs() < 1e-6 && (pos[1] - 7_000_000.0).abs() < 1e-6 && pos[2].abs() < 1e-6);
    assert!(vel[0].abs() < 1e-9 && vel[1].abs() < 1e-9 && (vel[2] - expected_v).abs() < 1e-9);
    assert!(crate::orbital_state::keplerian_to_cartesian(
        [7_000_000.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        crate::orbital_state::EARTH_MU,
    )
    .is_err());
}

#[test]
fn setters_preserve_valid_state_after_error() {
    Python::attach(|py| {
        let p = vec![1.0, 2.0, 3.0].into_py_any(py).unwrap();
        let v = vec![4.0, 5.0, 6.0].into_py_any(py).unwrap();
        let mut orbit =
            OrbitalState::from_cartesian(py, p.bind(py), v.bind(py), 1.0, None).unwrap();
        let invalid = vec![1.0, 2.0].into_py_any(py).unwrap();
        assert!(orbit.set_position(py, Some(invalid.bind(py))).is_err());
        assert_eq!(orbit.position.unwrap(), [1.0, 2.0, 3.0]);
    });
}

const MU: f64 = crate::orbital_state::EARTH_MU;
const PI: f64 = std::f64::consts::PI;

fn angle_error(actual: f64, expected: f64) -> f64 {
    let d = (actual - expected).rem_euclid(2.0 * PI);
    d.min(2.0 * PI - d)
}

fn close(actual: f64, expected: f64, rel: f64) -> bool {
    (actual - expected).abs() <= rel * expected.abs()
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[test]
fn keplerian_to_cartesian_rejects_invalid_elements() {
    use crate::orbital_state::keplerian_to_cartesian;
    let a = 7.0e6;
    assert!(keplerian_to_cartesian([a, -0.1, 0.0, 0.0, 0.0, 0.0], MU).is_err());
    assert!(keplerian_to_cartesian([a, 1.0, 0.0, 0.0, 0.0, 0.0], MU).is_err());
    assert!(keplerian_to_cartesian([-a, 2.0, 0.0, 0.0, 0.0, PI], MU).is_err());
    assert!(keplerian_to_cartesian([a, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0).is_err());
    let (r, v) = keplerian_to_cartesian([a, 0.01, 0.2, 0.3, 0.4, 0.5], MU).unwrap();
    let rn = norm(r);
    assert!(close(
        v[0] * v[0] + v[1] * v[1] + v[2] * v[2],
        MU * (2.0 / rn - 1.0 / a),
        1e-13
    ));
    assert!(close(
        rn,
        a * (1.0 - 0.01 * 0.01) / (1.0 + 0.01 * 0.5f64.cos()),
        1e-14
    ));
}

#[test]
fn cartesian_to_keplerian_closed_form_singular_orbits() {
    use crate::orbital_state::cartesian_to_keplerian;
    let a = 7.0e6;
    let vc = (MU / a).sqrt();
    for theta in [0.0, 0.7, 2.5, 4.0, 6.0f64] {
        // Circular equatorial, prograde: true longitude from +x.
        let k = cartesian_to_keplerian(
            [a * theta.cos(), a * theta.sin(), 0.0],
            [-vc * theta.sin(), vc * theta.cos(), 0.0],
            MU,
        )
        .unwrap();
        assert!(close(k[0], a, 1e-13) && k[1] < 1e-12);
        assert!(k[2] == 0.0 && k[3] == 0.0 && k[4] == 0.0);
        assert!(angle_error(k[5], theta) < 1e-12);
        // Retrograde: true longitude measured clockwise.
        let k = cartesian_to_keplerian(
            [a * theta.cos(), -a * theta.sin(), 0.0],
            [-vc * theta.sin(), -vc * theta.cos(), 0.0],
            MU,
        )
        .unwrap();
        assert!((k[2] - PI).abs() < 1e-15 && k[3] == 0.0 && k[4] == 0.0);
        assert!(angle_error(k[5], theta) < 1e-12);
    }
    for u in [0.0, 0.4, 2.0, 5.5f64] {
        // Polar circular, node on +x: true anomaly is the argument of latitude.
        let k = cartesian_to_keplerian(
            [a * u.cos(), 0.0, a * u.sin()],
            [-vc * u.sin(), 0.0, vc * u.cos()],
            MU,
        )
        .unwrap();
        assert!(close(k[0], a, 1e-13) && k[1] < 1e-12);
        assert!((k[2] - PI / 2.0).abs() < 1e-15 && k[3] == 0.0 && k[4] == 0.0);
        assert!(angle_error(k[5], u) < 1e-12);
    }
    let (sma, ecc) = (8.0e6, 0.2);
    let rp = sma * (1.0 - ecc);
    let vp = (MU / (sma * (1.0 - ecc * ecc))).sqrt() * (1.0 + ecc);
    for varpi in [0.0, 1.0, 3.5f64] {
        // Elliptic equatorial at periapsis: argp is the longitude of periapsis.
        let k = cartesian_to_keplerian(
            [rp * varpi.cos(), rp * varpi.sin(), 0.0],
            [-vp * varpi.sin(), vp * varpi.cos(), 0.0],
            MU,
        )
        .unwrap();
        assert!(close(k[0], sma, 1e-13) && close(k[1], ecc, 1e-13));
        assert!(k[2] == 0.0 && k[3] == 0.0);
        assert!(angle_error(k[4], varpi) < 1e-12 && angle_error(k[5], 0.0) < 1e-12);
        let k = cartesian_to_keplerian(
            [rp * varpi.cos(), -rp * varpi.sin(), 0.0],
            [-vp * varpi.sin(), -vp * varpi.cos(), 0.0],
            MU,
        )
        .unwrap();
        assert!((k[2] - PI).abs() < 1e-15 && k[3] == 0.0);
        assert!(angle_error(k[4], varpi) < 1e-12 && angle_error(k[5], 0.0) < 1e-12);
    }
}

#[test]
fn cartesian_to_keplerian_general_orbit_and_rejections() {
    use crate::orbital_state::cartesian_to_keplerian;
    let r = [6.8e6, 1.2e6, -0.9e6];
    let v = [-1.1e3, 6.9e3, 2.3e3];
    let k = cartesian_to_keplerian(r, v, MU).unwrap();
    let h = cross3(r, v);
    let (rn, hn) = (norm(r), norm(h));
    let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    assert!(close(k[0], 1.0 / (2.0 / rn - v2 / MU), 1e-13));
    assert!(close(k[1], (1.0 - hn * hn / (MU * k[0])).sqrt(), 1e-12));
    assert!((k[2] - (h[2] / hn).acos()).abs() < 1e-14);
    assert!(close(rn, hn * hn / MU / (1.0 + k[1] * k[5].cos()), 1e-12));
    let rdotv = r[0] * v[0] + r[1] * v[1] + r[2] * v[2];
    assert_eq!(rdotv > 0.0, k[5] > 0.0 && k[5] < PI);

    let rx = [7e6, 0.0, 0.0];
    let err = |r: [f64; 3], v: [f64; 3], mu: f64| cartesian_to_keplerian(r, v, mu).unwrap_err();
    assert!(err(rx, [3e3, 0.0, 0.0], MU).contains("radial state"));
    assert!(err(rx, [0.0, (2.0 * MU / 7e6).sqrt(), 0.0], MU).contains("bound orbit"));
    assert!(err(rx, [0.0, 1.2e4, 0.0], MU).contains("bound orbit"));
    assert!(err([0.0; 3], [0.0, 7.5e3, 0.0], MU).contains("position must be nonzero"));
    for mu in [0.0, -MU, f64::NAN] {
        assert!(err(rx, [0.0, 7.5e3, 0.0], mu).contains("gravitational parameter"));
    }
}

#[test]
fn keplerian_round_trip_and_custom_mu() {
    let elements = [7.2e6, 0.3, 1.1, 4.0, 2.2, 5.9];
    let orbit = crate::orbital_state::OrbitalState::new_keplerian(elements, 2451545.0).unwrap();
    let out = orbit.keplerian(MU).unwrap();
    assert!(close(out[0], elements[0], 1e-12) && close(out[1], elements[1], 1e-12));
    for k in 2..6 {
        assert!(angle_error(out[k], elements[k]) < 1e-10);
    }
    let a = 7.0e6;
    let circular = crate::orbital_state::OrbitalState::new_cartesian(
        Some([a, 0.0, 0.0]),
        Some([0.0, (MU / a).sqrt(), 0.0]),
        2451545.0,
    )
    .unwrap();
    assert!(close(
        circular.keplerian(4.0 * MU).unwrap()[0],
        a / 1.75,
        1e-13
    ));
}

#[test]
fn from_tle_and_to_tle() {
    // Reference: Skyfield 1.55 EarthSatellite.at GCRS position of the
    // SGP4-VER case 00005 at its epoch (tests/conformance/propagation/sgp4_reference.py).
    let l1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753";
    let l2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667";
    let orbit = crate::orbital_state::OrbitalState::from_tle(l1, l2, None).unwrap();
    assert!((orbit.julian_date - 2451723.28495062).abs() < 1e-9);
    let p = orbit.position.unwrap();
    let expected = [7022312.4694, -1400849.3105, -110.8066];
    let error = ((p[0] - expected[0]).powi(2)
        + (p[1] - expected[1]).powi(2)
        + (p[2] - expected[2]).powi(2))
    .sqrt();
    assert!(error < 0.17 * std::f64::consts::PI / 648000.0 * 7.16e6 + 1.0);
    // to_tle formats the osculating elements in the 0.2.2 layout (B* = 0).
    let (t1, t2) = orbit.to_tle(5, 'U').unwrap();
    assert!(t1.starts_with("1 00005U 00000A   00179.78495062  .00000000  00000-0  00000-0 0  999"));
    assert!(t2.starts_with("2 00005 "));
    assert_eq!(t1.len(), 69);
    assert_eq!(t2.len(), 69);
    assert!(
        crate::orbital_state::OrbitalState::from_tle(&l1.replace("4753", "4754"), l2, None)
            .is_err()
    );
}

// Earth-centered geometric DE421 positions [m] at UTC epochs, from skyfield 1.55
// (`(planets[body] - planets["earth"]).at(ts.utc(...))`), which agrees with a
// direct jplephem 2.24 evaluation at the same TDB to 3e-5 m.
// Columns: UTC Julian date, Sun position, Moon position.
const REFERENCE_BODY_POSITIONS: [(f64, [f64; 3], [f64; 3]); 5] = [
    // 2000-01-01 12:00:00 UTC
    (
        2451545.0,
        [26500945939.68152, -132757095281.54182, -57556578789.70814],
        [-291567077.19938827, -266759581.68177307, -76121826.45191997],
    ),
    // 2015-06-30 18:00:00 UTC
    (
        2457204.25,
        [-22285898657.654213, 138029481012.1382, 59838149107.21806],
        [-58343186.8047826, -356029118.214339, -119190499.97474998],
    ),
    // 2020-03-20 03:45:00 UTC
    (
        2458928.65625,
        [148985362475.2461, -656327978.8272297, -285229385.91299105],
        [273436922.1352041, -258089786.05053458, -135914068.99482548],
    ),
    // 2024-10-02 18:45:00 UTC
    (
        2460586.28125,
        [-147556178069.057, -23193103374.585884, -10053007870.017498],
        [-400717181.7148328, -61853935.99290773, -29230344.619490206],
    ),
    // 2030-12-21 06:00:00 UTC
    (
        2462856.75,
        [-2651219005.301361, -135010952420.00002, -58523358776.15565],
        [-278614822.4926819, -211377848.77574444, -107956429.93348092],
    ),
];
// One f64 step of a TDB Julian date is 40 microseconds: 1.2 m of Sun motion and
// 0.04 m of Moon motion. Evaluating at UTC instead of TDB moves the Sun by about
// 2000 km and the Moon by about 70 km.
const SUN_TOLERANCE_M: f64 = 10.0;
const MOON_TOLERANCE_M: f64 = 1.0;
// TDB - UTC at JD 2451545.0 UTC (skyfield): 32 leap seconds + 32.184 s - 0.1 ms.
const TDB_JD: f64 = 2451545.0 + 64.18390426 / 86400.0;

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

#[test]
fn pure_rust_body_position_queries_tdb_and_returns_meters() {
    let orbit = crate::orbital_state::OrbitalState::new_cartesian(None, None, 2451545.0).unwrap();
    let position = orbit
        .body_position(2, |body_id, tdb_jd| {
            Ok::<_, ()>([body_id as f64, tdb_jd, 0.0])
        })
        .unwrap();
    assert_eq!(position[0], 2000.0);
    assert!((position[1] - 1000.0 * TDB_JD).abs() < 1e-6);
    assert_eq!(position[2], 0.0);
    assert_eq!(
        orbit.body_position(0, |_, _| Err::<[f64; 3], _>("no kernel")),
        Err(crate::orbital_state::BodyPositionError::Ephemeris(
            "no kernel"
        ))
    );
    let before_utc =
        crate::orbital_state::OrbitalState::new_cartesian(None, None, 2400000.5).unwrap();
    assert!(matches!(
        before_utc.body_position(0, |_, _| Ok::<_, ()>([0.0; 3])),
        Err(crate::orbital_state::BodyPositionError::Epoch(_))
    ));
}

#[test]
fn to_keplerian_python_method() {
    Python::attach(|py| {
        let orbit =
            OrbitalState::from_keplerian(py, 7.2e6, 0.3, 1.1, 4.0, 2.2, 5.9, 1.0, None).unwrap();
        let (a, e, _, _, _, nu) = orbit.to_keplerian(MU).unwrap();
        assert!(close(a, 7.2e6, 1e-12) && close(e, 0.3, 1e-12));
        assert!(angle_error(nu, 5.9) < 1e-10);
        let p = vec![7e6, 0.0, 0.0].into_py_any(py).unwrap();
        let v = vec![3e3, 0.0, 0.0].into_py_any(py).unwrap();
        let radial = OrbitalState::from_cartesian(py, p.bind(py), v.bind(py), 1.0, None).unwrap();
        assert!(radial.to_keplerian(MU).is_err());
    });
}

#[test]
fn pure_rust_de421_body_positions_match_skyfield_in_meters() {
    let kernel = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../kernels/environment/ephemeris/de421/de421.bsp");
    let ephemeris = ephemeris_native::NativeEphemeris::from_path(&kernel).unwrap();
    for (julian_date, sun, moon) in REFERENCE_BODY_POSITIONS {
        let orbit =
            crate::orbital_state::OrbitalState::new_cartesian(None, None, julian_date).unwrap();
        let query = |body_id, tdb_jd| ephemeris.position_km(body_id, tdb_jd);
        assert!(distance(orbit.body_position(0, query).unwrap(), sun) < SUN_TOLERANCE_M);
        assert!(distance(orbit.body_position(2, query).unwrap(), moon) < MOON_TOLERANCE_M);
        assert_eq!(orbit.body_position(1, query).unwrap(), [0.0; 3]);
    }
}
