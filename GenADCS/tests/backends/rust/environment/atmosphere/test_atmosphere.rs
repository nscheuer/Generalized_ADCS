use super::*;
use pyo3::IntoPyObjectExt;

#[test]
fn corotating_velocity_matches_rigid_rotation_and_custom_rate() {
    let position = [7_000_000.0, 0.0, 0.0];
    let velocity = native_corotation(position);
    assert_eq!(velocity[0], 0.0);
    assert!((velocity[1] - 7.2921150e-5 * position[0]).abs() < 1e-12);
    assert_eq!(velocity[2], 0.0);

    let custom = [4.0, 5.0, 6.0];
    let p = [1.0, 2.0, 3.0];
    let cross = [
        custom[1] * p[2] - custom[2] * p[1],
        custom[2] * p[0] - custom[0] * p[2],
        custom[0] * p[1] - custom[1] * p[0],
    ];
    Python::attach(|py| {
        let py_position = p.into_py_any(py).unwrap();
        let actual =
            co_rotating_atmosphere_velocity(py, py_position.bind(py), 0.0, Some(custom)).unwrap();
        let actual: Vec<f64> = actual
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        for i in 0..3 {
            assert!((actual[i] - cross[i]).abs() < 1e-14);
        }
    });
}

#[test]
fn nrlmsise_density_is_realistic_and_decreases_with_altitude() {
    let epoch = 2_458_849.5;
    let low = native_density([6_778_137.0, 0.0, 0.0], epoch).unwrap();
    let high = native_density([7_000_000.0, 0.0, 0.0], epoch).unwrap();
    assert!(
        low.is_finite() && 1e-13 < low && low < 1e-9,
        "density={low}"
    );
    assert!(low > high && high > 0.0, "low={low}, high={high}");
}

#[test]
fn nrlmsise_rejects_invalid_ap_history() {
    Python::attach(|py| {
        let module = PyModule::new(py, "_atmosphere").unwrap();
        _atmosphere(py, &module).unwrap();
        let model = module.getattr("NRLMSISE00").unwrap().call0().unwrap();
        let position = vec![6_778_137.0, 0.0, 0.0];
        let ap = vec![1.0; 6];
        let result = model.call_method1(
            "density",
            (position, 2_458_849.5, 150.0, 150.0, 4.0, true, ap),
        );
        assert!(result.is_err());
    });
}

#[test]
fn generic_atmospheric_density_is_explicitly_unimplemented() {
    Python::attach(|py| {
        let position = vec![7_000_000.0, 0.0, 0.0].into_py_any(py).unwrap();
        let error = atmospheric_density(py, position.bind(py), 2_451_545.0).unwrap_err();
        assert!(error.is_instance_of::<pyo3::exceptions::PyNotImplementedError>(py));
    });
}

#[test]
fn nrlmsise_density_at_the_32_5_km_node_matches_upstream_c() {
    // Upstream C release 20190709 ("fix output at 32.5 km"), compiled on its
    // own: gtd7 total mass density, kg/m^3.
    let density = density_geodetic(172, 29000.0, 32.5, 60.0, -70.0, 150.0, 150.0, 4.0, false);
    assert!((density / 1.334577126224269e-02 - 1.0).abs() < 1e-9, "density={density}");
}

// Storm-time mode against pymsis 0.13 (NRLMSISE-00 Fortran) from
// tests/conformance/environment/atmosphere/generate_ap_history_literals.py:
// day of year, seconds, lat, lon, altitude [km], Ap history, GCRS position
// [m], UTC JD, density with the history and with daily Ap = 4 only [kg/m^3].
#[allow(clippy::type_complexity)]
const PYMSIS_AP_HISTORY: [(i32, f64, f64, f64, f64, [f64; 7], [f64; 3], f64, f64, f64); 5] = [
    (
        132,
        10800.0,
        -30.0,
        150.0,
        400.0,
        [271.0, 400.0, 300.0, 207.0, 111.0, 94.0, 12.0],
        [2559633.0919012995, 5283741.145451556, -3376608.813494586],
        2460441.625,
        1.1284743972606037e-11,
        5.505197860078415e-12,
    ),
    (
        132,
        66600.0,
        60.0,
        -100.0,
        300.0,
        [271.0, 236.0, 179.0, 300.0, 400.0, 180.0, 40.0],
        [2286869.526026495, 2456857.3345273365, 5754830.091675646],
        2460442.2708333335,
        6.119824091932458e-11,
        3.0110934579052895e-11,
    ),
    (
        64,
        21600.0,
        10.0,
        -60.0,
        550.0,
        [9.0, 4.0, 7.0, 15.0, 27.0, 48.0, 80.0],
        [-6666970.745591898, -1440198.6172737388, 1211422.584314069],
        2460373.75,
        2.5182454862701653e-13,
        1.9576563135316472e-13,
    ),
    (
        218,
        82800.0,
        51.6,
        200.0,
        400.0,
        [30.0, 2.0, 5.0, 12.0, 39.0, 67.0, 22.0],
        [-3203052.145076938, 2730435.6344002266, 5296318.858603175],
        2460528.4583333335,
        4.681952308488446e-12,
        4.2600875084508605e-12,
    ),
    (
        213,
        43200.0,
        -51.6,
        20.0,
        200.0,
        [100.0; 7],
        [-3532157.9508696278, 2090820.376152999, -5123684.317842673],
        2460523.0,
        3.250863467307852e-10,
        2.6397481422968383e-10,
    ),
];

#[test]
fn ap_history_density_matches_pymsis_storm_time_mode() {
    for (doy, seconds, lat, lon, altitude, history, position, jd, storm, quiet) in PYMSIS_AP_HISTORY
    {
        let with_history = evaluate_geodetic(
            doy, seconds, altitude, lat, lon, 150.0, 150.0, 4.0, history, true,
        );
        let daily = evaluate_geodetic(
            doy, seconds, altitude, lat, lon, 150.0, 150.0, 4.0, [-1.0; 7], true,
        );
        // The port differs from pymsis's Fortran by about 2e-6.
        assert!((with_history / storm - 1.0).abs() < 1e-5, "{with_history} vs {storm}");
        assert!((daily / quiet - 1.0).abs() < 1e-5, "{daily} vs {quiet}");
        // The inertial entry point locates the point with the backend's own
        // Earth-orientation model, hence the looser bound.
        let inertial = density_inertial(position, jd, 150.0, 150.0, 4.0, history, true).unwrap();
        assert!((inertial / storm - 1.0).abs() < 5e-3, "{inertial} vs {storm}");
    }
}
