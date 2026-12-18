//! Native tests of the Sentman free-molecular drag kernel and its erf/erfc.
//!
//! Expected panel forces and erf values are printed by
//! GenADCS/tests/conformance/dynamics/drag_model/generate_sentman_literals.py: the
//! forces from numerical quadrature of the drifting-Maxwellian fluxes (no erf
//! closed form, no GenADCS code), the erf table from a 60-digit Taylor series.
//! Plate: normal +z, area 2 m^2, density 1e-11 kg/m^3, 7600 m/s at the stated
//! incidence in the x-z plane, T_inf 900 K, T_wall 300 K, alpha 0.93, 16 amu.
use super::drag_model::projected_area::projected_area_drag;
use super::drag_model::sentman::*;

fn close(a: [f64; 3], b: [f64; 3], rtol: f64) -> bool {
    let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    let n = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    d <= rtol * n
}

fn incidence(degrees: f64) -> [f64; 3] {
    let a = degrees.to_radians();
    [7600.0 * a.sin(), 0.0, 7600.0 * a.cos()]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 0.0];
const NORMAL: [[f64; 3]; 1] = [[0.0, 0.0, 1.0]];
const ARM: [[f64; 3]; 1] = [[0.3, -0.2, 0.5]];
const AREA: [f64; 1] = [2.0];

#[test]
fn erf_and_erfc_match_high_precision_table() {
    let table = [
        (0.0, 0.0, 1.0),
        (0.25, 0.27632639016823696, 0.7236736098317631),
        (0.5, 0.5204998778130465, 0.4795001221869535),
        (1.0, 0.8427007929497149, 0.15729920705028513),
        (2.0, 0.9953222650189527, 0.004677734981047266),
        (3.0, 0.9999779095030014, 2.209049699858544e-05),
        (5.0, 0.9999999999984626, 1.537459794428035e-12),
        (-2.0, -0.9953222650189527, 1.9953222650189528),
    ];
    for (x, erf_x, erfc_x) in table {
        assert!(
            (erf(x) - erf_x).abs() <= 4e-16 * erf_x.abs(),
            "erf({x}) = {}",
            erf(x)
        );
        assert!(
            (erfc(x) - erfc_x).abs() <= 1e-15 * erfc_x,
            "erfc({x}) = {}",
            erfc(x)
        );
    }
    assert_eq!(erfc(30.0), 0.0);
    assert_eq!(erfc(-30.0), 2.0);
    assert!(erf(f64::NAN).is_nan());
}

#[test]
fn panel_forces_and_torques_match_quadrature_reference() {
    let p = SentmanParameters::default();
    assert_eq!(
        (
            p.gas_temperature,
            p.wall_temperature,
            p.accommodation,
            p.molecular_mass_amu
        ),
        (900.0, 300.0, 0.93, 16.0)
    );
    let cases = [
        (0.0, [0.0, 0.0, -0.0013693593389751833]),
        (30.0, [-0.0005002162732258916, 0.0, -0.001053120595629143]),
        (60.0, [-0.0005002162734362537, 0.0, -0.000400556554747748]),
        (
            90.0,
            [-4.1469806579556264e-05, 0.0, -1.2029072995459008e-05],
        ),
    ];
    for (degrees, expected) in cases {
        let (force, torque) = sentman_drag(
            incidence(degrees),
            IDENTITY,
            1e-11,
            &NORMAL,
            Some(&ARM),
            &AREA,
            &p,
        )
        .unwrap();
        assert!(close(force, expected, 1e-12), "force at {degrees} deg");
        assert!(
            close(torque, cross(ARM[0], expected), 1e-12),
            "torque at {degrees} deg"
        );
    }
}

#[test]
fn coefficients_match_closed_forms_and_limits() {
    let p = SentmanParameters::default();
    let s = sentman_speed_ratio(7600.0, 900.0, 16.0);
    let vre = sentman_reemission_ratio(7600.0, 300.0, 0.93, 16.0).unwrap();
    let expected_s = 7600.0 / (2.0f64 * 1.380649e-23 * 900.0 / (16.0 * 1.66053906660e-27)).sqrt();
    assert!((s - expected_s).abs() < 1e-12);
    let sqrt_pi = std::f64::consts::PI.sqrt();
    // Ram face: C_D = 2 + 1/S^2 + sqrt(pi) v_re/V, C_L = 0.
    let (cd, cl) = sentman_coefficients(incidence(0.0), &NORMAL, &p).unwrap();
    assert!((cd[0] - (2.0 + 1.0 / (s * s) + sqrt_pi * vre)).abs() < 1e-14);
    assert_eq!(cl[0], 0.0);
    // Edge-on: C_D = 1/(S sqrt(pi)), C_L = 1/(2 S^2) + v_re/(2 V S).
    let (cd, cl) = sentman_coefficients([7600.0, 0.0, 0.0], &NORMAL, &p).unwrap();
    assert!((cd[0] - 1.0 / (s * sqrt_pi)).abs() < 1e-15);
    assert!((cl[0] - (0.5 / (s * s) + 0.5 * vre / s)).abs() < 1e-15);
    // Edge-on floor grows as sqrt(T_inf).
    let floor = |t: f64| {
        let q = SentmanParameters {
            gas_temperature: t,
            ..p
        };
        sentman_coefficients([7600.0, 0.0, 0.0], &NORMAL, &q)
            .unwrap()
            .0[0]
    };
    assert!((floor(1500.0) / floor(600.0) - (1500.0f64 / 600.0).sqrt()).abs() < 1e-14);
    // Back face shadowed; zero density and zero speed give zero.
    let force = |v: [f64; 3], rho: f64| {
        sentman_drag(v, IDENTITY, rho, &NORMAL, Some(&ARM), &AREA, &p).unwrap()
    };
    let ram = force(incidence(0.0), 1e-11).0;
    let back = force(incidence(180.0), 1e-11).0;
    assert!(back.iter().map(|x| x * x).sum::<f64>().sqrt() < 1e-12 * ram[2].abs());
    assert_eq!(force(incidence(30.0), 0.0), ([0.0; 3], [0.0; 3]));
    assert_eq!(force([0.0; 3], 1e-11), ([0.0; 3], [0.0; 3]));
}

#[test]
fn cold_beam_equals_projected_area_with_cd_two() {
    let normals = [
        [0.0, 0.0, 1.0],
        [0.6, 0.8, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -0.8, 0.6],
    ];
    let arms = [
        [0.1, 0.0, 0.2],
        [0.0, -0.3, 0.1],
        [0.2, 0.2, 0.0],
        [-0.1, 0.1, 0.3],
    ];
    let areas = [0.5, 1.0, 0.25, 2.0];
    let cold = SentmanParameters {
        gas_temperature: 1e-12,
        wall_temperature: 0.0,
        accommodation: 1.0,
        molecular_mass_amu: 16.0,
    };
    let n = (0.9f64 * 0.9 + 0.2 * 0.2 + 0.3 * 0.3 + 0.25 * 0.25).sqrt();
    let q = [0.9 / n, 0.2 / n, -0.3 / n, 0.25 / n];
    let v = [3000.0, -5000.0, 4500.0];
    let (fs, ts) = sentman_drag(v, q, 1e-11, &normals, Some(&arms), &areas, &cold).unwrap();
    let (fp, tp) =
        projected_area_drag(v, q, 1e-11, &normals, Some(&arms), &areas, &[2.0; 4]).unwrap();
    assert!(close(fs, fp, 1e-13));
    assert!(close(ts, tp, 1e-13));
}

#[test]
fn invalid_parameters_and_panels_are_rejected() {
    let p = SentmanParameters::default();
    for bad in [
        SentmanParameters {
            accommodation: 1.5,
            ..p
        },
        SentmanParameters {
            gas_temperature: 0.0,
            ..p
        },
        SentmanParameters {
            wall_temperature: -1.0,
            ..p
        },
        SentmanParameters {
            molecular_mass_amu: 0.0,
            ..p
        },
        SentmanParameters {
            gas_temperature: f64::NAN,
            ..p
        },
    ] {
        assert!(bad.validate().is_err());
        assert!(sentman_coefficients([0.0, 0.0, 7600.0], &NORMAL, &bad).is_err());
    }
    let two = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
    assert!(sentman_face_forces([0.0, 0.0, 7600.0], 1e-11, &two, &AREA, &p).is_err());
    // A non-finite state passes through as NaN, as in the Python and C++
    // kernels and in projected-area drag; only the parameters are checked.
    let (force, _) = sentman_drag(
        [f64::NAN, 0.0, 0.0],
        IDENTITY,
        1e-11,
        &NORMAL,
        None,
        &AREA,
        &p,
    )
    .unwrap();
    assert!(force.iter().all(|v| v.is_nan()));
}

#[test]
fn reemission_ratio_small_speed_and_invalid_speeds() {
    let small_speed: f64 = 0.5;
    let mass = 16.0 * 1.66053906660e-27;
    let expected = (0.5
        * (1.0 + 0.93 * (4.0 * 1.380649e-23 * 300.0 / (mass * small_speed * small_speed) - 1.0)))
        .sqrt();
    let got = sentman_reemission_ratio(small_speed, 300.0, 0.93, 16.0).unwrap();
    assert!((got - expected).abs() <= 1e-15 * expected);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(sentman_reemission_ratio(bad, 300.0, 0.93, 16.0).is_err());
    }
}
