//! Native SMAD atmosphere checks against the published table (GenADCS 0.2.2,
//! from Wertz and Larson, Space Mission Analysis and Design, 3rd ed.) and
//! values computed by hand: ln(rho) is linear between nodes, so an interval
//! midpoint has the geometric mean of its node densities, and each 50 km
//! above 1000 km multiplies the density by 2.86/3.78.
use super::*;

const NODES: [(f64, f64); 25] = [
    (0.0, 1.2),
    (100.0, 5.69e-7),
    (150.0, 2.02e-9),
    (175.0, 7.66e-10),
    (200.0, 2.90e-10),
    (225.0, 1.46e-10),
    (250.0, 7.30e-11),
    (275.0, 4.10e-11),
    (300.0, 2.30e-11),
    (325.0, 1.38e-11),
    (350.0, 8.33e-12),
    (375.0, 5.24e-12),
    (400.0, 3.29e-12),
    (450.0, 1.39e-12),
    (500.0, 6.15e-13),
    (550.0, 2.84e-13),
    (600.0, 1.37e-13),
    (650.0, 6.87e-14),
    (700.0, 3.63e-14),
    (750.0, 2.02e-14),
    (800.0, 1.21e-14),
    (850.0, 7.69e-15),
    (900.0, 5.24e-15),
    (950.0, 3.78e-15),
    (1000.0, 2.86e-15),
];

fn close(actual: f64, expected: f64, rtol: f64) -> bool {
    (actual - expected).abs() <= rtol * expected.abs()
}

#[test]
fn smad_density_matches_table_nodes() {
    let table = SmadTable::new();
    for (altitude, density) in NODES {
        assert!(
            close(table.density_altitude(altitude), density, 1e-13),
            "{altitude} km"
        );
    }
}

#[test]
fn smad_interpolation_clamp_and_extrapolation_match_hand_values() {
    let table = SmadTable::new();
    assert!(close(
        table.density_altitude(125.0),
        (5.69e-7_f64 * 2.02e-9).sqrt(),
        1e-12
    ));
    assert!(close(
        table.density_altitude(425.0),
        (3.29e-12_f64 * 1.39e-12).sqrt(),
        1e-12
    ));
    assert!(close(
        table.density_altitude(410.0),
        3.29e-12 * (1.39e-12_f64 / 3.29e-12).powf(0.2),
        1e-12
    ));
    assert!(close(table.density_altitude(-10.0), 1.2, 1e-15));
    assert!(close(
        table.density_altitude(1100.0),
        2.86e-15 * (2.86_f64 / 3.78).powi(2),
        1e-12
    ));
}

#[test]
fn smad_density_strictly_decreases() {
    let table = SmadTable::new();
    let mut previous = table.density_altitude(0.0);
    for i in 1..=4000 {
        let current = table.density_altitude(0.5 * i as f64);
        assert!(current < previous);
        previous = current;
    }
}

#[test]
fn smad_position_uses_spherical_altitude_and_native_selection() {
    let table = SmadTable::new();
    let r = (6378.1363 + 400.0) * 1000.0;
    assert!(close(table.density_inertial([0.0, r, 0.0]), 3.29e-12, 1e-9));
    let selected = NativeAtmosphere::Smad(table.clone());
    assert_eq!(
        selected.density([r, 0.0, 0.0], 2_451_545.0).unwrap(),
        selected.density([r, 0.0, 0.0], 2_460_000.5).unwrap()
    );
    assert_eq!(NativeAtmosphere::default(), NativeAtmosphere::Nrlmsise);
}

#[test]
fn smad_custom_tables_follow_0_2_2_validation() {
    let custom =
        SmadTable::from_tables(vec![0.0, 500.0, 1000.0], vec![1e-9, 1e-12, 1e-13]).unwrap();
    assert!(close(
        custom.density_altitude(250.0),
        (1e-9_f64 * 1e-12).sqrt(),
        1e-12
    ));
    assert!(close(custom.density_altitude(1500.0), 1e-14, 1e-12));
    for rho in [vec![1e-9, 1e-12, 1e-12], vec![1e-9, 1e-12, 1e-11]] {
        let error = SmadTable::from_tables(vec![0.0, 500.0, 1000.0], rho).unwrap_err();
        assert!(error.contains("decrease"));
    }
    for (altitude, rho) in [
        (vec![0.0, 600.0, 500.0], vec![1e-9, 1e-12, 1e-13]),
        (vec![-1.0, 500.0, 1000.0], vec![1e-9, 1e-12, 1e-13]),
        (vec![0.0, 500.0, 1000.0], vec![1e-9, 0.0, 1e-13]),
        (vec![0.0, 500.0], vec![1e-9, 1e-12, 1e-13]),
        (vec![0.0], vec![1e-9]),
        (vec![0.0, f64::NAN, 1000.0], vec![1e-9, 1e-12, 1e-13]),
    ] {
        let error = SmadTable::from_tables(altitude, rho).unwrap_err();
        assert!(error.contains("strictly ordered"));
    }
}
