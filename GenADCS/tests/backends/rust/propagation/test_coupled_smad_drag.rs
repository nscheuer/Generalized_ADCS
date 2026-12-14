//! The native coupled derivative with the SMAD atmosphere selected must apply
//! the flat-plate drag acceleration computed here by hand from the table
//! density (6.15e-13 kg/m^3 at the 500 km node).
use crate::{derivative_vec, Runtime};

#[test]
fn coupled_derivative_applies_smad_drag() {
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mu = 3.986_004_418e14;
    let runtime = Runtime {
        mu,
        radius: 6_378_137.0,
        mass: 1.0,
        inertia: eye,
        inverse_inertia: eye,
        zonals: vec![0.0; 5],
        normals: vec![[0.0, 0.0, 1.0]],
        arms: vec![[0.0; 3]],
        areas: vec![1.0],
        drag_coefficients: vec![2.0],
        optical_coefficients: vec![[0.0; 3]],
        dipole: [0.0; 3],
        sentman: None,
        space_weather: Default::default(),
        body_disturbances: crate::BodyDisturbances::default(),
        drag_force: true,
        drag_torque: false,
        srp_force: false,
        srp_torque: false,
        gravity_gradient: false,
        third_body: false,
        atmosphere: atmosphere_native::NativeAtmosphere::Smad(atmosphere_native::SmadTable::new()),
        ephemeris: None,
        magnetic: None,
        wheel_axes: Vec::new(),
        wheel_inertias: Vec::new(),
        inverse_bus_inertia: eye,
        wheel_commands: Vec::new(),
        wheel_max_momentum: Vec::new(),
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
    };
    let r = (6378.1363 + 500.0) * 1000.0;
    let v = (mu / r).sqrt();
    let y = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, r, 0.0, 0.0, 0.0, 0.0, v];
    let dy = derivative_vec(&y, 2_451_545.0, &runtime).unwrap();

    let v_rel = [0.0, -7.2921150e-5 * r, v];
    let speed = (v_rel[1] * v_rel[1] + v_rel[2] * v_rel[2]).sqrt();
    let k = -0.5 * 6.15e-13 * speed * 1.0 * 2.0 * (v_rel[2] / speed);
    let expected = [-mu / (r * r), k * v_rel[1], k * v_rel[2]];
    let drag_norm = k.abs() * speed;
    for i in 0..3 {
        assert!(
            (dy[10 + i] - expected[i]).abs() <= 1e-9 * drag_norm,
            "axis {i}"
        );
    }
}
