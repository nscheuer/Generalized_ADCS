//! Sentman drag in the coupled equations of motion.
//!
//! The expected force and torque per unit density are printed by
//! GenADCS/tests/conformance/dynamics/drag_model/generate_sentman_literals.py from
//! numerical quadrature of the drifting-Maxwellian fluxes (independent of
//! the code under test). The density comes from the backend's NRLMSISE-00,
//! which is not under test here. Over the pole the co-rotating atmosphere is
//! at rest, so the body-frame flow is the inertial velocity, +x at 7600 m/s.
use crate::sentman_kernel::SentmanParameters;
use crate::{derivative_vec, Runtime, SentmanDrag};

const FORCE_PER_DENSITY: [f64; 3] = [-5919571.052978202, -341024.9386386077, -450303.1070067019];
const TORQUE_PER_DENSITY: [f64; 3] = [-74073.86667168344, -303030.3299575403, 866332.9708087894];
const JD: f64 = 2_451_545.0;

fn runtime(sentman: Option<SentmanDrag>, drag: bool) -> Runtime {
    let inertia = [[0.03, 0.0, 0.0], [0.0, 0.035, 0.0], [0.0, 0.0, 0.02]];
    let inverse = [[1.0 / 0.03, 0.0, 0.0], [0.0, 1.0 / 0.035, 0.0], [0.0, 0.0, 1.0 / 0.02]];
    Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 4.0,
        inertia,
        inverse_inertia: inverse,
        zonals: Vec::new(),
        normals: vec![
            [1.0, 0.0, 0.0],
            [0.6, 0.0, 0.8],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.48, 0.6, 0.64],
        ],
        arms: vec![
            [0.1, 0.0, 0.0],
            [0.05, 0.02, 0.1],
            [0.0, 0.1, -0.05],
            [-0.1, 0.01, 0.0],
            [0.2, 0.3, 0.1],
        ],
        areas: vec![0.03, 0.02, 0.03, 0.03, 0.1],
        drag_coefficients: vec![2.2; 5],
        optical_coefficients: vec![[0.0, 0.0, 1.0]; 5],
        dipole: [0.0; 3],
        atmosphere: atmosphere_native::NativeAtmosphere::default(),
        space_weather: Default::default(),
        body_disturbances: crate::BodyDisturbances::default(),
        drag_force: drag,
        drag_torque: drag,
        sentman,
        srp_force: false,
        srp_torque: false,
        gravity_gradient: false,
        third_body: false,
        ephemeris: None,
        magnetic: None,
        wheel_axes: Vec::new(),
        wheel_inertias: Vec::new(),
        inverse_bus_inertia: inverse,
        wheel_commands: Vec::new(),
        wheel_max_momentum: Vec::new(),
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
    }
}

fn state() -> Vec<f64> {
    vec![1.0, 0.0, 0.0, 0.0, 0.01, -0.02, 0.03, 0.0, 0.0, 6_778_137.0, 7600.0, 0.0, 0.0]
}

#[test]
fn derivative_uses_the_sentman_force_and_torque() {
    let sentman = SentmanDrag {
        force: true,
        torque: true,
        parameters: SentmanParameters::default(),
    };
    let with = derivative_vec(&state(), JD, &runtime(Some(sentman), true)).unwrap();
    let without = derivative_vec(&state(), JD, &runtime(None, false)).unwrap();
    let y = state();
    let density = atmosphere_native::native_density([y[7], y[8], y[9]], JD).unwrap();
    assert!(density > 0.0);
    let inertia = [0.03, 0.035, 0.02];
    let w = [y[4], y[5], y[6]];
    let h = [inertia[0] * w[0], inertia[1] * w[1], inertia[2] * w[2]];
    let gyro = [w[1] * h[2] - w[2] * h[1], w[2] * h[0] - w[0] * h[2], w[0] * h[1] - w[1] * h[0]];
    for i in 0..3 {
        let expected_rate = (density * TORQUE_PER_DENSITY[i] - gyro[i]) / inertia[i];
        assert!((with[4 + i] - expected_rate).abs() <= 1e-11 * expected_rate.abs().max(1e-12));
        let expected_accel = density * FORCE_PER_DENSITY[i] / 4.0;
        let accel = with[10 + i] - without[10 + i];
        assert!((accel - expected_accel).abs() <= 1e-9 * (density * FORCE_PER_DENSITY[0] / 4.0).abs());
    }
}

#[test]
fn sentman_torque_with_projected_area_force() {
    let mixed = SentmanDrag {
        force: false,
        torque: true,
        parameters: SentmanParameters::default(),
    };
    let with = derivative_vec(&state(), JD, &runtime(Some(mixed), true)).unwrap();
    let projected = derivative_vec(&state(), JD, &runtime(None, true)).unwrap();
    // The force is still projected-area drag; the torque is Sentman.
    assert_eq!(&with[10..13], &projected[10..13]);
    assert_ne!(&with[4..7], &projected[4..7]);
}

#[test]
fn invalid_sentman_parameters_fail_validation() {
    let bad = SentmanDrag {
        force: true,
        torque: true,
        parameters: SentmanParameters {
            accommodation: 2.0,
            ..SentmanParameters::default()
        },
    };
    assert!(runtime(Some(bad), true).validate().is_err());
    assert!(derivative_vec(&state(), JD, &runtime(Some(bad), true)).is_err());
}
