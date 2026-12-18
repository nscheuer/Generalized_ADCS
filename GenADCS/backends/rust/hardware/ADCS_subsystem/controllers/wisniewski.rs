//! Wisniewski (1998) sliding-mode magnetorquer-only law of GenADCS 0.2.2.

use nalgebra::DMatrix;

use super::controller::{
    allocate_dipoles, cross3, magnetic_attitude_error, mat3_vec, read_first_sensor_body,
    Controller, SensorConfig, CTRL_WISNIEWSKI,
};
use super::feedback::{finite_gain_matrix, GainInput, Mat3};

/// Write the commanded dipole (A m²) and return the requested torque (N m).
///
/// `s = J w_e + Lq e_q`, `tau = J (w x w_e) - Lq de_q/dt - Ls s` with
/// `de_q/dt = 0.5 (e_0 w_e + e_q x w_e)`, and `m = (B x tau) / |B|^2`.
#[allow(clippy::too_many_arguments)]
pub fn step(
    q: [f64; 4],
    omega: [f64; 3],
    q_goal: [f64; 4],
    w_goal: [f64; 3],
    lambda_s: &Mat3,
    lambda_q: &Mat3,
    inertia: &Mat3,
    readings: &[f64],
    sensor_config: &SensorConfig,
    mtq_pinv: &DMatrix<f64>,
    mtq_max_dipole: &[f64],
    dipole_commands: &mut [f64],
    gyro_torque: Option<[f64; 3]>,
) -> [f64; 3] {
    let (ok_mag, b_body) = read_first_sensor_body(1, readings, sensor_config);
    if !ok_mag {
        dipole_commands.fill(0.0);
        return [f64::NAN; 3];
    }
    let b_sq = b_body[0] * b_body[0] + b_body[1] * b_body[1] + b_body[2] * b_body[2];
    if b_sq <= 1e-18 {
        dipole_commands.fill(0.0);
        return [f64::NAN; 3];
    }

    let (e_q, w_e) = magnetic_attitude_error(q, omega, q_goal, w_goal);
    // Sliding surface s = J w_e + Lambda_q e_q.
    let j_we = mat3_vec(inertia, w_e);
    let lq_eq = mat3_vec(lambda_q, e_q);
    let surface = [j_we[0] + lq_eq[0], j_we[1] + lq_eq[1], j_we[2] + lq_eq[2]];
    // Vector part of the error quaternion rate, 0.5 (e_0 I + [e_q x]) w_e.
    let e_sq = e_q[0] * e_q[0] + e_q[1] * e_q[1] + e_q[2] * e_q[2];
    let e_0 = (1.0 - e_sq).max(0.0).sqrt();
    let e_cross_w = cross3(e_q, w_e);
    let e_q_dot = [
        0.5 * (e_0 * w_e[0] + e_cross_w[0]),
        0.5 * (e_0 * w_e[1] + e_cross_w[1]),
        0.5 * (e_0 * w_e[2] + e_cross_w[2]),
    ];
    let frame = mat3_vec(inertia, cross3(omega, w_e));
    let rate_term = mat3_vec(lambda_q, e_q_dot);
    let sliding = mat3_vec(lambda_s, surface);
    let mut tau_des = [
        frame[0] - rate_term[0] - sliding[0],
        frame[1] - rate_term[1] - sliding[1],
        frame[2] - rate_term[2] - sliding[2],
    ];
    if let Some(torque) = gyro_torque {
        for (value, increment) in tau_des.iter_mut().zip(torque) {
            *value += increment;
        }
    }
    let b_cross_tau = cross3(b_body, tau_des);
    let dipole_body = [
        b_cross_tau[0] / b_sq,
        b_cross_tau[1] / b_sq,
        b_cross_tau[2] / b_sq,
    ];
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
    tau_des
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wisniewski {
    pub lambda_s: Mat3,
    pub lambda_q: Mat3,
    pub gyro_compensation: bool,
}

impl Wisniewski {
    pub fn new(lambda_s: GainInput, lambda_q: GainInput) -> Result<Self, String> {
        Ok(Self {
            lambda_s: finite_gain_matrix(lambda_s, "lambda_s")?,
            lambda_q: finite_gain_matrix(lambda_q, "lambda_q")?,
            gyro_compensation: false,
        })
    }
}

impl Controller for Wisniewski {
    fn kind(&self) -> i32 {
        CTRL_WISNIEWSKI
    }

    fn validate_sensors(&self, sensor_types: &[&str]) -> Result<(), String> {
        if !sensor_types.contains(&"Magnetometer") {
            return Err(
                "Wisniewski controller requires a Magnetometer onboard the satellite".into(),
            );
        }
        Ok(())
    }

    fn to_params(&self) -> Vec<f64> {
        vec![0.0, f64::from(self.gyro_compensation)]
    }

    /// The table keeps `lambda_s` in the kp slot and `lambda_q` in the kd slot.
    fn feedback_matrices(&self) -> Option<(Mat3, Mat3)> {
        Some((self.lambda_s, self.lambda_q))
    }
}
