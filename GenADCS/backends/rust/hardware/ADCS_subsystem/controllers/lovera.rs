use nalgebra::DMatrix;

use super::controller::{
    allocate_dipoles, cross3, magnetic_attitude_error, mat3_vec, read_first_sensor_body,
    Controller, SensorConfig, CTRL_LOVERA,
};
use super::feedback::{to_gain_matrix, GainInput, Mat3};

#[allow(clippy::too_many_arguments)]
pub fn step(
    q: [f64; 4],
    omega: [f64; 3],
    q_goal: [f64; 4],
    w_goal: [f64; 3],
    kp: &Mat3,
    kd: &Mat3,
    epsilon: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    mtq_pinv: &DMatrix<f64>,
    mtq_max_dipole: &[f64],
    dipole_commands: &mut [f64],
) -> [f64; 3] {
    step_with_gyro(
        q,
        omega,
        q_goal,
        w_goal,
        kp,
        kd,
        epsilon,
        readings,
        sensor_config,
        mtq_pinv,
        mtq_max_dipole,
        dipole_commands,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_with_gyro(
    q: [f64; 4],
    omega: [f64; 3],
    q_goal: [f64; 4],
    w_goal: [f64; 3],
    kp: &Mat3,
    kd: &Mat3,
    epsilon: f64,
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
    let kp_eq = mat3_vec(kp, e_q);
    let kd_we = mat3_vec(kd, w_e);
    let eps2 = epsilon * epsilon;
    let mut tau_des = [
        -(eps2 * kp_eq[0]) - epsilon * kd_we[0],
        -(eps2 * kp_eq[1]) - epsilon * kd_we[1],
        -(eps2 * kp_eq[2]) - epsilon * kd_we[2],
    ];
    if let Some(torque) = gyro_torque {
        for (value, increment) in tau_des.iter_mut().zip(torque) {
            *value += increment;
        }
    }
    let cross = cross3(b_body, tau_des);
    let dipole_body = [cross[0] / b_sq, cross[1] / b_sq, cross[2] / b_sq];
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
    tau_des
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lovera {
    pub kp: Mat3,
    pub kd: Mat3,
    pub gyro_compensation: bool,
    pub epsilon: f64,
}

impl Lovera {
    pub fn new(kp: GainInput, kd: GainInput, epsilon: f64) -> Result<Self, String> {
        let kp_mat = to_gain_matrix(kp, "kp", true)?;
        let kd_mat = to_gain_matrix(kd, "kd", false)?;
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err("Lovera epsilon must be finite and positive".into());
        }
        Ok(Self {
            kp: kp_mat,
            kd: kd_mat,
            gyro_compensation: false,
            epsilon,
        })
    }
}

impl Controller for Lovera {
    fn kind(&self) -> i32 {
        CTRL_LOVERA
    }

    fn validate_sensors(&self, sensor_types: &[&str]) -> Result<(), String> {
        if !sensor_types.contains(&"Magnetometer") {
            return Err(
                "Lovera controller requires a Magnetometer onboard the satellite".into(),
            );
        }
        Ok(())
    }

    fn to_params(&self) -> Vec<f64> {
        vec![self.epsilon, f64::from(self.gyro_compensation)]
    }

    fn feedback_matrices(&self) -> Option<(Mat3, Mat3)> {
        Some((self.kp, self.kd))
    }
}
