use nalgebra::DMatrix;

use super::controller::{
    allocate_dipoles, cross3, magnetic_attitude_error, mat3_vec, read_first_sensor_body,
    Controller, SensorConfig, CTRL_WISNIEWSKI_PD,
};
use super::feedback::{finite_gain_matrix, GainInput, Mat3};

#[allow(clippy::too_many_arguments)]
pub fn step(
    q: [f64; 4],
    omega: [f64; 3],
    q_goal: [f64; 4],
    w_goal: [f64; 3],
    kp: &Mat3,
    kd: &Mat3,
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
    let b_norm = (b_body[0] * b_body[0] + b_body[1] * b_body[1] + b_body[2] * b_body[2]).sqrt();
    if b_norm <= 1e-9 {
        dipole_commands.fill(0.0);
        return [f64::NAN; 3];
    }

    let b_hat = [b_body[0] / b_norm, b_body[1] / b_norm, b_body[2] / b_norm];
    let (e_q, w_e) = magnetic_attitude_error(q, omega, q_goal, w_goal);
    let kp_eq = mat3_vec(kp, e_q);
    let kd_we = mat3_vec(kd, w_e);
    let mut feedback = [
        -kp_eq[0] - kd_we[0],
        -kp_eq[1] - kd_we[1],
        -kp_eq[2] - kd_we[2],
    ];
    if let Some(torque) = gyro_torque {
        for (value, increment) in feedback.iter_mut().zip(torque) {
            *value += increment / b_norm;
        }
    }
    let dipole_body = cross3(b_hat, feedback);
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
    // The unit-field cross product takes A m². Report the full request in N m.
    feedback.map(|value| b_norm * value)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WisniewskiPD {
    pub kp: Mat3,
    pub kd: Mat3,
    pub gyro_compensation: bool,
}

impl WisniewskiPD {
    pub fn new(kp: GainInput, kd: GainInput) -> Result<Self, String> {
        let kp_mat = finite_gain_matrix(kp, "kp")?;
        let kd_mat = finite_gain_matrix(kd, "kd")?;
        Ok(Self {
            kp: kp_mat,
            kd: kd_mat,
            gyro_compensation: false,
        })
    }
}

impl Controller for WisniewskiPD {
    fn kind(&self) -> i32 {
        CTRL_WISNIEWSKI_PD
    }

    fn validate_sensors(&self, sensor_types: &[&str]) -> Result<(), String> {
        if !sensor_types.contains(&"Magnetometer") {
            return Err(
                "WisniewskiPD controller requires a Magnetometer onboard the satellite".into(),
            );
        }
        Ok(())
    }

    fn to_params(&self) -> Vec<f64> {
        vec![0.0, f64::from(self.gyro_compensation)]
    }

    fn feedback_matrices(&self) -> Option<(Mat3, Mat3)> {
        Some((self.kp, self.kd))
    }
}
