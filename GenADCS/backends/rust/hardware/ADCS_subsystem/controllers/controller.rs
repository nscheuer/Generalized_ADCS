use math_native::{conjugate_native, multiply_native, quaternion_to_dcm_native};
use nalgebra::DMatrix;

pub use crate::estimator::attitude_estimator::attitude_mekf::SensorConfig;

pub use crate::runtime_codes::{
    CTRL_ATTITUDE, CTRL_BCROSS, CTRL_BDOT, CTRL_CUSTOM, CTRL_LOVERA, CTRL_MAGSPIN, CTRL_NONE,
    CTRL_WISNIEWSKI, CTRL_WISNIEWSKI_PD,
};

/// Logged values. Wheel and dipole commands are written separately in place.
#[derive(Clone, Copy, Debug)]
pub struct ControllerOutput {
    pub feedforward_torque: [f64; 3],
    pub feedforward_attitude: [f64; 4],
    pub feedforward_rate: [f64; 3],
    pub reference_torque: [f64; 3],
}

impl ControllerOutput {
    pub(super) fn without_feedforward(
        attitude: [f64; 4],
        rate: [f64; 3],
        reference_torque: [f64; 3],
    ) -> Self {
        Self {
            feedforward_torque: [f64::NAN; 3],
            feedforward_attitude: attitude,
            feedforward_rate: rate,
            reference_torque,
        }
    }
}

pub(super) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn mat3_vec(m: &super::feedback::Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Keep cancelling pairs together in the scalar of target * conjugate(current).
pub(super) fn feedback_quaternion(target: [f64; 4], current: [f64; 4]) -> [f64; 4] {
    let mut error = multiply_native(target, conjugate_native(current));
    error[0] = (target[0] * current[0] + target[1] * current[1])
        + (target[2] * current[2] + target[3] * current[3]);
    error
}

/// At a half-turn choose the largest component positive, breaking ties X, Y, Z.
pub(super) fn half_turn_axis(axis: [f64; 3]) -> [f64; 3] {
    let mut pivot = 0;
    for i in 1..3 {
        if axis[i].abs() > axis[pivot].abs() {
            pivot = i;
        }
    }
    if axis[pivot] < 0.0 {
        axis.map(|x| -x)
    } else {
        axis
    }
}

pub fn magnetic_attitude_error(
    q: [f64; 4],
    omega: [f64; 3],
    q_goal: [f64; 4],
    w_goal: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let e_q = if q_goal.iter().any(|v| v.is_nan()) {
        [0.0; 3]
    } else {
        let mut q_err = feedback_quaternion(q, q_goal);
        if q_err[0] < 0.0 {
            q_err = [-q_err[0], -q_err[1], -q_err[2], -q_err[3]];
        }
        let axis = [-q_err[1], -q_err[2], -q_err[3]];
        if q_err[0] == 0.0 {
            half_turn_axis(axis)
        } else {
            axis
        }
    };
    let w_e = if w_goal.iter().any(|v| v.is_nan()) {
        omega
    } else {
        [
            omega[0] - w_goal[0],
            omega[1] - w_goal[1],
            omega[2] - w_goal[2],
        ]
    };
    (e_q, w_e)
}

pub fn read_first_sensor_body(
    target_code: i64,
    readings: &[f64],
    sensor_config: &SensorConfig,
) -> (bool, [f64; 3]) {
    for i in 0..sensor_config.code.len() {
        if sensor_config.code[i] == target_code && sensor_config.enabled[i] {
            let off = sensor_config.offsets[i];
            if off + 3 <= readings.len() {
                let raw = [readings[off], readings[off + 1], readings[off + 2]];
                if !raw[0].is_nan() && !raw[1].is_nan() && !raw[2].is_nan() {
                    let dcm = quaternion_to_dcm_native(sensor_config.orientation[i]);
                    let dcm_t = dcm.transpose();
                    let body = [
                        dcm_t[(0, 0)] * raw[0] + dcm_t[(0, 1)] * raw[1] + dcm_t[(0, 2)] * raw[2],
                        dcm_t[(1, 0)] * raw[0] + dcm_t[(1, 1)] * raw[1] + dcm_t[(1, 2)] * raw[2],
                        dcm_t[(2, 0)] * raw[0] + dcm_t[(2, 1)] * raw[1] + dcm_t[(2, 2)] * raw[2],
                    ];
                    return (true, body);
                }
            }
        }
    }
    (false, [0.0; 3])
}

pub fn allocate_dipoles(
    dipole_body: [f64; 3],
    mtq_pinv: &DMatrix<f64>,
    mtq_max_dipole: &[f64],
    dipole_commands: &mut [f64],
) {
    for i in 0..dipole_commands.len() {
        let mut cmd = mtq_pinv[(i, 0)] * dipole_body[0]
            + mtq_pinv[(i, 1)] * dipole_body[1]
            + mtq_pinv[(i, 2)] * dipole_body[2];
        let limit = mtq_max_dipole[i];
        if cmd > limit {
            cmd = limit;
        } else if cmd < -limit {
            cmd = -limit;
        }
        dipole_commands[i] = cmd;
    }
}

pub trait Controller: Send + Sync {
    fn kind(&self) -> i32;
    fn validate_sensors(&self, sensor_types: &[&str]) -> Result<(), String>;
    fn to_params(&self) -> Vec<f64>;
    fn feedback_matrices(&self) -> Option<(super::feedback::Mat3, super::feedback::Mat3)> {
        None
    }
    /// Per-wheel desaturation targets for `n_wheels` wheels, if this controller has any.
    fn desaturation_targets(&self, _n_wheels: usize) -> Result<Option<Vec<f64>>, String> {
        Ok(None)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoController;

impl Controller for NoController {
    fn kind(&self) -> i32 {
        CTRL_NONE
    }

    fn validate_sensors(&self, _sensor_types: &[&str]) -> Result<(), String> {
        Ok(())
    }

    fn to_params(&self) -> Vec<f64> {
        vec![0.0]
    }
}
