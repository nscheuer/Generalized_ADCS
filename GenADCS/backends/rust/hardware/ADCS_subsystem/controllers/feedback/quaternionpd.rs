use math_native::{cross3, qnormalize_native};

use super::feedback::{finite_gain_matrix, Feedback, GainInput, Mat3, FB_QUATERNION_PD};

fn mat3_vec(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[allow(clippy::too_many_arguments)]
pub fn quaternion_pd_step(
    q: [f64; 4],
    omega: [f64; 3],
    q_d: [f64; 4],
    omega_d: [f64; 3],
    ff_torque: [f64; 3],
    wheel_momenta: &[f64],
    total_inertia: &Mat3,
    wheel_axes: &[[f64; 3]],
    kp: &Mat3,
    kd: &Mat3,
) -> [f64; 3] {
    let mut q_err = qnormalize_native(super::super::controller::feedback_quaternion(q_d, q))
        .unwrap_or([1.0, 0.0, 0.0, 0.0]);
    if q_err[0] < 0.0 {
        q_err = [-q_err[0], -q_err[1], -q_err[2], -q_err[3]];
    }
    let mut q_e = [q_err[1], q_err[2], q_err[3]];
    if q_err[0] == 0.0 {
        q_e = super::super::controller::half_turn_axis(q_e);
    }
    let omega_e = [
        omega[0] - omega_d[0],
        omega[1] - omega_d[1],
        omega[2] - omega_d[2],
    ];

    let mut angular_momentum = mat3_vec(total_inertia, omega);
    for (axis, &h) in wheel_axes.iter().zip(wheel_momenta.iter()) {
        angular_momentum[0] += axis[0] * h;
        angular_momentum[1] += axis[1] * h;
        angular_momentum[2] += axis[2] * h;
    }

    let kp_qe = mat3_vec(kp, q_e);
    let kd_we = mat3_vec(kd, omega_e);
    let gyro = cross3(omega, angular_momentum);
    [
        -kp_qe[0] - kd_we[0] + gyro[0] + ff_torque[0],
        -kp_qe[1] - kd_we[1] + gyro[1] + ff_torque[1],
        -kp_qe[2] - kd_we[2] + gyro[2] + ff_torque[2],
    ]
}

#[derive(Clone, Debug, PartialEq)]
pub struct QuaternionPD {
    pub kp: Mat3,
    pub kd: Mat3,
}

impl QuaternionPD {
    pub fn new(kp: impl Into<GainInput>, kd: impl Into<GainInput>) -> Result<Self, String> {
        let kp_mat = finite_gain_matrix(kp.into(), "kp")?;
        let kd_mat = finite_gain_matrix(kd.into(), "kd")?;
        Ok(Self {
            kp: kp_mat,
            kd: kd_mat,
        })
    }
}

impl Feedback for QuaternionPD {
    fn kind(&self) -> i32 {
        FB_QUATERNION_PD
    }

    fn to_matrices(&self) -> (Mat3, Mat3) {
        (self.kp, self.kd)
    }
}
