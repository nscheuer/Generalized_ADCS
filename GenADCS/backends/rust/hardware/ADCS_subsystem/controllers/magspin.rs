use math_native::quaternion_to_dcm_native;
use nalgebra::DMatrix;

use super::controller::{
    allocate_dipoles, cross3, mat3_vec, read_first_sensor_body, Controller, SensorConfig,
    CTRL_MAGSPIN,
};
use super::feedback::Mat3;

#[allow(clippy::too_many_arguments)]
pub fn step(
    q: [f64; 4],
    omega: [f64; 3],
    q_goal: [f64; 4],
    inertia: &Mat3,
    axis: [f64; 3],
    target_momentum: f64,
    tol_ss: f64,
    tol_p: f64,
    k: f64,
    max_dipole: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    mtq_pinv: &DMatrix<f64>,
    mtq_max_dipole: &[f64],
    dipole_commands: &mut [f64],
) -> [f64; 3] {
    step_with_goal_axis(
        q,
        omega,
        q_goal,
        inertia,
        axis,
        target_momentum,
        tol_ss,
        tol_p,
        k,
        max_dipole,
        readings,
        sensor_config,
        mtq_pinv,
        mtq_max_dipole,
        dipole_commands,
        [0.0, 0.0, 1.0],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_with_goal_axis(
    q: [f64; 4],
    omega: [f64; 3],
    q_goal: [f64; 4],
    inertia: &Mat3,
    axis: [f64; 3],
    target_momentum: f64,
    tol_ss: f64,
    tol_p: f64,
    k: f64,
    max_dipole: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    mtq_pinv: &DMatrix<f64>,
    mtq_max_dipole: &[f64],
    dipole_commands: &mut [f64],
    goal_axis: [f64; 3],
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

    if q_goal.iter().any(|v| v.is_nan()) {
        dipole_commands.fill(0.0);
        return [f64::NAN; 3];
    }

    // Recover the target from the goal boresight, independently of the spin axis.
    let dcm_goal = quaternion_to_dcm_native(q_goal);
    let target_inertial: [f64; 3] = std::array::from_fn(|j| {
        dcm_goal[(0, j)] * goal_axis[0]
            + dcm_goal[(1, j)] * goal_axis[1]
            + dcm_goal[(2, j)] * goal_axis[2]
    });
    let dcm_q = quaternion_to_dcm_native(q);
    let target_body = [
        dcm_q[(0, 0)] * target_inertial[0]
            + dcm_q[(0, 1)] * target_inertial[1]
            + dcm_q[(0, 2)] * target_inertial[2],
        dcm_q[(1, 0)] * target_inertial[0]
            + dcm_q[(1, 1)] * target_inertial[1]
            + dcm_q[(1, 2)] * target_inertial[2],
        dcm_q[(2, 0)] * target_inertial[0]
            + dcm_q[(2, 1)] * target_inertial[1]
            + dcm_q[(2, 2)] * target_inertial[2],
    ];
    let target_norm = (target_body[0] * target_body[0]
        + target_body[1] * target_body[1]
        + target_body[2] * target_body[2])
        .sqrt();
    if target_norm <= 1e-12 {
        dipole_commands.fill(0.0);
        return [f64::NAN; 3];
    }
    let s = [
        target_body[0] / target_norm,
        target_body[1] / target_norm,
        target_body[2] / target_norm,
    ];

    let h = mat3_vec(inertia, omega);
    let h_norm = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    let h_bar = [
        axis[0] * target_momentum,
        axis[1] * target_momentum,
        axis[2] * target_momentum,
    ];

    let err_ss_vec = [
        axis[0] - h[0] / target_momentum,
        axis[1] - h[1] / target_momentum,
        axis[2] - h[2] / target_momentum,
    ];
    let e_ss = (err_ss_vec[0] * err_ss_vec[0]
        + err_ss_vec[1] * err_ss_vec[1]
        + err_ss_vec[2] * err_ss_vec[2])
        .sqrt();

    let e_p = if h_norm > 1e-12 {
        let err_p_vec = [s[0] - h[0] / h_norm, s[1] - h[1] / h_norm, s[2] - h[2] / h_norm];
        (err_p_vec[0] * err_p_vec[0] + err_p_vec[1] * err_p_vec[1] + err_p_vec[2] * err_p_vec[2])
            .sqrt()
    } else {
        f64::INFINITY
    };

    let mu_raw = if e_ss > tol_ss {
        cross3(b_body, [h_bar[0] - h[0], h_bar[1] - h[1], h_bar[2] - h[2]])
    } else if e_p > tol_p {
        cross3(
            b_body,
            [
                s[0] * h_norm - h[0],
                s[1] * h_norm - h[1],
                s[2] * h_norm - h[2],
            ],
        )
    } else {
        dipole_commands.fill(0.0);
        return [0.0; 3];
    };

    let mu_raw_norm =
        (mu_raw[0] * mu_raw[0] + mu_raw[1] * mu_raw[1] + mu_raw[2] * mu_raw[2]).sqrt();
    if mu_raw_norm <= 1e-18 {
        dipole_commands.fill(0.0);
        return [0.0; 3];
    }

    let mut mu_limit = max_dipole;
    if mu_limit <= 0.0 {
        for &m in mtq_max_dipole {
            if m > mu_limit {
                mu_limit = m;
            }
        }
    }

    let alpha = if k.is_infinite() {
        1.0
    } else {
        (k * mu_raw_norm / target_momentum).tanh()
    };

    let scale = mu_limit * alpha / mu_raw_norm;
    let dipole_body = [mu_raw[0] * scale, mu_raw[1] * scale, mu_raw[2] * scale];
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
    cross3(dipole_body, b_body)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagSpin {
    pub axis: [f64; 3],
    pub target_momentum: f64,
    pub tol_ss: f64,
    pub tol_p: f64,
    pub k: f64,
    pub max_dipole: Option<f64>,
    pub axis_unit: [f64; 3],
}

impl MagSpin {
    pub fn new(
        axis: [f64; 3],
        target_momentum: f64,
        tol_ss: f64,
        tol_p: f64,
        k: f64,
        max_dipole: Option<f64>,
    ) -> Result<Self, String> {
        if !axis.iter().all(|v| v.is_finite()) {
            return Err("MagSpin axis must be a finite 3-vector".into());
        }
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if norm <= 0.0 {
            return Err("MagSpin axis must be non-zero".into());
        }
        let axis_unit = [axis[0] / norm, axis[1] / norm, axis[2] / norm];

        if !target_momentum.is_finite() || target_momentum <= 0.0 {
            return Err("MagSpin target_momentum must be finite and positive".into());
        }
        if !tol_ss.is_finite() || tol_ss <= 0.0 {
            return Err("MagSpin tol_ss must be finite and positive".into());
        }
        if !tol_p.is_finite() || tol_p <= 0.0 {
            return Err("MagSpin tol_p must be finite and positive".into());
        }
        if k.is_nan() || k <= 0.0 {
            return Err("MagSpin k must be positive (or inf)".into());
        }
        if let Some(m) = max_dipole {
            if !m.is_finite() || m <= 0.0 {
                return Err("MagSpin max_dipole must be finite and positive".into());
            }
        }

        Ok(Self {
            axis,
            target_momentum,
            tol_ss,
            tol_p,
            k,
            max_dipole,
            axis_unit,
        })
    }
}

impl Controller for MagSpin {
    fn kind(&self) -> i32 {
        CTRL_MAGSPIN
    }

    fn validate_sensors(&self, sensor_types: &[&str]) -> Result<(), String> {
        if !sensor_types.contains(&"Magnetometer") {
            return Err(
                "MagSpin controller requires a Magnetometer onboard the satellite".into(),
            );
        }
        Ok(())
    }

    fn to_params(&self) -> Vec<f64> {
        vec![
            self.axis_unit[0],
            self.axis_unit[1],
            self.axis_unit[2],
            self.target_momentum,
            self.tol_ss,
            self.tol_p,
            self.k,
            self.max_dipole.unwrap_or(-1.0),
        ]
    }
}
