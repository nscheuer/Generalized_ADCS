use std::sync::Arc;

use nalgebra::DMatrix;

use super::allocator::{
    allocate_l2, allocate_linfinity, allocate_lp, allocate_qp, allocate_qpg, allocate_qpw,
    desaturate_nullspace, Allocator, L2Allocator, ALLOC_L2, ALLOC_LP, ALLOC_QP, ALLOC_QPG,
    ALLOC_QPW,
};
use super::controller::{cross3, read_first_sensor_body, Controller, SensorConfig, CTRL_ATTITUDE};
use super::desaturation::{
    hogan_schaub_mtq_dump, hogan_schaub_u0, Desaturation, NoDesaturation, DESAT_HOGAN_SCHAUB,
};
use super::feedback::{
    mrp_feedback_linearized_step, quaternion_pd_step, Feedback, Mat3, FB_MRP_FEEDBACK_LINEARIZED,
    FB_QUATERNION_PD,
};
use super::feedforward::{passthrough_step, Feedforward, Passthrough, FF_PASSTHROUGH};

/// Whether `alloc_kind` allocates reaction wheels and magnetorquers jointly.
pub fn is_combined_allocator(alloc_kind: i32) -> bool {
    alloc_kind == ALLOC_LP
        || alloc_kind == ALLOC_QP
        || alloc_kind == ALLOC_QPW
        || alloc_kind == ALLOC_QPG
}

/// `alloc_param` is the allocator's parameter (`Allocator::to_params()[0]`): the QPW
/// perpendicular-to-parallel weight ratio or the QPG `gamma`.
#[allow(clippy::too_many_arguments)]
pub fn step(
    q: [f64; 4],
    omega: [f64; 3],
    q_goal: [f64; 4],
    w_goal: [f64; 3],
    wheel_momenta: &[f64],
    total_inertia: &Mat3,
    bus_inertia: &Mat3,
    wheel_axes: &[[f64; 3]],
    wheel_max_torque: &[f64],
    a_pinv: &DMatrix<f64>,
    null_basis: &DMatrix<f64>,
    null_proj: &DMatrix<f64>,
    ff_kind: i32,
    fb_kind: i32,
    alloc_kind: i32,
    desat_kind: i32,
    kp: &Mat3,
    kd: &Mat3,
    desat_gain: f64,
    desat_target: f64,
    desat_mtq_gain: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    mtq_axes: &[[f64; 3]],
    mtq_pinv: &DMatrix<f64>,
    mtq_max_dipole: &[f64],
    wheel_commands: &mut [f64],
    dipole_commands: &mut [f64],
    alloc_param: f64,
) -> ([f64; 3], [f64; 4], [f64; 3], [f64; 3]) {
    let (q_d, w_d, w_d_dot, ff_torque) = if ff_kind == FF_PASSTHROUGH {
        passthrough_step(q_goal, w_goal, q)
    } else {
        (q, [0.0; 3], [0.0; 3], [0.0; 3])
    };

    let tau_c = if fb_kind == FB_MRP_FEEDBACK_LINEARIZED {
        mrp_feedback_linearized_step(
            q,
            omega,
            q_d,
            w_d,
            w_d_dot,
            ff_torque,
            wheel_momenta,
            total_inertia,
            bus_inertia,
            wheel_axes,
            kp,
            kd,
        )
    } else if fb_kind == FB_QUATERNION_PD {
        quaternion_pd_step(
            q,
            omega,
            q_d,
            w_d,
            ff_torque,
            wheel_momenta,
            total_inertia,
            wheel_axes,
            kp,
            kd,
        )
    } else {
        ff_torque
    };

    if !is_combined_allocator(alloc_kind)
        && (wheel_commands.is_empty() || !wheel_max_torque.iter().any(|&v| v > 0.0))
    {
        wheel_commands.fill(0.0);
        dipole_commands.fill(0.0);
        return (ff_torque, q_d, w_d, tau_c);
    }

    let u_0 = if desat_kind == DESAT_HOGAN_SCHAUB {
        hogan_schaub_mtq_dump(
            wheel_momenta,
            wheel_axes,
            desat_mtq_gain,
            desat_target,
            readings,
            sensor_config,
            mtq_pinv,
            mtq_max_dipole,
            dipole_commands,
        );
        hogan_schaub_u0(wheel_momenta, desat_gain, desat_target)
    } else {
        dipole_commands.fill(0.0);
        vec![0.0; wheel_commands.len()]
    };

    let mtq_dump_active =
        desat_kind == DESAT_HOGAN_SCHAUB && desat_mtq_gain > 0.0 && !dipole_commands.is_empty();
    let (ok_mag, b_body) = if is_combined_allocator(alloc_kind) || mtq_dump_active {
        let (ok, b_raw) = read_first_sensor_body(1, readings, sensor_config);
        (ok, if ok { b_raw } else { [0.0; 3] })
    } else {
        (false, [0.0; 3])
    };

    let tau_rw_req = if mtq_dump_active && ok_mag {
        let mut m_cmd_body = [0.0; 3];
        for (i, &d) in dipole_commands.iter().enumerate() {
            m_cmd_body[0] += mtq_axes[i][0] * d;
            m_cmd_body[1] += mtq_axes[i][1] * d;
            m_cmd_body[2] += mtq_axes[i][2] * d;
        }
        let tau_mtq = cross3(m_cmd_body, b_body);
        [
            tau_c[0] - tau_mtq[0],
            tau_c[1] - tau_mtq[1],
            tau_c[2] - tau_mtq[2],
        ]
    } else {
        tau_c
    };

    if is_combined_allocator(alloc_kind) {
        let a_rw = DMatrix::from_fn(3, wheel_axes.len(), |r, c| wheel_axes[c][r]);
        let a_mtq = if mtq_dump_active {
            DMatrix::zeros(3, 0)
        } else {
            DMatrix::from_fn(3, mtq_axes.len(), |r, c| mtq_axes[c][r])
        };
        let mtq_max_alloc: &[f64] = if mtq_dump_active { &[] } else { mtq_max_dipole };
        let (u_rw_raw, u_mtq) = if alloc_kind == ALLOC_LP {
            allocate_lp(
                tau_rw_req,
                &a_rw,
                &a_mtq,
                b_body,
                wheel_max_torque,
                mtq_max_alloc,
            )
        } else if alloc_kind == ALLOC_QPW {
            allocate_qpw(
                tau_rw_req,
                &a_rw,
                &a_mtq,
                b_body,
                wheel_max_torque,
                mtq_max_alloc,
                1.0,
                alloc_param,
            )
        } else if alloc_kind == ALLOC_QPG {
            allocate_qpg(
                tau_rw_req,
                &a_rw,
                &a_mtq,
                b_body,
                wheel_max_torque,
                mtq_max_alloc,
                omega,
                alloc_param,
            )
        } else {
            allocate_qp(
                tau_rw_req,
                &a_rw,
                &a_mtq,
                b_body,
                wheel_max_torque,
                mtq_max_alloc,
            )
        };
        let u_rw = if desat_kind == DESAT_HOGAN_SCHAUB {
            desaturate_nullspace(u_rw_raw, null_basis, null_proj, &u_0, wheel_max_torque)
        } else {
            u_rw_raw
        };
        for (dst, &src) in wheel_commands.iter_mut().zip(u_rw.iter()) {
            *dst = src;
        }
        if !mtq_dump_active {
            for (dst, &src) in dipole_commands.iter_mut().zip(u_mtq.iter()) {
                *dst = src;
            }
        }
    } else if alloc_kind == ALLOC_L2 {
        let u_rw = allocate_l2(tau_rw_req, a_pinv, null_proj, &u_0, wheel_max_torque);
        wheel_commands.copy_from_slice(&u_rw);
    } else {
        let u_rw = allocate_linfinity(
            tau_rw_req,
            a_pinv,
            null_basis,
            null_proj,
            &u_0,
            wheel_max_torque,
        );
        wheel_commands.copy_from_slice(&u_rw);
    };

    (ff_torque, q_d, w_d, tau_c)
}

#[derive(Clone)]
pub struct AttitudeController {
    pub feedback: Arc<dyn Feedback>,
    pub feedforward: Arc<dyn Feedforward>,
    pub allocator: Arc<dyn Allocator>,
    pub desaturation: Arc<dyn Desaturation>,
}

impl AttitudeController {
    pub fn new(
        feedback: Arc<dyn Feedback>,
        feedforward: Option<Arc<dyn Feedforward>>,
        allocator: Option<Arc<dyn Allocator>>,
        desaturation: Option<Arc<dyn Desaturation>>,
    ) -> Self {
        Self {
            feedback,
            feedforward: feedforward.unwrap_or_else(|| Arc::new(Passthrough)),
            allocator: allocator.unwrap_or_else(|| Arc::new(L2Allocator)),
            desaturation: desaturation.unwrap_or_else(|| Arc::new(NoDesaturation)),
        }
    }
}

impl Controller for AttitudeController {
    fn kind(&self) -> i32 {
        CTRL_ATTITUDE
    }

    fn feedback_matrices(&self) -> Option<(Mat3, Mat3)> {
        Some(self.feedback.to_matrices())
    }

    fn validate_sensors(&self, _sensor_types: &[&str]) -> Result<(), String> {
        Ok(())
    }

    fn to_params(&self) -> Vec<f64> {
        let desat_p = self.desaturation.to_params();
        vec![
            f64::from(self.feedforward.kind()),
            f64::from(self.feedback.kind()),
            f64::from(self.allocator.kind()),
            f64::from(self.desaturation.kind()),
            desat_p[0],
            desat_p[1],
            desat_p[2],
            self.allocator.to_params()[0],
        ]
    }
}
