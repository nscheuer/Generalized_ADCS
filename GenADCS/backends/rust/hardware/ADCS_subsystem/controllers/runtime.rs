use std::sync::Arc;

use nalgebra::DMatrix;

use super::allocator::{ALLOC_LP, ALLOC_QP};
use super::attitude_controller::{step as attitude_step, AttitudeController};
use super::bcross::step as bcross_step;
use super::bdot::{step as bdot_step, BDotMemory};
use super::controller::{
    Controller, ControllerOutput, NoController, SensorConfig, CTRL_ATTITUDE, CTRL_BCROSS,
    CTRL_BDOT, CTRL_LOVERA, CTRL_MAGSPIN, CTRL_NONE, CTRL_WISNIEWSKI, CTRL_WISNIEWSKI_PD,
};
use super::desaturation::DESAT_HOGAN_SCHAUB;
use super::feedback::Mat3;
use super::lovera::step_with_gyro as lovera_step;
use super::magspin::step_with_goal_axis as magspin_step;
use super::wisniewski::step as wisniewski_step;
use super::wisniewski_pd::step_with_gyro as wisniewski_pd_step;

pub use crate::runtime_codes::CTRL_PARAM_WIDTH;

// One-sided Jacobi SVD of A^T (only three columns). The dynamic nalgebra
// SVD can lose the singular vectors of symmetric actuator pyramids with a
// repeated singular value. Rotating the columns directly also avoids squaring
// the condition number of nearly parallel axes in a normal-equations solve.
fn axis_svd(a: &DMatrix<f64>) -> (DMatrix<f64>, DMatrix<f64>, [f64; 3]) {
    let scale = a.amax();
    let mut v = a.transpose();
    let mut u = DMatrix::identity(3, 3);
    if scale == 0.0 {
        return (v, u, [0.0; 3]);
    }
    v /= scale;
    // Maintain v = A^T u / scale until its columns are orthogonal.
    for _ in 0..32 {
        let mut changed = false;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let a = v.column(p).norm_squared();
            let b = v.column(q).norm_squared();
            let dot = v.column(p).dot(&v.column(q));
            if a.min(b) <= f64::EPSILON * f64::EPSILON
                || dot.abs() <= 4.0 * f64::EPSILON * a.sqrt() * b.sqrt()
            {
                continue;
            }
            let tau = (b - a) / (2.0 * dot);
            let t = tau.signum() / (tau.abs() + tau.hypot(1.0));
            let c = 1.0 / t.hypot(1.0);
            let s = t * c;
            for m in [&mut v, &mut u] {
                for i in 0..m.nrows() {
                    let (x, y) = (m[(i, p)], m[(i, q)]);
                    m[(i, p)] = c * x - s * y;
                    m[(i, q)] = s * x + c * y;
                }
            }
            changed = true;
        }
        if !changed {
            break;
        }
    }
    let mut sigma: [f64; 3] = std::array::from_fn(|j| {
        let norm = v.column(j).norm();
        if norm > 0.0 {
            v.column_mut(j).unscale_mut(norm);
        }
        norm * scale
    });
    // Order the three directions by decreasing singular value and keep
    // at most one singular direction per actuator.
    for (i, j) in [(0, 1), (1, 2), (0, 1)] {
        if sigma[i] < sigma[j] {
            sigma.swap(i, j);
            v.swap_columns(i, j);
            u.swap_columns(i, j);
        }
    }
    sigma[a.ncols().min(3)..].fill(0.0);
    (v, u, sigma)
}

fn compute_pinv_3xm(mat: &DMatrix<f64>) -> (DMatrix<f64>, DMatrix<f64>, usize, usize) {
    let (v, u, sigma) = axis_svd(mat);
    let mut pinv = DMatrix::zeros(mat.ncols(), 3);
    let tol = 1e-15 * mat.ncols().max(3) as f64 * sigma[0];
    for (j, s) in sigma.into_iter().enumerate() {
        if s > tol {
            pinv.ger(1.0 / s, &v.column(j), &u.column(j), 1.0);
        }
    }
    // As in Python and C++, the projector follows the pseudoinverse,
    // while the null basis uses a separate absolute rank cutoff.
    let retained = sigma.iter().filter(|&&s| s > tol).count();
    let rank = sigma.iter().filter(|&&s| s > 1e-12).count();
    (pinv, v, retained, rank)
}

fn compute_allocation_matrices(
    a_mat: &DMatrix<f64>,
) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>, usize) {
    let k = a_mat.ncols();
    let (pinv, v, retained, rank) = compute_pinv_3xm(a_mat);
    // I - V_r V_r^T = I - A^+ A without multiplying a possibly ill-conditioned
    // inverse back into A.
    let row_space = v.columns(0, retained);
    let null_proj = DMatrix::identity(k, k) - row_space * row_space.transpose();
    let null_dim = k - rank;
    // Complete the retained right vectors to a full orthogonal basis.
    let mut qt = DMatrix::identity(k, k);
    if rank != 0 && null_dim != 0 {
        v.columns(0, rank).into_owned().qr().q_tr_mul(&mut qt);
    }
    let null_basis = qt.rows(rank, null_dim).transpose();
    (pinv, null_proj, null_basis, null_dim)
}

#[derive(Clone)]
pub struct ControllerTable {
    pub kinds: Vec<i32>,
    pub params: Vec<[f64; CTRL_PARAM_WIDTH]>,
    pub kp: Vec<Mat3>,
    pub kd: Vec<Mat3>,
    pub objects: Vec<Arc<dyn Controller>>,
    pub attitude_controllers: Vec<Option<AttitudeController>>,
}

impl Default for ControllerTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ControllerTable {
    pub fn new() -> Self {
        Self {
            kinds: vec![CTRL_NONE],
            params: vec![[0.0; CTRL_PARAM_WIDTH]],
            kp: vec![[[0.0; 3]; 3]],
            kd: vec![[[0.0; 3]; 3]],
            objects: vec![Arc::new(NoController)],
            attitude_controllers: vec![None],
        }
    }

    pub fn register(&mut self, controller: Option<Arc<dyn Controller>>) -> usize {
        self.register_with_attitude(controller, None)
    }

    pub fn register_attitude(&mut self, controller: AttitudeController) -> usize {
        let arc: Arc<dyn Controller> = Arc::new(controller.clone());
        self.register_with_attitude(Some(arc), Some(controller))
    }

    fn register_with_attitude(
        &mut self,
        controller: Option<Arc<dyn Controller>>,
        attitude: Option<AttitudeController>,
    ) -> usize {
        let Some(ctrl) = controller else {
            return 0;
        };
        if ctrl.kind() == CTRL_NONE {
            return 0;
        }
        let mut p = [0.0; CTRL_PARAM_WIDTH];
        let raw = ctrl.to_params();
        let copy_len = raw.len().min(CTRL_PARAM_WIDTH);
        p[..copy_len].copy_from_slice(&raw[..copy_len]);

        let (kp_mat, kd_mat) = if let Some(ref att) = attitude {
            att.feedback.to_matrices()
        } else {
            ctrl.feedback_matrices()
                .unwrap_or(([[0.0; 3]; 3], [[0.0; 3]; 3]))
        };

        let idx = self.kinds.len();
        self.kinds.push(ctrl.kind());
        self.params.push(p);
        self.kp.push(kp_mat);
        self.kd.push(kd_mat);
        self.objects.push(ctrl);
        self.attitude_controllers.push(attitude);
        idx
    }
}

#[derive(Clone, Debug)]
pub struct ControllerRuntime {
    pub enabled: bool,
    pub kinds: Vec<i32>,
    pub params: Vec<[f64; CTRL_PARAM_WIDTH]>,
    pub kp: Vec<Mat3>,
    pub kd: Vec<Mat3>,
    pub mtq_axes: Vec<[f64; 3]>,
    pub mtq_max_dipole: Vec<f64>,
    pub mtq_pinv: DMatrix<f64>,
    pub wheel_axes: Vec<[f64; 3]>,
    pub wheel_max_torque: Vec<f64>,
    pub a_pinv: DMatrix<f64>,
    pub null_basis: DMatrix<f64>,
    pub null_dim: usize,
    pub null_proj: DMatrix<f64>,
    pub total_inertia: Mat3,
    pub bus_inertia: Mat3,
    /// Per-wheel desaturation targets, one row per registered controller.
    pub desat_targets: Vec<Vec<f64>>,
}

const MTQ_NEEDS_MAGNETOMETER: &str = "AttitudeController commands the magnetorquers (LP or QP \
     allocator, or HoganSchaubDesaturation with mtq_gain > 0) and requires a Magnetometer onboard \
     the satellite";

/// Reject an AttitudeController that commands magnetorquers without a magnetometer.
///
/// The LP and QP allocators and a HoganSchaub magnetic dump (`mtq_gain > 0`)
/// need the measured field. Without it they would silently command no dipole.
fn require_magnetometer_for_magnetorquers(
    tbl: &ControllerTable,
    sensor_types: &[&str],
    n_mtq: usize,
) -> Result<(), String> {
    if n_mtq == 0 || sensor_types.contains(&"Magnetometer") {
        return Ok(());
    }
    for (kind, p) in tbl.kinds.iter().zip(&tbl.params) {
        if *kind != CTRL_ATTITUDE {
            continue;
        }
        let alloc_kind = p[2] as i32;
        let uses_allocator = alloc_kind == ALLOC_LP || alloc_kind == ALLOC_QP;
        let uses_dump = p[3] as i32 == DESAT_HOGAN_SCHAUB && p[6] > 0.0;
        if uses_allocator || uses_dump {
            return Err(MTQ_NEEDS_MAGNETOMETER.into());
        }
    }
    Ok(())
}

pub fn prepare_controllers(
    controllers: &[Option<Arc<dyn Controller>>],
    sensor_types: &[&str],
    mtq_axes: Vec<[f64; 3]>,
    mtq_max_dipole: Vec<f64>,
    table: Option<&mut ControllerTable>,
    wheel_axes: Option<Vec<[f64; 3]>>,
    wheel_max_torque: Option<Vec<f64>>,
    total_inertia: Option<Mat3>,
    bus_inertia: Option<Mat3>,
) -> Result<ControllerRuntime, String> {
    let mut local_table = ControllerTable::new();
    let tbl = table.unwrap_or(&mut local_table);

    for ctrl in controllers {
        tbl.register(ctrl.clone());
    }
    for ctrl in &tbl.objects {
        ctrl.validate_sensors(sensor_types)?;
    }
    require_magnetometer_for_magnetorquers(tbl, sensor_types, mtq_axes.len())?;
    let enabled = tbl.kinds.iter().any(|&k| k != CTRL_NONE);

    let n_m = mtq_axes.len();
    let m_mat = if n_m > 0 {
        DMatrix::from_fn(3, n_m, |r, c| mtq_axes[c][r])
    } else {
        DMatrix::zeros(3, 0)
    };
    let (mtq_pinv, ..) = compute_pinv_3xm(&m_mat);

    let w_axes = wheel_axes.unwrap_or_default();
    let w_max_t = wheel_max_torque.unwrap_or_default();
    let n_w = w_axes.len();
    let mut null_basis = DMatrix::zeros(n_w, n_w);
    let (a_pinv, null_proj, null_dim) = if n_w > 0 {
        let a_mat = DMatrix::from_fn(3, n_w, |r, c| w_axes[c][r]);
        let (ap, np, active_nb, nd) = compute_allocation_matrices(&a_mat);
        if nd > 0 {
            null_basis.columns_mut(0, nd).copy_from(&active_nb);
        }
        (ap, np, nd)
    } else {
        (DMatrix::zeros(0, 3), DMatrix::zeros(0, 0), 0)
    };

    let t_iner = total_inertia.unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let b_iner = bus_inertia.unwrap_or(t_iner);

    let mut desat_targets = Vec::with_capacity(tbl.objects.len());
    for ctrl in &tbl.objects {
        desat_targets.push(ctrl.desaturation_targets(n_w)?.unwrap_or_else(|| vec![0.0; n_w]));
    }

    Ok(ControllerRuntime {
        enabled,
        kinds: tbl.kinds.clone(),
        params: tbl.params.clone(),
        kp: tbl.kp.clone(),
        kd: tbl.kd.clone(),
        mtq_axes,
        mtq_max_dipole,
        mtq_pinv,
        wheel_axes: w_axes,
        wheel_max_torque: w_max_t,
        a_pinv,
        null_basis,
        null_dim,
        null_proj,
        total_inertia: t_iner,
        bus_inertia: b_iner,
        desat_targets,
    })
}

/// Fail if any desaturation target exceeds its wheel's momentum limit: `|h*_i| <= h_max_i`.
pub fn validate_desaturation_targets(
    ctrl_rt: &ControllerRuntime,
    wheel_max_momentum: &[f64],
) -> Result<(), String> {
    for row in &ctrl_rt.desat_targets {
        if row.len() != wheel_max_momentum.len() {
            return Err(format!(
                "desaturation targets have {} entries but {} wheel momentum limits were given",
                row.len(),
                wheel_max_momentum.len()
            ));
        }
        for (w, (&t, &h_max)) in row.iter().zip(wheel_max_momentum).enumerate() {
            if t.abs() > h_max {
                return Err(format!(
                    "desaturation target {t} for wheel {w} exceeds its max_momentum {h_max}"
                ));
            }
        }
    }
    Ok(())
}

pub const CONTROLLER_WORK_SIZE: usize = BDotMemory::WIDTH;

pub fn init_controller_work() -> [f64; CONTROLLER_WORK_SIZE] {
    [0.0; CONTROLLER_WORK_SIZE]
}

pub fn sync_actuator_enable(
    rw_enabled: &[bool],
    mtq_enabled: &[bool],
    base_wheel_max: &[f64],
    base_mtq_max: &[f64],
    ctrl_rt: &mut ControllerRuntime,
    wheel_commands: &mut [f64],
    dipole_commands: &mut [f64],
) {
    let n_m = mtq_enabled.len();
    if n_m > 0 {
        let mut active_m_idx = Vec::with_capacity(n_m);
        for (i, &en) in mtq_enabled.iter().enumerate() {
            if en {
                ctrl_rt.mtq_max_dipole[i] = base_mtq_max[i];
                active_m_idx.push(i);
            } else {
                ctrl_rt.mtq_max_dipole[i] = 0.0;
                dipole_commands[i] = 0.0;
            }
        }
        ctrl_rt.mtq_pinv.fill(0.0);
        if !active_m_idx.is_empty() {
            let m_active = DMatrix::from_fn(3, active_m_idx.len(), |r, c| {
                ctrl_rt.mtq_axes[active_m_idx[c]][r]
            });
            let (m_pinv_active, ..) = compute_pinv_3xm(&m_active);
            for (c, &r_idx) in active_m_idx.iter().enumerate() {
                for j in 0..3 {
                    ctrl_rt.mtq_pinv[(r_idx, j)] = m_pinv_active[(c, j)];
                }
            }
        }
    }

    let n_w = rw_enabled.len();
    if n_w == 0 {
        return;
    }
    let mut active_w_idx = Vec::with_capacity(n_w);
    for (i, &en) in rw_enabled.iter().enumerate() {
        if en {
            ctrl_rt.wheel_max_torque[i] = base_wheel_max[i];
            active_w_idx.push(i);
        } else {
            ctrl_rt.wheel_max_torque[i] = 0.0;
            wheel_commands[i] = 0.0;
        }
    }

    ctrl_rt.a_pinv.fill(0.0);
    ctrl_rt.null_proj.fill(0.0);
    ctrl_rt.null_basis.fill(0.0);
    if active_w_idx.is_empty() {
        ctrl_rt.null_dim = 0;
        return;
    }

    let a_active = DMatrix::from_fn(3, active_w_idx.len(), |r, c| {
        ctrl_rt.wheel_axes[active_w_idx[c]][r]
    });
    let (a_pinv_act, null_proj_act, null_basis_act, null_dim_val) =
        compute_allocation_matrices(&a_active);
    ctrl_rt.null_dim = null_dim_val;
    for (j, &r) in active_w_idx.iter().enumerate() {
        for c in 0..3 {
            ctrl_rt.a_pinv[(r, c)] = a_pinv_act[(j, c)];
        }
        for (j2, &r2) in active_w_idx.iter().enumerate() {
            ctrl_rt.null_proj[(r, r2)] = null_proj_act[(j, j2)];
        }
        for c in 0..null_dim_val {
            ctrl_rt.null_basis[(r, c)] = null_basis_act[(j, c)];
        }
    }
}

pub fn step_controller(
    ctrl_idx: usize,
    dt_ctrl: f64,
    q: [f64; 4],
    omega: [f64; 3],
    q_goal: [f64; 4],
    w_goal: [f64; 3],
    wheel_momenta: &[f64],
    readings: &[f64],
    sensor_config: &SensorConfig,
    ctrl_rt: &ControllerRuntime,
    ctrl_work: &mut [f64],
    wheel_commands: &mut [f64],
    dipole_commands: &mut [f64],
) -> Result<ControllerOutput, String> {
    step_controller_with_goal_axis(
        ctrl_idx,
        dt_ctrl,
        q,
        omega,
        q_goal,
        w_goal,
        wheel_momenta,
        readings,
        sensor_config,
        ctrl_rt,
        ctrl_work,
        wheel_commands,
        dipole_commands,
        [0.0, 0.0, 1.0],
    )
}

pub fn step_controller_with_goal_axis(
    ctrl_idx: usize,
    dt_ctrl: f64,
    q: [f64; 4],
    omega: [f64; 3],
    q_goal: [f64; 4],
    w_goal: [f64; 3],
    wheel_momenta: &[f64],
    readings: &[f64],
    sensor_config: &SensorConfig,
    ctrl_rt: &ControllerRuntime,
    ctrl_work: &mut [f64],
    wheel_commands: &mut [f64],
    dipole_commands: &mut [f64],
    goal_axis: [f64; 3],
) -> Result<ControllerOutput, String> {
    let nan_q = [f64::NAN; 4];
    let nan_3 = [f64::NAN; 3];
    let Some(&kind) = ctrl_rt.kinds.get(ctrl_idx) else {
        return Ok(ControllerOutput::without_feedforward(nan_q, nan_3, nan_3));
    };

    if kind == CTRL_NONE {
        dipole_commands.fill(0.0);
        wheel_commands.fill(0.0);
        return Ok(ControllerOutput::without_feedforward(nan_q, nan_3, nan_3));
    }

    if kind == CTRL_BDOT {
        wheel_commands.fill(0.0);
        if !dipole_commands.is_empty() {
            bdot_step(
                ctrl_rt.params[ctrl_idx][0],
                dt_ctrl,
                readings,
                sensor_config,
                &ctrl_rt.mtq_pinv,
                &ctrl_rt.mtq_max_dipole,
                ctrl_work,
                dipole_commands,
            );
        }
        return Ok(ControllerOutput::without_feedforward(nan_q, nan_3, nan_3));
    }

    if kind == CTRL_BCROSS {
        wheel_commands.fill(0.0);
        if !dipole_commands.is_empty() {
            bcross_step(
                ctrl_rt.params[ctrl_idx][0],
                readings,
                sensor_config,
                &ctrl_rt.mtq_pinv,
                &ctrl_rt.mtq_max_dipole,
                dipole_commands,
            );
        }
        return Ok(ControllerOutput::without_feedforward(nan_q, nan_3, nan_3));
    }

    let gyro_torque = if matches!(kind, CTRL_LOVERA | CTRL_WISNIEWSKI | CTRL_WISNIEWSKI_PD)
        && ctrl_rt.params[ctrl_idx][1] != 0.0
    {
        let mut momentum = super::controller::mat3_vec(&ctrl_rt.total_inertia, omega);
        for (axis, &h) in ctrl_rt.wheel_axes.iter().zip(wheel_momenta) {
            for j in 0..3 {
                momentum[j] += axis[j] * h;
            }
        }
        Some(super::controller::cross3(omega, momentum))
    } else {
        None
    };

    if kind == CTRL_LOVERA {
        wheel_commands.fill(0.0);
        if !dipole_commands.is_empty() {
            let tau_des = lovera_step(
                q,
                omega,
                q_goal,
                w_goal,
                &ctrl_rt.kp[ctrl_idx],
                &ctrl_rt.kd[ctrl_idx],
                ctrl_rt.params[ctrl_idx][0],
                readings,
                sensor_config,
                &ctrl_rt.mtq_pinv,
                &ctrl_rt.mtq_max_dipole,
                dipole_commands,
                gyro_torque,
            );
            return Ok(ControllerOutput::without_feedforward(
                q_goal, w_goal, tau_des,
            ));
        }
        return Ok(ControllerOutput::without_feedforward(q_goal, w_goal, nan_3));
    }

    if kind == CTRL_WISNIEWSKI {
        wheel_commands.fill(0.0);
        if !dipole_commands.is_empty() {
            // The table keeps lambda_s in the kp slot and lambda_q in the kd slot.
            let tau_des = wisniewski_step(
                q,
                omega,
                q_goal,
                w_goal,
                &ctrl_rt.kp[ctrl_idx],
                &ctrl_rt.kd[ctrl_idx],
                &ctrl_rt.total_inertia,
                readings,
                sensor_config,
                &ctrl_rt.mtq_pinv,
                &ctrl_rt.mtq_max_dipole,
                dipole_commands,
                gyro_torque,
            );
            return Ok(ControllerOutput::without_feedforward(
                q_goal, w_goal, tau_des,
            ));
        }
        return Ok(ControllerOutput::without_feedforward(q_goal, w_goal, nan_3));
    }

    if kind == CTRL_WISNIEWSKI_PD {
        wheel_commands.fill(0.0);
        if !dipole_commands.is_empty() {
            let tau_des = wisniewski_pd_step(
                q,
                omega,
                q_goal,
                w_goal,
                &ctrl_rt.kp[ctrl_idx],
                &ctrl_rt.kd[ctrl_idx],
                readings,
                sensor_config,
                &ctrl_rt.mtq_pinv,
                &ctrl_rt.mtq_max_dipole,
                dipole_commands,
                gyro_torque,
            );
            return Ok(ControllerOutput::without_feedforward(
                q_goal, w_goal, tau_des,
            ));
        }
        return Ok(ControllerOutput::without_feedforward(q_goal, w_goal, nan_3));
    }

    if kind == CTRL_MAGSPIN {
        wheel_commands.fill(0.0);
        if !dipole_commands.is_empty() {
            let p = &ctrl_rt.params[ctrl_idx];
            let tau_des = magspin_step(
                q,
                omega,
                q_goal,
                &ctrl_rt.total_inertia,
                [p[0], p[1], p[2]],
                p[3],
                p[4],
                p[5],
                p[6],
                p[7],
                readings,
                sensor_config,
                &ctrl_rt.mtq_pinv,
                &ctrl_rt.mtq_max_dipole,
                dipole_commands,
                goal_axis,
            );
            return Ok(ControllerOutput::without_feedforward(
                q_goal, w_goal, tau_des,
            ));
        }
        return Ok(ControllerOutput::without_feedforward(q_goal, w_goal, nan_3));
    }

    if kind == CTRL_ATTITUDE {
        let p = &ctrl_rt.params[ctrl_idx];
        let active_null_basis = ctrl_rt.null_basis.columns(0, ctrl_rt.null_dim);
        return Ok(attitude_step(
            q,
            omega,
            q_goal,
            w_goal,
            wheel_momenta,
            &ctrl_rt.total_inertia,
            &ctrl_rt.bus_inertia,
            &ctrl_rt.wheel_axes,
            &ctrl_rt.wheel_max_torque,
            &ctrl_rt.a_pinv,
            &active_null_basis,
            &ctrl_rt.null_proj,
            p[0] as i32,
            p[1] as i32,
            p[2] as i32,
            p[3] as i32,
            &ctrl_rt.kp[ctrl_idx],
            &ctrl_rt.kd[ctrl_idx],
            p[4],
            &ctrl_rt.desat_targets[ctrl_idx],
            p[6],
            readings,
            sensor_config,
            &ctrl_rt.mtq_axes,
            &ctrl_rt.mtq_pinv,
            &ctrl_rt.mtq_max_dipole,
            wheel_commands,
            dipole_commands,
        ));
    }

    Err(format!("unknown controller code {kind}"))
}
