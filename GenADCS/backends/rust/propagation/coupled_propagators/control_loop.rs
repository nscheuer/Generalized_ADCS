use adcs_subsystem::controllers::controller::CTRL_MAGSPIN;
use adcs_subsystem::controllers::runtime::{
    init_controller_work, step_controller, sync_actuator_enable, ControllerRuntime,
};
use adcs_subsystem::estimator::attitude_estimator::attitude_mekf::SensorConfig as AdcsSensorConfig;
use adcs_subsystem::state_machine::{
    apply_hw_mask, evaluate_goal, init_adcs_work, step_adcs_sm, ADCSSMRuntime, ModeEstimator,
    GOAL_QUATERNION,
};
use obc_subsystem::runtime::{init_obc_work, step_obc_core, OBCRuntime};

use super::simulation_sampling::{EstimateState, SimulationSampler};
use super::Runtime;

#[allow(clippy::too_many_arguments)]
fn compute_obc_cond_inputs(
    obc_rt: &OBCRuntime,
    has_adcs_sm: bool,
    adcs_sm_rt: &ADCSSMRuntime,
    goal_idx: i64,
    mu: f64,
    y: &[f64],
    jd: f64,
    sampler: &SimulationSampler,
    eph_opt: Option<&ephemeris_native::NativeEphemeris>,
    radius: f64,
) -> (f64, f64, bool, f64, [f64; 3], bool) {
    let mut ace_rad = f64::NAN;
    let mut rate_err = f64::NAN;
    if (obc_rt.has_ace_cond || obc_rt.has_rate_err_cond) && has_adcs_sm && goal_idx > 0 {
        let (gq, gw) = evaluate_goal(goal_idx as usize, adcs_sm_rt, y, jd, mu);
        if obc_rt.has_ace_cond && gq[0].is_finite() {
            let mut cq = [y[0], y[1], y[2], y[3]];
            if sampler.has_estimator() {
                let est = sampler.estimate_slice();
                if est.len() >= 4
                    && est[0].is_finite()
                    && est[1].is_finite()
                    && est[2].is_finite()
                    && est[3].is_finite()
                {
                    cq = [est[0], est[1], est[2], est[3]];
                }
            }
            let dq = (cq[0] * gq[0] + cq[1] * gq[1] + cq[2] * gq[2] + cq[3] * gq[3])
                .abs()
                .min(1.0);
            ace_rad = 2.0 * dq.acos();
        }
        if obc_rt.has_rate_err_cond && gw[0].is_finite() {
            let dw0 = y[4] - gw[0];
            let dw1 = y[5] - gw[1];
            let dw2 = y[6] - gw[2];
            rate_err = (dw0 * dw0 + dw1 * dw1 + dw2 * dw2).sqrt();
        }
    }
    let cov_trace = sampler.covariance_trace();
    let mut in_eclipse = false;
    let mut sun_pos = [f64::NAN; 3];
    if obc_rt.has_eclipse_cond || obc_rt.has_sun_cond {
        if let Some(eph) = eph_opt {
            if let Ok(tdb) = magnetic_native::native_tdb_jd(jd) {
                if let Ok(sp_km) = eph.position_km(0, tdb) {
                    let sp = super::scale3(sp_km, 1000.0);
                    sun_pos = sp;
                    if obc_rt.has_eclipse_cond {
                        let pos = [y[7], y[8], y[9]];
                        let (_sf, in_u, in_p) =
                            ephemeris_native::native_eclipse(pos, sp, radius, 696340000.0);
                        in_eclipse = in_u || in_p;
                    }
                }
            }
        }
    }
    let est_valid = if sampler.has_estimator() {
        let est = sampler.estimate_slice();
        est.len() >= 4 && est[0].is_finite()
    } else {
        true
    };
    (ace_rad, cov_trace, in_eclipse, rate_err, sun_pos, est_valid)
}

fn apply_obc_state_masks(
    state_id: i64,
    obc_rt: &OBCRuntime,
    sensor_enabled: &mut [bool],
    rw_enabled: &mut [bool],
    mtq_enabled: &mut [bool],
    thruster_enabled: &mut [bool],
) {
    if state_id < 0 {
        return;
    }
    let idx = state_id as usize;
    if idx >= obc_rt.state_sensor_mask.len() {
        return;
    }
    apply_hw_mask(&obc_rt.state_sensor_mask[idx], sensor_enabled);
    apply_hw_mask(&obc_rt.state_rw_mask[idx], rw_enabled);
    apply_hw_mask(&obc_rt.state_mtq_mask[idx], mtq_enabled);
    apply_hw_mask(&obc_rt.state_thruster_mask[idx], thruster_enabled);
}

fn apply_obc_tc_masks(
    tc_idx: i64,
    obc_rt: &OBCRuntime,
    sensor_enabled: &mut [bool],
    rw_enabled: &mut [bool],
    mtq_enabled: &mut [bool],
    thruster_enabled: &mut [bool],
) {
    if tc_idx < 0 {
        return;
    }
    let idx = tc_idx as usize;
    if idx >= obc_rt.tc_trans_sensor_mask.len() {
        return;
    }
    apply_hw_mask(&obc_rt.tc_trans_sensor_mask[idx], sensor_enabled);
    apply_hw_mask(&obc_rt.tc_trans_rw_mask[idx], rw_enabled);
    apply_hw_mask(&obc_rt.tc_trans_mtq_mask[idx], mtq_enabled);
    apply_hw_mask(&obc_rt.tc_trans_thruster_mask[idx], thruster_enabled);
}

fn apply_adcs_mode_masks(
    mode_id: i64,
    adcs_sm_rt: &ADCSSMRuntime,
    sensor_enabled: &mut [bool],
    rw_enabled: &mut [bool],
    mtq_enabled: &mut [bool],
    thruster_enabled: &mut [bool],
) {
    if !adcs_sm_rt.enabled || mode_id < 0 {
        return;
    }
    let idx = mode_id as usize;
    if idx >= adcs_sm_rt.mode_sensor_mask.len() {
        return;
    }
    apply_hw_mask(&adcs_sm_rt.mode_sensor_mask[idx], sensor_enabled);
    apply_hw_mask(&adcs_sm_rt.mode_rw_mask[idx], rw_enabled);
    apply_hw_mask(&adcs_sm_rt.mode_mtq_mask[idx], mtq_enabled);
    apply_hw_mask(&adcs_sm_rt.mode_thruster_mask[idx], thruster_enabled);
}

/// Attitude and rate handed to the controller: the estimate when an estimator
/// runs, the true state otherwise. A non-finite estimate is passed through as
/// is, never replaced by the truth (as in the Python and C++ backends).
pub(crate) fn controller_attitude(y: &[f64], estimate: Option<&[f64]>) -> ([f64; 4], [f64; 3]) {
    let x = estimate.unwrap_or(y);
    ([x[0], x[1], x[2], x[3]], [x[4], x[5], x[6]])
}

fn mode_estimator_to_state(m: &ModeEstimator) -> EstimateState {
    match m {
        ModeEstimator::Mekf(b) => EstimateState::Mekf(
            super::base::AttitudeEstimator::new(
                b.quaternion,
                b.rate,
                b.covariance,
                b.acceleration_psd,
                b.record.clone(),
            )
            .expect("validated ModeEstimator"),
        ),
        ModeEstimator::Quest(q) => EstimateState::Quest(
            super::attitude_determination::AttitudeQUEST {
                base: super::base::AttitudeEstimator::new(
                    q.base.quaternion,
                    q.base.rate,
                    q.base.covariance,
                    q.base.acceleration_psd,
                    q.base.record.clone(),
                )
                .expect("validated ModeEstimator"),
                weights: q.weights.clone(),
            },
        ),
        ModeEstimator::Triad(t) => EstimateState::Triad(
            super::base::AttitudeEstimator::new(
                t.base.quaternion,
                t.base.rate,
                t.base.covariance,
                t.base.acceleration_psd,
                t.base.record.clone(),
            )
            .expect("validated ModeEstimator"),
        ),
        ModeEstimator::Ekf(e) => EstimateState::Ekf(
            super::attitude_ekf::AttitudeEKF::new(
                e.quaternion,
                e.rate,
                e.covariance,
                e.acceleration_psd,
                e.record.clone(),
            )
            .expect("validated ModeEstimator"),
        ),
        ModeEstimator::Ukf(u) => {
            let base = super::base::AttitudeEstimator::new(
                u.base.quaternion,
                u.base.rate,
                u.base.covariance,
                u.base.acceleration_psd,
                u.base.record.clone(),
            )
            .expect("validated ModeEstimator");
            EstimateState::Ukf(
                super::attitude_sequential_ukf::AttitudeSequentialUKF::new(
                    base, u.alpha, u.beta, u.kappa,
                )
                .expect("validated ModeEstimator")
                .with_fine_sensor_underweighting(u.fine_sensor_underweighting)
                .with_fine_sensor_no_reading_update(u.fine_sensor_no_reading_update),
            )
        }
        ModeEstimator::BatchedUkf(u) => {
            let base = super::base::AttitudeEstimator::new(
                u.base.quaternion,
                u.base.rate,
                u.base.covariance,
                u.base.acceleration_psd,
                u.base.record.clone(),
            )
            .expect("validated ModeEstimator");
            EstimateState::BatchedUkf(
                super::attitude_batched_ukf::AttitudeBatchedUKF::new(
                    base, u.alpha, u.beta, u.kappa,
                )
                .expect("validated ModeEstimator"),
            )
        }
        ModeEstimator::Srukf(u) => {
            let base = super::base::AttitudeEstimator::new(
                u.base.quaternion,
                u.base.rate,
                u.base.covariance,
                u.base.acceleration_psd,
                u.base.record.clone(),
            )
            .expect("validated ModeEstimator");
            EstimateState::Srukf(
                super::attitude_sequential_srukf::AttitudeSequentialSRUKF::new(
                    base, u.alpha, u.beta, u.kappa,
                )
                .expect("validated ModeEstimator")
                .with_fine_sensor_underweighting(u.fine_sensor_underweighting)
                .with_fine_sensor_no_reading_update(u.fine_sensor_no_reading_update),
            )
        }
    }
}

pub struct ControlLoopContext {
    pub has_obc: bool,
    pub obc_rt: OBCRuntime,
    pub obc_work: Vec<f64>,
    pub ephemeris: Option<ephemeris_native::NativeEphemeris>,

    pub has_adcs_sm: bool,
    pub adcs_sm_rt: ADCSSMRuntime,
    pub adcs_sm_work: [usize; 3],

    pub has_ctrl: bool,
    pub default_ctrl_idx: usize,
    pub ctrl_rt: ControllerRuntime,
    pub ctrl_work: [f64; 4],

    pub sensor_config: AdcsSensorConfig,
    pub mu: f64,
    pub epoch_jd: f64,
    pub dt_ctrl: f64,
    pub dt_obc: f64,
    pub last_ctrl_time: f64,
    pub last_obc_time: f64,
    pub ctrl_log_flags: u32,
    pub n_wheels: usize,
    pub n_mtqs: usize,

    pub sm_trace: Vec<i64>,
    pub ctrl_log: Vec<f64>,
    pub cmd_rw_log: Vec<f64>,
    pub cmd_mtq_log: Vec<f64>,
    pub recorded_rows: usize,

    wheel_commands: Vec<f64>,
    dipole_commands: Vec<f64>,
    sensor_enabled: Vec<bool>,
    rw_enabled: Vec<bool>,
    mtq_enabled: Vec<bool>,
    thruster_enabled: Vec<bool>,
    base_wheel_max: Vec<f64>,
    base_mtq_max: Vec<f64>,
    scratch_sm: [i64; 3],
    scratch_ctrl: [f64; 20],
    active_obc_mode: i64,
    active_adcs_mode: i64,
    active_adcs_goal: i64,
    pending_cmd_mode: i64,
    pending_cmd_goal: i64,
    prev_ctrl_idx: i64,
    prev_est_mode: i64,
    using_mode_estimator: bool,
    default_estimator: Option<EstimateState>,
    initialized: bool,
}

impl ControlLoopContext {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        has_obc: bool,
        obc_rt: OBCRuntime,
        has_adcs_sm: bool,
        adcs_sm_rt: ADCSSMRuntime,
        has_ctrl: bool,
        default_ctrl_idx: usize,
        ctrl_rt: ControllerRuntime,
        sampler: &SimulationSampler,
        mu: f64,
        epoch_jd: f64,
        dt_ctrl: f64,
        dt_obc: f64,
        ctrl_log_flags: u32,
        n_wheels: usize,
        n_mtqs: usize,
        rw_enabled: Vec<bool>,
        mtq_enabled: Vec<bool>,
        thruster_enabled: Vec<bool>,
    ) -> Self {
        // An OBC without a state machine has no modes: its runtime is disabled
        // and is never stepped.
        let has_obc = has_obc && obc_rt.enabled;
        let obc_work = if has_obc {
            init_obc_work(&obc_rt)
        } else {
            vec![0.0; 6]
        };
        let adcs_sm_work = if has_adcs_sm {
            init_adcs_work(&adcs_sm_rt)
        } else {
            [0; 3]
        };
        let ctrl_work = init_controller_work();
        let base_wheel_max = ctrl_rt.wheel_max_torque.clone();
        let base_mtq_max = ctrl_rt.mtq_max_dipole.clone();
        let sensor_enabled = sampler.estimator_config.enabled.clone();
        let sensor_config = AdcsSensorConfig {
            code: sampler.estimator_config.code.clone(),
            orientation: sampler.estimator_config.orientation.clone(),
            misalignment: sampler.estimator_config.misalignment.clone(),
            bias: sampler.estimator_config.bias.clone(),
            noise_cholesky: sampler.estimator_config.noise_cholesky.clone(),
            normal: sampler.estimator_config.normal.clone(),
            fov: sampler.estimator_config.fov.clone(),
            scalars: sampler.estimator_config.scalars.clone(),
            reference: sampler.estimator_config.reference.clone(),
            enabled: sampler.estimator_config.enabled.clone(),
            offsets: sampler.estimator_config.offsets.clone(),
        };
        Self {
            has_obc,
            obc_rt,
            obc_work,
            ephemeris: None,
            has_adcs_sm,
            adcs_sm_rt,
            adcs_sm_work,
            has_ctrl,
            default_ctrl_idx,
            ctrl_rt,
            ctrl_work,
            sensor_config,
            mu,
            epoch_jd,
            dt_ctrl,
            dt_obc,
            last_ctrl_time: 0.0,
            last_obc_time: 0.0,
            ctrl_log_flags,
            n_wheels,
            n_mtqs,
            sm_trace: Vec::new(),
            ctrl_log: Vec::new(),
            cmd_rw_log: Vec::new(),
            cmd_mtq_log: Vec::new(),
            recorded_rows: 0,
            wheel_commands: vec![0.0; n_wheels],
            dipole_commands: vec![0.0; n_mtqs],
            sensor_enabled,
            rw_enabled,
            mtq_enabled,
            thruster_enabled,
            base_wheel_max,
            base_mtq_max,
            scratch_sm: [-1, -1, -1],
            scratch_ctrl: [f64::NAN; 20],
            active_obc_mode: -1,
            active_adcs_mode: -1,
            active_adcs_goal: -1,
            pending_cmd_mode: -1,
            pending_cmd_goal: -1,
            prev_ctrl_idx: -1,
            prev_est_mode: -1,
            using_mode_estimator: false,
            default_estimator: sampler.estimate.clone(),
            initialized: false,
        }
    }

    fn sync_hardware(
        &mut self,
        sampler: &mut SimulationSampler,
        runtime: &mut Runtime,
    ) {
        for (idx, &en) in self.sensor_enabled.iter().enumerate() {
            sampler.set_sensor_enabled(idx, en);
            if idx < self.sensor_config.enabled.len() {
                self.sensor_config.enabled[idx] = en;
            }
        }
        let n_thr = runtime.thruster_enabled.len().min(self.thruster_enabled.len());
        runtime.thruster_enabled[..n_thr].copy_from_slice(&self.thruster_enabled[..n_thr]);
        if self.has_ctrl {
            sync_actuator_enable(
                &self.rw_enabled,
                &self.mtq_enabled,
                &self.base_wheel_max,
                &self.base_mtq_max,
                &mut self.ctrl_rt,
                &mut self.wheel_commands,
                &mut self.dipole_commands,
            );
            let n_rw = runtime.wheel_commands.len().min(self.wheel_commands.len());
            runtime.wheel_commands[..n_rw].copy_from_slice(&self.wheel_commands[..n_rw]);
            let n_mtq = runtime.dipole_commands.len().min(self.dipole_commands.len());
            runtime.dipole_commands[..n_mtq].copy_from_slice(&self.dipole_commands[..n_mtq]);
        }
    }

    pub fn step_state_machines(
        &mut self,
        t: f64,
        y: &[f64],
        sampler: &mut SimulationSampler,
        runtime: &mut Runtime,
        on_obc: bool,
        on_adcs: bool,
    ) -> Result<(), String> {
        let jd = self.epoch_jd + t / 86400.0;
        let mut hw_dirty = false;

        if !self.initialized {
            self.initialized = true;
            hw_dirty = true;
            if self.has_adcs_sm {
                // Reject estimators that cannot share the runtime table up
                // front, and allocate the estimate columns when only modes
                // carry an estimator, as the Python and C++ runtimes do.
                for m in self.adcs_sm_rt.mode_default_estimator.iter().flatten() {
                    let state = mode_estimator_to_state(m);
                    sampler.validate_estimator(&state)?;
                    sampler.reserve_estimates(&state);
                }
            }
            if self.has_obc {
                let init_state = self.obc_work[0] as usize;
                self.pending_cmd_mode = self
                    .obc_rt
                    .state_adcs_mode
                    .get(init_state)
                    .copied()
                    .unwrap_or(-1);
                self.pending_cmd_goal = self
                    .obc_rt
                    .state_adcs_goal
                    .get(init_state)
                    .copied()
                    .unwrap_or(-1);
                apply_obc_state_masks(
                    init_state as i64,
                    &self.obc_rt,
                    &mut self.sensor_enabled,
                    &mut self.rw_enabled,
                    &mut self.mtq_enabled,
                    &mut self.thruster_enabled,
                );
            }
            if self.has_obc {
                // t=0 runs the same order as every later tick: the OBC (and
                // its masks), then the ADCS state machine (and its masks), then
                // the sensors and the controller. The t=0 conditions see the
                // goal the ADCS tracks once it takes the OBC's initial command:
                // a dry run of the ADCS state machine on a copy of its work.
                let init_goal = if self.has_adcs_sm {
                    let mut probe = self.adcs_sm_work;
                    step_adcs_sm(
                        0.0,
                        &self.adcs_sm_rt,
                        &mut probe,
                        self.pending_cmd_mode,
                        self.pending_cmd_goal,
                    )
                    .1 as i64
                } else {
                    self.active_adcs_goal
                };
                let (ace_rad, cov_trace, in_eclipse, rate_err, sun_pos, est_valid) = compute_obc_cond_inputs(
                    &self.obc_rt,
                    self.has_adcs_sm,
                    &self.adcs_sm_rt,
                    init_goal,
                    self.mu,
                    y,
                    self.epoch_jd,
                    sampler,
                    runtime.ephemeris.as_ref().or(self.ephemeris.as_ref()),
                    runtime.radius,
                );
                let (st, cm, cg, entered_state, fired_tc_idx) = step_obc_core(
                    y,
                    0.0,
                    self.epoch_jd,
                    self.dt_obc,
                    &self.obc_rt,
                    &mut self.obc_work,
                    ace_rad,
                    cov_trace,
                    in_eclipse,
                    rate_err,
                    sun_pos,
                    est_valid,
                );
                self.active_obc_mode = st as i64;
                if entered_state >= 0 {
                    apply_obc_state_masks(
                        entered_state,
                        &self.obc_rt,
                        &mut self.sensor_enabled,
                        &mut self.rw_enabled,
                        &mut self.mtq_enabled,
                        &mut self.thruster_enabled,
                    );
                }
                if fired_tc_idx >= 0 {
                    apply_obc_tc_masks(
                        fired_tc_idx,
                        &self.obc_rt,
                        &mut self.sensor_enabled,
                        &mut self.rw_enabled,
                        &mut self.mtq_enabled,
                        &mut self.thruster_enabled,
                    );
                }
                if cm >= 0 {
                    self.pending_cmd_mode = cm;
                }
                if cg >= 0 {
                    self.pending_cmd_goal = cg;
                }
                hw_dirty = true;
            }
            if self.has_adcs_sm {
                let (mode, goal) = step_adcs_sm(
                    0.0,
                    &self.adcs_sm_rt,
                    &mut self.adcs_sm_work,
                    self.pending_cmd_mode,
                    self.pending_cmd_goal,
                );
                self.active_adcs_mode = mode as i64;
                self.active_adcs_goal = goal as i64;
                self.pending_cmd_mode = -1;
                self.pending_cmd_goal = -1;
                apply_adcs_mode_masks(
                    self.active_adcs_mode,
                    &self.adcs_sm_rt,
                    &mut self.sensor_enabled,
                    &mut self.rw_enabled,
                    &mut self.mtq_enabled,
                    &mut self.thruster_enabled,
                );
                hw_dirty = true;
            }
        } else {
            if self.has_obc && on_obc {
                let dt_step = if t > self.last_obc_time {
                    t - self.last_obc_time
                } else {
                    self.dt_obc
                };
                self.last_obc_time = t;
                let (ace_rad, cov_trace, in_eclipse, rate_err, sun_pos, est_valid) = compute_obc_cond_inputs(
                    &self.obc_rt,
                    self.has_adcs_sm,
                    &self.adcs_sm_rt,
                    self.active_adcs_goal,
                    self.mu,
                    y,
                    jd,
                    sampler,
                    runtime.ephemeris.as_ref().or(self.ephemeris.as_ref()),
                    runtime.radius,
                );
                let (st, cm, cg, entered_state, fired_tc_idx) = step_obc_core(
                    y,
                    t,
                    jd,
                    dt_step,
                    &self.obc_rt,
                    &mut self.obc_work,
                    ace_rad,
                    cov_trace,
                    in_eclipse,
                    rate_err,
                    sun_pos,
                    est_valid,
                );
                self.active_obc_mode = st as i64;
                if entered_state >= 0 {
                    apply_obc_state_masks(
                        entered_state,
                        &self.obc_rt,
                        &mut self.sensor_enabled,
                        &mut self.rw_enabled,
                        &mut self.mtq_enabled,
                        &mut self.thruster_enabled,
                    );
                    hw_dirty = true;
                }
                if fired_tc_idx >= 0 {
                    apply_obc_tc_masks(
                        fired_tc_idx,
                        &self.obc_rt,
                        &mut self.sensor_enabled,
                        &mut self.rw_enabled,
                        &mut self.mtq_enabled,
                        &mut self.thruster_enabled,
                    );
                    hw_dirty = true;
                }
                if cm >= 0 {
                    self.pending_cmd_mode = cm;
                }
                if cg >= 0 {
                    self.pending_cmd_goal = cg;
                }
            }
            if self.has_adcs_sm && on_adcs {
                let prev_mode = self.active_adcs_mode;
                let (mode, goal) = step_adcs_sm(
                    t,
                    &self.adcs_sm_rt,
                    &mut self.adcs_sm_work,
                    self.pending_cmd_mode,
                    self.pending_cmd_goal,
                );
                self.active_adcs_mode = mode as i64;
                self.active_adcs_goal = goal as i64;
                self.pending_cmd_mode = -1;
                self.pending_cmd_goal = -1;
                if self.active_adcs_mode != prev_mode {
                    apply_adcs_mode_masks(
                        self.active_adcs_mode,
                        &self.adcs_sm_rt,
                        &mut self.sensor_enabled,
                        &mut self.rw_enabled,
                        &mut self.mtq_enabled,
                        &mut self.thruster_enabled,
                    );
                    hw_dirty = true;
                }
            }
        }

        if hw_dirty {
            self.sync_hardware(sampler, runtime);
        }

        if self.has_adcs_sm && self.active_adcs_mode >= 0 && self.active_adcs_mode != self.prev_est_mode {
            let idx = self.active_adcs_mode as usize;
            let mode_est = self
                .adcs_sm_rt
                .mode_default_estimator
                .get(idx)
                .and_then(|e| e.as_ref());
            let reset_est = self
                .adcs_sm_rt
                .mode_reset_estimator
                .get(idx)
                .copied()
                .unwrap_or(false)
                // The initial mode's estimator starts from its own state.
                || self.prev_est_mode < 0;
            if let Some(m) = mode_est {
                let next = mode_estimator_to_state(m);
                sampler.switch_estimator(Some(next), reset_est)?;
                self.using_mode_estimator = true;
            } else if self.using_mode_estimator || self.prev_est_mode < 0 || reset_est {
                sampler.switch_estimator(self.default_estimator.clone(), reset_est)?;
                self.using_mode_estimator = false;
            }
            self.prev_est_mode = self.active_adcs_mode;
        }

        self.scratch_sm = [
            if self.has_obc { self.active_obc_mode } else { -1 },
            if self.has_adcs_sm { self.active_adcs_mode } else { -1 },
            if self.has_adcs_sm { self.active_adcs_goal } else { -1 },
        ];
        Ok(())
    }

    pub fn step_control(
        &mut self,
        t: f64,
        y: &[f64],
        sampler: &SimulationSampler,
        runtime: &mut Runtime,
    ) -> Result<(), String> {
        let jd = self.epoch_jd + t / 86400.0;
        let dt_step = if t > self.last_ctrl_time {
            t - self.last_ctrl_time
        } else {
            self.dt_ctrl
        };
        self.last_ctrl_time = t;

        self.sensor_config
            .reference
            .copy_from_slice(&sampler.estimator_config.reference);

        self.scratch_ctrl.fill(f64::NAN);

        let (q_goal, w_goal) = self.log_goal(y, jd);

        if self.has_ctrl {
            let ctrl_idx = if self.has_adcs_sm && self.active_adcs_mode >= 0 {
                self.adcs_sm_rt
                    .mode_default_controller
                    .get(self.active_adcs_mode as usize)
                    .copied()
                    .unwrap_or(0)
            } else {
                self.default_ctrl_idx
            };

            if ctrl_idx as i64 != self.prev_ctrl_idx {
                self.ctrl_work = [0.0; 4];
                self.prev_ctrl_idx = ctrl_idx as i64;
            }

            if self.ctrl_rt.kinds.get(ctrl_idx).copied() == Some(CTRL_MAGSPIN)
                && self.has_adcs_sm
                && self.active_adcs_goal >= 0
                && self
                    .adcs_sm_rt
                    .goal_kinds
                    .get(self.active_adcs_goal as usize)
                    .copied()
                    == Some(GOAL_QUATERNION)
            {
                return Err(
                    "MagSpin is a vector-pointing controller and cannot be used with QuaternionGoal"
                        .to_string(),
                );
            }

            let (q_est, w_est) = controller_attitude(
                y,
                sampler.has_estimator().then_some(sampler.estimate_slice()),
            );

            let wheel_momenta = if y.len() > 13 { &y[13..] } else { &[] };
            let (tau_ff, q_ff, w_ff, tau_ref) = step_controller(
                ctrl_idx,
                dt_step,
                q_est,
                w_est,
                q_goal,
                w_goal,
                wheel_momenta,
                sampler.readings_flat(),
                &self.sensor_config,
                &self.ctrl_rt,
                &mut self.ctrl_work,
                &mut self.wheel_commands,
                &mut self.dipole_commands,
            );

            if (self.ctrl_log_flags & 4) != 0 {
                self.scratch_ctrl[7..10].copy_from_slice(&tau_ff);
            }
            if (self.ctrl_log_flags & 8) != 0 {
                self.scratch_ctrl[10..14].copy_from_slice(&q_ff);
            }
            if (self.ctrl_log_flags & 16) != 0 {
                self.scratch_ctrl[14..17].copy_from_slice(&w_ff);
            }
            if (self.ctrl_log_flags & 32) != 0 {
                self.scratch_ctrl[17..20].copy_from_slice(&tau_ref);
            }

            let n_rw = runtime.wheel_commands.len().min(self.wheel_commands.len());
            runtime.wheel_commands[..n_rw].copy_from_slice(&self.wheel_commands[..n_rw]);
            let n_mtq = runtime.dipole_commands.len().min(self.dipole_commands.len());
            runtime.dipole_commands[..n_mtq].copy_from_slice(&self.dipole_commands[..n_mtq]);
        }
        Ok(())
    }

    /// Goal of the active ADCS goal at the state `y`, written to the goal
    /// log fields. NaN without a state machine or with no goal.
    fn log_goal(&mut self, y: &[f64], jd: f64) -> ([f64; 4], [f64; 3]) {
        let (q_goal, w_goal) = if self.has_adcs_sm && self.active_adcs_goal > 0 {
            evaluate_goal(
                self.active_adcs_goal as usize,
                &self.adcs_sm_rt,
                y,
                jd,
                self.mu,
            )
        } else {
            ([f64::NAN; 4], [f64::NAN; 3])
        };
        if (self.ctrl_log_flags & 1) != 0 {
            self.scratch_ctrl[0..4].copy_from_slice(&q_goal);
        }
        if (self.ctrl_log_flags & 2) != 0 {
            self.scratch_ctrl[4..7].copy_from_slice(&w_goal);
        }
        (q_goal, w_goal)
    }

    /// Append one recorded row at time `t` and state `y`. Rows between ADCS
    /// ticks hold the latest modes, feedforward, reference and commands
    /// (zero-order hold), and the goal is evaluated at the row's state, as in
    /// the Python and C++ backends.
    pub fn record(&mut self, t: f64, y: &[f64]) {
        self.recorded_rows += 1;
        if self.has_obc || self.has_adcs_sm {
            self.sm_trace.extend_from_slice(&self.scratch_sm);
        }
        if (self.ctrl_log_flags & 3) != 0 {
            self.log_goal(y, self.epoch_jd + t / 86400.0);
        }
        if (self.ctrl_log_flags & 63) != 0 {
            self.ctrl_log.extend_from_slice(&self.scratch_ctrl);
        }
        if (self.ctrl_log_flags & 64) != 0 {
            self.cmd_rw_log.extend_from_slice(&self.wheel_commands);
        }
        if (self.ctrl_log_flags & 128) != 0 {
            self.cmd_mtq_log.extend_from_slice(&self.dipole_commands);
        }
    }
}
