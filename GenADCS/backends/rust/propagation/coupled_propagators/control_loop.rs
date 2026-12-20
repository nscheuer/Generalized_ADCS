use adcs_subsystem::state_layout::{BASE_SIZE, POSITION, QUATERNION, RATES, VELOCITY};

use super::estimator_health::Health;
use obc_subsystem::obc_subsystem::EstimatorFailure;
use obc_subsystem::runtime::{ESTIMATOR_FAILED_SLOT, OBC_WORK_BASE, UNAVAILABLE_SLOT};

use adcs_subsystem::controllers::controller::{
    CTRL_ATTITUDE, CTRL_BCROSS, CTRL_BDOT, CTRL_LOVERA, CTRL_MAGSPIN, CTRL_NONE, CTRL_WISNIEWSKI,
    CTRL_WISNIEWSKI_PD,
};
use adcs_subsystem::controllers::runtime::{
    init_controller_work, step_controller_with_goal_axis, sync_actuator_enable, ControllerRuntime,
    CONTROLLER_WORK_SIZE,
};
use adcs_subsystem::estimator::attitude_estimator::attitude_mekf::SensorConfig as AdcsSensorConfig;
use adcs_subsystem::state_machine::{
    apply_hw_mask, evaluate_goal, init_adcs_work, step_adcs_sm, ADCSSMRuntime, GOAL_QUATERNION,
};
use obc_subsystem::runtime::{
    init_obc_work, merge_adcs_command, rate_norm, step_obc_with_entries, OBCRuntime,
    PendingReadings,
};

use super::process_model::{ProcessModel, THRUSTER};
use super::simulation_sampling::{
    EstimateState, ModelSatellite, SimulationSampler, SENSOR_GYROSCOPE,
};
use super::Runtime;

// The recorder selects outputs once per run. Only the six fixed-width values
// share scratch_ctrl. Actuator logs have independent, hardware-dependent widths.
pub(super) mod mask {
    include!("control_mask.rs");
    pub const GOAL: u32 = GOAL_ATTITUDE | GOAL_RATE;
    pub const FIXED: u32 =
        GOAL | FEEDFORWARD_TORQUE | FEEDFORWARD_ATTITUDE | FEEDFORWARD_RATE | REFERENCE_TORQUE;
}

/// The OBC sees either an unsampled prior at startup or the last live estimate.
struct ObcEstimate {
    quaternion: Option<[f64; 4]>,
    rate: Option<[f64; 3]>,
    covariance_trace: f64,
    health: Health,
}

impl ObcEstimate {
    fn prior(estimator: Option<&EstimateState>) -> Self {
        let health = Health::Valid.switched(estimator.is_some_and(EstimateState::is_determination));
        Self {
            quaternion: estimator.map(EstimateState::quaternion),
            rate: estimator
                .filter(|_| health == Health::Valid)
                .map(EstimateState::rate),
            covariance_trace: estimator
                .filter(|_| health == Health::Valid)
                .map_or(f64::NAN, EstimateState::covariance_trace),
            health,
        }
    }

    fn rate(sampler: &SimulationSampler) -> Option<[f64; 3]> {
        let estimator = sampler.estimate.as_ref()?;
        // A determination can read the gyro before acquiring attitude. A
        // skipped filter update must not expose the previous rate as live.
        let available = if estimator.is_determination() {
            sampler.gyro_valid && !sampler.health.failed()
        } else {
            sampler.health == Health::Valid
        };
        available.then(|| estimator.rate())
    }

    fn live(sampler: &SimulationSampler) -> Self {
        Self {
            quaternion: sampler.estimate.as_ref().map(EstimateState::quaternion),
            rate: Self::rate(sampler),
            covariance_trace: sampler.covariance_trace(),
            health: sampler.health,
        }
    }
}

fn compute_obc_cond_inputs(
    obc_rt: &OBCRuntime,
    has_adcs_sm: bool,
    adcs_sm_rt: &ADCSSMRuntime,
    goal_idx: i64,
    mu: f64,
    y: &[f64],
    jd: f64,
    estimate: &ObcEstimate,
    ideal_attitude: bool,
    rate: [f64; 3],
    pending: &mut PendingReadings,
    eph_opt: Option<&ephemeris_native::NativeEphemeris>,
    radius: f64,
) -> Result<(f64, f64, bool, f64, [f64; 3]), String> {
    let est_valid = estimate.health == Health::Valid;
    let has_attitude = y[0].is_finite() && (est_valid || ideal_attitude);
    let has_position = y[POSITION].is_finite();
    let mut ace_rad = f64::NAN;
    let mut rate_err = f64::NAN;
    if (obc_rt.conditions.has_ace || obc_rt.conditions.has_rate_err)
        && has_adcs_sm
        && goal_idx > 0
        && adcs_sm_rt
            .goal_objects
            .get(goal_idx as usize)
            .is_some_and(|goal| {
                (has_attitude || !goal.rate_requires_attitude())
                    && (has_position || !goal.requires_orbit())
            })
    {
        // Resolve free roll from the same prior or live estimate used for ACE.
        let mut goal_state = [0.0; 13];
        goal_state.copy_from_slice(&y[..13]);
        if let Some(q) = estimate.quaternion.filter(|_| has_attitude) {
            goal_state[QUATERNION..RATES].copy_from_slice(&q);
        }
        // Some goals validate the entire input, even when only their fixed
        // reference rate is used. Do not copy missing inputs from the plant.
        if !has_attitude {
            goal_state[QUATERNION..RATES].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        }
        if !has_position {
            goal_state[POSITION..BASE_SIZE].fill(0.0);
        }
        if !goal_state[RATES].is_finite() {
            goal_state[RATES..POSITION].fill(0.0);
        }
        let (gq, gw) = evaluate_goal(goal_idx as usize, adcs_sm_rt, &goal_state, jd, mu)?;
        if obc_rt.conditions.has_ace && gq[0].is_finite() && has_attitude {
            let cq = &goal_state[QUATERNION..RATES];
            let dq = (cq[0] * gq[0] + cq[1] * gq[1] + cq[2] * gq[2] + cq[3] * gq[3])
                .abs()
                .min(1.0);
            ace_rad = 2.0 * dq.acos();
        }
        pending.rate_error = pending.gyro && gw.iter().all(|x| x.is_finite());
        if obc_rt.conditions.has_rate_err && gw[0].is_finite() {
            let dw0 = rate[0] - gw[0];
            let dw1 = rate[1] - gw[1];
            let dw2 = rate[2] - gw[2];
            rate_err = rate_norm(dw0, dw1, dw2);
        }
    }
    let cov_trace = estimate.covariance_trace;
    let mut in_eclipse = false;
    let mut sun_pos = [f64::NAN; 3];
    if has_position && (obc_rt.conditions.has_eclipse || obc_rt.conditions.has_sun) {
        let eph = eph_opt.ok_or_else(|| format!("missing OBC ephemeris at UTC JD {jd}"))?;
        let sp_km = magnetic_native::native_tdb_jd(jd)
            .and_then(|tdb| eph.position_km(0, tdb))
            .map_err(|err| format!("OBC Sun position unavailable at UTC JD {jd}: {err}"))?;
        sun_pos = super::scale3(sp_km, 1000.0);
        if obc_rt.conditions.has_eclipse {
            let pos = super::vec3(&y[POSITION..VELOCITY]);
            let (_, in_umbra, in_penumbra) = ephemeris_native::native_eclipse(
                pos, sun_pos, radius, ephemeris_native::SUN_RADIUS_M,
            );
            in_eclipse = in_umbra || in_penumbra;
        }
    }
    Ok((ace_rad, cov_trace, in_eclipse, rate_err, sun_pos))
}

fn apply_obc_state_masks(
    idx: usize,
    obc_rt: &OBCRuntime,
    sensor_enabled: &mut [bool],
    rw_enabled: &mut [bool],
    mtq_enabled: &mut [bool],
    thruster_enabled: &mut [bool],
) {
    if idx >= obc_rt.states.sensor_mask.len() {
        return;
    }
    apply_hw_mask(&obc_rt.states.sensor_mask[idx], sensor_enabled);
    apply_hw_mask(&obc_rt.states.rw_mask[idx], rw_enabled);
    apply_hw_mask(&obc_rt.states.mtq_mask[idx], mtq_enabled);
    apply_hw_mask(&obc_rt.states.thruster_mask[idx], thruster_enabled);
}

fn apply_obc_tc_masks(
    idx: usize,
    obc_rt: &OBCRuntime,
    sensor_enabled: &mut [bool],
    rw_enabled: &mut [bool],
    mtq_enabled: &mut [bool],
    thruster_enabled: &mut [bool],
) {
    if idx >= obc_rt.commands.sensor_mask.len() {
        return;
    }
    apply_hw_mask(&obc_rt.commands.sensor_mask[idx], sensor_enabled);
    apply_hw_mask(&obc_rt.commands.rw_mask[idx], rw_enabled);
    apply_hw_mask(&obc_rt.commands.mtq_mask[idx], mtq_enabled);
    apply_hw_mask(&obc_rt.commands.thruster_mask[idx], thruster_enabled);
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


/// The next pause and the commands submitted at this one. Each command
/// carries its simulation time, the precompiled command code and a sequence ID.
pub(super) type SessionUpdate = (f64, Vec<(f64, i64, i64)>);

/// Only the host binding crosses into Python, at requested OBC boundaries
/// and when a submitted command is consumed.
pub(super) trait CommandSession: Send {
    fn pause(&self, t: f64, y: &[f64], mode: usize) -> Result<SessionUpdate, String>;
    fn handled(&self, sequence: i64, t: f64, matched: bool) -> Result<(), String>;
}

struct LiveCommands {
    host: Box<dyn CommandSession>,
    next_pause: f64,
    sequences: Vec<i64>,
    matched: Vec<bool>,
}

impl LiveCommands {
    fn pause_if_due(
        &mut self,
        t: f64,
        y: &[f64],
        work: &[f64],
        obc: &mut OBCRuntime,
    ) -> Result<(), String> {
        if !super::time_reached(t, self.next_pause) {
            return Ok(());
        }
        let (next, arrivals) = self.host.pause(t, y, work[0] as usize)?;
        self.next_pause = next;
        let first = work[1] as usize;
        for (time, code, sequence) in arrivals {
            // Equal times follow all prior submissions and both fixed schedules.
            // Keep the consumed prefix intact and the infinity sentinel last.
            if !time.is_finite() || time < 0.0 || code < 0 || sequence < 0 {
                return Err("invalid live telecommand".into());
            }
            let idx = first + obc.timeline.times[first..].partition_point(|&at| at <= time);
            obc.timeline.times.insert(idx, time);
            obc.timeline.codes.insert(idx, code);
            obc.timeline.goals.insert(idx, -1);
            self.sequences.insert(idx, sequence);
            self.matched.insert(idx, false);
        }
        Ok(())
    }
}

pub struct ControlLoopContext {
    pub has_obc: bool,
    pub obc_rt: OBCRuntime,
    pub obc_work: Vec<f64>,
    live: Option<LiveCommands>,
    pub ephemeris: Option<ephemeris_native::NativeEphemeris>,

    pub has_adcs_sm: bool,
    pub adcs_sm_rt: ADCSSMRuntime,
    pub adcs_sm_work: [usize; 3],

    pub has_ctrl: bool,
    pub default_ctrl_idx: usize,
    pub ctrl_rt: ControllerRuntime,
    pub ctrl_work: [f64; CONTROLLER_WORK_SIZE],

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
    /// Thruster enable flags (1 or 0) per recorded row, when flag 512 is set.
    pub thruster_log: Vec<f64>,
    pub n_thrusters: usize,
    pub recorded_rows: usize,

    // Requested actuator values for feedback, fault recovery and logging.
    // The plant runtime owns the commands after the hardware limits.
    wheel_commands: Vec<f64>,
    dipole_commands: Vec<f64>,
    sensor_enabled: Vec<bool>,
    rw_enabled: Vec<bool>,
    mtq_enabled: Vec<bool>,
    thruster_enabled: Vec<bool>,
    base_wheel_max: Vec<f64>,
    base_mtq_max: Vec<f64>,
    plant_wheel_max: Vec<f64>,
    plant_mtq_max: Vec<f64>,
    scratch_sm: [i64; 3],
    scratch_ctrl: [f64; 20],
    scratch_goal: Vec<f64>,
    active_obc_mode: i64,
    active_adcs_mode: i64,
    active_adcs_goal: i64,
    pending_cmd_mode: i64,
    pending_cmd_goal: i64,
    prev_ctrl_idx: i64,
    failed_ticks: usize,
    prev_est_mode: i64,
    /// The estimators the run may switch to, at their priors: slot 0 is the
    /// subsystem estimator, the others the ADCS modes' (one slot per object).
    estimator_slots: Vec<Option<EstimateState>>,
    /// The dynamics process model of each slot's estimator (each estimator
    /// carries its own); a switch loads a fresh clone of the slot's model.
    slot_processes: Vec<Option<ProcessModel>>,
    /// The model satellite of each slot's estimator (each estimator owns its
    /// model; `None` is the plant). A switch loads the slot's model.
    slot_models: Vec<Option<ModelSatellite>>,
    slot_saturation: Vec<super::process_model::SaturationSettings>,
    /// The slot of each ADCS mode.
    mode_slot: Vec<usize>,
    /// The slot loaded in the sampler (None before the first switch).
    active_slot: Option<usize>,
    /// A numerical failure belongs to the estimator object, even while
    /// estimation is disabled. Modes sharing that object share its slot.
    blocked_slot: Option<usize>,
    initialized: bool,
}

impl ControlLoopContext {
    // Include the releasing OBC poll so a slower ADCS cannot replay a blocked entry.
    fn discard_fault_timeline(&mut self, now: f64, was_latched: bool) {
        if !self.obc_rt.faults.inhibit_adcs_timeline || (!was_latched && self.obc_work[3] == 0.0) {
            return;
        }
        let next = &mut self.adcs_sm_work[2];
        let times = &self.adcs_sm_rt.tl_times;
        while *next < times.len() && super::time_reached(now, times[*next]) {
            *next += 1;
        }
    }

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
        mode_estimators: Vec<Option<EstimateState>>,
        mode_slot: Vec<usize>,
    ) -> Self {
        // An OBC without a state machine has no modes: its runtime is disabled
        // and is never stepped.
        let has_obc = has_obc && obc_rt.enabled;
        // An OBC binds ADCS goals whether or not the ADCS has a state machine
        // of its own, so the ADCS side steps whenever either exists (as in
        // Python and C++). Without a state machine the runtime stays disabled:
        // it applies no mode masks, estimator or controller of its own.
        let has_adcs_sm = has_adcs_sm || has_obc;
        let obc_work = if has_obc {
            init_obc_work(&obc_rt)
        } else {
            vec![0.0; OBC_WORK_BASE]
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
        // The controllers read the sensors through the mounting their own
        // model satellite gives (the plant's without one).
        let assumed = sampler.sensor_config_of(sampler.controller_model.as_ref());
        let sensor_config = AdcsSensorConfig {
            code: assumed.code,
            orientation: assumed.orientation,
            misalignment: assumed.misalignment,
            bias: assumed.bias,
            noise_cholesky: assumed.noise_cholesky,
            normal: assumed.normal,
            fov: assumed.fov,
            scalars: assumed.scalars,
            reference: sampler.estimator_config.reference.clone(),
            enabled: assumed.enabled,
            offsets: assumed.offsets,
            ..AdcsSensorConfig::default()
        };
        Self {
            has_obc,
            obc_rt,
            obc_work,
            live: None,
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
            thruster_log: Vec::new(),
            n_thrusters: thruster_enabled.len(),
            recorded_rows: 0,
            wheel_commands: vec![0.0; n_wheels],
            dipole_commands: vec![0.0; n_mtqs],
            sensor_enabled,
            rw_enabled,
            mtq_enabled,
            thruster_enabled,
            base_wheel_max,
            base_mtq_max,
            plant_wheel_max: Vec::new(),
            plant_mtq_max: Vec::new(),
            scratch_sm: [-1, -1, -1],
            scratch_ctrl: [f64::NAN; 20],
            scratch_goal: if sampler.orbit.is_some()
                || sampler.has_estimator()
                || !mode_estimators.is_empty()
            {
                Vec::with_capacity(13 + n_wheels)
            } else {
                Vec::new()
            },
            active_obc_mode: -1,
            active_adcs_mode: -1,
            active_adcs_goal: -1,
            pending_cmd_mode: -1,
            pending_cmd_goal: -1,
            prev_ctrl_idx: -1,
            failed_ticks: 0,
            prev_est_mode: -1,
            estimator_slots: std::iter::once(sampler.estimate.clone())
                .chain(mode_estimators)
                .collect(),
            slot_processes: vec![sampler.process.clone()],
            slot_models: vec![sampler.estimator_model.clone()],
            slot_saturation: vec![sampler.saturation],
            mode_slot,
            active_slot: None,
            blocked_slot: None,
            initialized: false,
        }
    }

    /// Set the dynamics process models of the mode estimators, one per slot
    /// after the subsystem estimator's (a slot without one predicts at
    /// constant rate).
    pub fn with_mode_processes(mut self, mode_processes: Vec<Option<ProcessModel>>) -> Self {
        self.slot_processes.extend(mode_processes);
        self
    }

    /// Set the model satellites of the mode estimators, one per slot after
    /// the subsystem estimator's (`None`: that estimator assumes the plant).
    pub fn with_mode_models(mut self, mode_models: Vec<Option<ModelSatellite>>) -> Self {
        self.slot_models.extend(mode_models);
        self
    }

    pub(super) fn with_mode_saturation(
        mut self,
        settings: Vec<super::process_model::SaturationSettings>,
    ) -> Self {
        self.slot_saturation.extend(settings);
        self
    }

    /// Keep separate limits only when the model can overdrive a device.
    pub(super) fn with_plant_limits(mut self, wheels: Vec<f64>, dipoles: &[f64]) -> Self {
        if self.base_wheel_max.iter().zip(&wheels).any(|(m, p)| m > p) {
            self.plant_wheel_max = wheels;
        }
        if self.base_mtq_max.iter().zip(dipoles).any(|(m, p)| m > p) {
            self.plant_mtq_max = dipoles.to_vec();
        }
        self
    }

    pub(super) fn requested_commands(&self) -> Option<(&[f64], &[f64])> {
        if self.has_ctrl {
            Some((&self.wheel_commands, &self.dipole_commands))
        } else {
            None
        }
    }

    fn apply_plant_limits(&self, runtime: &mut Runtime) {
        fn deliver(request: &[f64], limits: &[f64], applied: &mut [f64]) {
            let n = request.len().min(applied.len());
            if limits.is_empty() {
                applied[..n].copy_from_slice(&request[..n]);
            } else {
                for i in 0..n {
                    applied[i] = request[i].clamp(-limits[i], limits[i]);
                }
            }
        }
        let requested_wheel = &self.wheel_commands;
        let requested_dipole = &self.dipole_commands;
        let applied_wheel = &mut runtime.wheel_commands;
        let applied_dipole = &mut runtime.dipole_commands;
        deliver(requested_wheel, &self.plant_wheel_max, applied_wheel);
        deliver(requested_dipole, &self.plant_mtq_max, applied_dipole);
    }

    /// sync_actuator_enable clears disabled requests before the estimator
    /// samples. An already-zero request does not split the prediction.
    fn masks_command(&self) -> bool {
        fn cuts(enabled: &[bool], commands: &[f64]) -> bool {
            enabled
                .iter()
                .zip(commands)
                .any(|(&on, &u)| !on && u != 0.0)
        }
        self.has_ctrl
            && (cuts(&self.rw_enabled, &self.wheel_commands)
                || cuts(&self.mtq_enabled, &self.dipole_commands))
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
            self.apply_plant_limits(runtime);
        }
    }

    pub(super) fn attach_session(&mut self, host: Box<dyn CommandSession>) {
        let len = self.obc_rt.timeline.times.len();
        self.live = Some(LiveCommands {
            host,
            next_pause: 0.0,
            sequences: vec![-1; len],
            matched: vec![false; len],
        });
    }

    fn step_obc(
        &mut self,
        t: f64,
        y: &[f64],
        dt: f64,
        goal: i64,
        mut estimate: ObcEstimate,
        sampler: &SimulationSampler,
        runtime: &Runtime,
    ) -> Result<(usize, i64, i64, bool), String> {
        let jd = self.epoch_jd + t / 86400.0;
        let first = self.obc_work[1] as usize;
        if let Some(live) = &mut self.live {
            live.pause_if_due(t, y, &self.obc_work, &mut self.obc_rt)?;
        }
        let mode = self.obc_work[0] as usize;
        let rate = match (estimate.health, estimate.rate) {
            _ if sampler.onboard.is_some_and(|p| p.ideal_rate) => super::vec3(&y[RATES..]),
            (Health::Valid | Health::Acquiring, Some(rate)) => rate,
            (Health::Valid, None) if estimate.quaternion.is_none() && sampler.onboard.is_none() => {
                super::vec3(&y[RATES..])
            }
            _ => [f64::NAN; 3],
        };
        let mut pending = PendingReadings::default();
        let mut est_valid = estimate.health == Health::Valid;
        let y = if let Some(policy) = sampler.onboard {
            if t == 0.0 {
                // A determination has no rate prior. Defer only an installed
                // gyro, never an absent estimator, orbit or goal.
                pending.gyro = !policy.ideal_rate
                    && estimate.health == Health::Acquiring
                    && sampler.specs.iter().any(|s| s.kind == SENSOR_GYROSCOPE);
                pending.wheels = sampler.wheel_speeds.is_some() && y.len() > 13;
            }
            est_valid &= estimate.quaternion.is_some();
            sampler.goal_state_into(y, &mut self.scratch_goal);
            if policy.ideal_attitude {
                estimate.quaternion = Some([y[0], y[1], y[2], y[3]]);
            } else if let Some(q) = estimate.quaternion.filter(|_| est_valid) {
                self.scratch_goal[..4].copy_from_slice(&q);
            } else {
                self.scratch_goal[..4].fill(f64::NAN);
            }
            self.scratch_goal[4..7].copy_from_slice(&rate);
            self.scratch_goal.as_slice()
        } else {
            y
        };
        let (ace_rad, cov_trace, in_eclipse, rate_err, sun_pos) = compute_obc_cond_inputs(
            &self.obc_rt,
            self.has_adcs_sm,
            &self.adcs_sm_rt,
            goal,
            self.mu,
            y,
            jd,
            &estimate,
            sampler.onboard.is_some_and(|p| p.ideal_attitude),
            rate,
            &mut pending,
            runtime.ephemeris.as_ref().or(self.ephemeris.as_ref()),
            runtime.radius,
        )?;
        self.obc_work[ESTIMATOR_FAILED_SLOT] = f64::from(estimate.health.failed());
        let (state, mode_cmd, goal_cmd, entered, _) = step_obc_with_entries(
            y,
            t,
            jd,
            dt,
            &self.obc_rt,
            &mut self.obc_work,
            ace_rad,
            cov_trace,
            in_eclipse,
            rate_err,
            sun_pos,
            est_valid,
            rate_norm(rate[0], rate[1], rate[2]),
            pending,
            self.live.as_mut().map(|live| live.matched.as_mut_slice()),
            |state, transition| {
                // Each command overrides only the devices it names. Keep the
                // preceding entries' other switches until the final ADCS mask.
                apply_obc_state_masks(
                    state,
                    &self.obc_rt,
                    &mut self.sensor_enabled,
                    &mut self.rw_enabled,
                    &mut self.mtq_enabled,
                    &mut self.thruster_enabled,
                );
                if let Some(idx) = transition {
                    apply_obc_tc_masks(
                        idx,
                        &self.obc_rt,
                        &mut self.sensor_enabled,
                        &mut self.rw_enabled,
                        &mut self.mtq_enabled,
                        &mut self.thruster_enabled,
                    );
                }
            },
        );
        if let Some(live) = &self.live {
            for idx in first..self.obc_work[1] as usize {
                let sequence = live.sequences[idx];
                if sequence >= 0 {
                    live.host.handled(sequence, t, live.matched[idx])?;
                }
            }
        }
        if let Some(policy) = sampler.onboard.filter(|p| p.strict) {
            let unresolved = self.obc_work[UNAVAILABLE_SLOT];
            if unresolved != 0.0 {
                let name = &self.obc_rt.mode_names[mode];
                let signal = if unresolved < 0.0 {
                    let i = (-unresolved) as usize - 1;
                    match self.obc_rt.faults.monitor_kinds[i] {
                        obc_subsystem::runtime::FDIR_ANGULAR_RATE => "angular_rate",
                        obc_subsystem::runtime::FDIR_COV => "covariance",
                        obc_subsystem::runtime::FDIR_WHEEL_SAT => "wheel_momentum",
                        _ => "attitude or goal reference",
                    }
                } else {
                    self.unavailable_signal(unresolved as usize - 1)
                };
                return Err(format!(
                    "satellite sat_{:03}, t={t} s, OBC mode {name}: unavailable {signal}",
                    policy.member
                ));
            }
        }
        Ok((state, mode_cmd, goal_cmd, entered >= 0))
    }

    fn unavailable_signal(&self, idx: usize) -> &'static str {
        use obc_subsystem::runtime::{
            COND_ACE_ABOVE, COND_ACE_BELOW, COND_ALT_ABOVE, COND_ALT_BELOW, COND_COV_ABOVE,
            COND_COV_BELOW, COND_GS_ELEV_ABOVE, COND_IN_ECLIPSE, COND_IN_FOV, COND_RATE_ABOVE,
            COND_RATE_BELOW, COND_RATE_ERR_ABOVE, COND_RATE_ERR_BELOW, COND_SUN_ANGLE_ABOVE,
            COND_SUN_ANGLE_BELOW, COND_WHEEL_ABOVE, COND_WHEEL_BELOW, COND_WHEEL_SAT_ABOVE,
            COND_WHEEL_SAT_BELOW,
        };
        if idx >= self.obc_rt.conditions.trans_target.len() {
            return "orbit";
        }
        let start = self.obc_rt.conditions.trans_op_start[idx];
        let end = self.obc_rt.conditions.trans_op_end[idx];
        let mut signal = None;
        for &op in &self.obc_rt.conditions.op_kind[start..end] {
            let input = match op {
                COND_RATE_ABOVE | COND_RATE_BELOW => "angular_rate",
                COND_ACE_ABOVE | COND_ACE_BELOW => "attitude or orbit reference",
                COND_RATE_ERR_ABOVE | COND_RATE_ERR_BELOW => {
                    "angular_rate or attitude/orbit reference"
                }
                COND_ALT_ABOVE | COND_ALT_BELOW | COND_IN_FOV | COND_IN_ECLIPSE
                | COND_GS_ELEV_ABOVE => "orbit",
                COND_SUN_ANGLE_BELOW | COND_SUN_ANGLE_ABOVE => "attitude or orbit",
                COND_COV_ABOVE | COND_COV_BELOW => "covariance",
                COND_WHEEL_ABOVE | COND_WHEEL_BELOW | COND_WHEEL_SAT_ABOVE
                | COND_WHEEL_SAT_BELOW => "wheel_momentum",
                _ => continue,
            };
            if signal.is_some_and(|s| s != input) {
                return "compound condition input (attitude, angular_rate, orbit, wheel_momentum or covariance)";
            }
            signal = Some(input);
        }
        signal.unwrap_or("condition input")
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
        let mut hw_dirty = false;

        if !self.initialized {
            self.initialized = true;
            hw_dirty = true;
            if self.adcs_sm_rt.enabled {
                // Reject estimators that cannot run in this simulation up front.
                for state in self.estimator_slots.iter().flatten() {
                    sampler.validate_estimator(state)?;
                }
            }
            if self.has_obc {
                let init_state = self.obc_work[0] as usize;
                self.pending_cmd_mode = self
                    .obc_rt
                    .states
                    .adcs_mode
                    .get(init_state)
                    .copied()
                    .unwrap_or(-1);
                self.pending_cmd_goal = self
                    .obc_rt
                    .states
                    .adcs_goal
                    .get(init_state)
                    .copied()
                    .unwrap_or(-1);
                apply_obc_state_masks(
                    init_state,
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
                // the sensors and the controller. Preview the goal and estimator
                // together, without loading a filter the OBC may replace.
                let mut probe = self.adcs_sm_work;
                let (mode, goal) = step_adcs_sm(
                    0.0,
                    &self.adcs_sm_rt,
                    &mut probe,
                    self.pending_cmd_mode,
                    self.pending_cmd_goal,
                );
                let slot = self.mode_slot.get(mode).copied().unwrap_or(0);
                let prior = ObcEstimate::prior(self.estimator_slots[slot].as_ref());
                let (st, cm, cg, _) =
                    self.step_obc(0.0, y, self.dt_obc, goal as i64, prior, sampler, runtime)?;
                self.active_obc_mode = st as i64;
                (self.pending_cmd_mode, self.pending_cmd_goal) =
                    merge_adcs_command(self.pending_cmd_mode, self.pending_cmd_goal, cm, cg);
                hw_dirty = true;
            }
            if self.has_adcs_sm {
                self.discard_fault_timeline(0.0, false);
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
            let was_latched = self.obc_rt.faults.inhibit_adcs_timeline && self.obc_work[3] != 0.0;
            if self.has_obc && on_obc {
                let dt_step = if t > self.last_obc_time {
                    t - self.last_obc_time
                } else {
                    self.dt_obc
                };
                self.last_obc_time = t;
                let (st, cm, cg, entered) = self.step_obc(
                    t,
                    y,
                    dt_step,
                    self.active_adcs_goal,
                    ObcEstimate::live(sampler),
                    sampler,
                    runtime,
                )?;
                self.active_obc_mode = st as i64;
                hw_dirty |= entered;
                (self.pending_cmd_mode, self.pending_cmd_goal) =
                    merge_adcs_command(self.pending_cmd_mode, self.pending_cmd_goal, cm, cg);
            }
            self.discard_fault_timeline(t, was_latched);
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
            // The new mask governs the next interval. Save the old commands
            // before sync_hardware clears any disabled wheels or dipoles too.
            if self.dt_ctrl > 0.0 && t > sampler.previous_time {
                let cutoff = self.masks_command();
                let thruster_change = runtime.thruster_enabled != self.thruster_enabled;
                if self
                    .slot_processes
                    .iter()
                    .flatten()
                    .any(|model| cutoff || (thruster_change && model.flags & THRUSTER != 0))
                {
                    sampler.end_command_interval(t, y, runtime, cutoff, self.requested_commands());
                }
            }
            self.sync_hardware(sampler, runtime);
        }

        // After the state machines: the estimator of the active mode. The
        // first load and a reset start from the prior; otherwise the live
        // estimate carries over (as in Python and C++).
        if self.adcs_sm_rt.enabled && self.active_adcs_mode >= 0 {
            let mode = self.active_adcs_mode;
            let idx = mode as usize;
            let slot = self.mode_slot.get(idx).copied().unwrap_or(0);
            let reset = mode != self.prev_est_mode
                && self
                    .adcs_sm_rt
                    .mode_reset_estimator
                    .get(idx)
                    .copied()
                    .unwrap_or(false);
            let first = self.active_slot.is_none();
            if first || self.active_slot != Some(slot) || reset {
                if sampler.health == Health::Blocked && sampler.has_estimator() {
                    self.blocked_slot = self.active_slot;
                }
                // The estimator brings its own model satellite.
                sampler.set_estimator_model(self.slot_models.get(slot).cloned().flatten());
                sampler.set_saturation(self.slot_saturation.get(slot).copied().unwrap_or_default());
                sampler.switch_estimator(
                    self.estimator_slots[slot].clone(),
                    self.slot_processes.get(slot).cloned().flatten(),
                    first || reset,
                )?;
                // Only a real replacement or reset may retry from a prior.
                // Keep the fault visible until that update succeeds.
                if sampler.has_estimator() && (reset || self.blocked_slot != Some(slot)) {
                    self.blocked_slot = None;
                } else if self.blocked_slot.is_some() {
                    sampler.health = Health::Blocked;
                }
                self.active_slot = Some(slot);
            }
            self.prev_est_mode = mode;
        }

        sampler.onboard_mode = self.active_adcs_mode;
        self.scratch_sm = [
            if self.has_obc { self.active_obc_mode } else { -1 },
            if self.has_adcs_sm { self.active_adcs_mode } else { -1 },
            if self.has_adcs_sm { self.active_adcs_goal } else { -1 },
        ];
        Ok(())
    }

    fn needs_wheel_momenta(&self, index: usize) -> bool {
        match self.ctrl_rt.kinds.get(index).copied() {
            Some(CTRL_ATTITUDE) => true,
            Some(CTRL_LOVERA | CTRL_WISNIEWSKI | CTRL_WISNIEWSKI_PD) => {
                self.ctrl_rt.params[index][1] != 0.0
            }
            _ => false,
        }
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

        if self.has_ctrl {
            let ctrl_idx = if self.adcs_sm_rt.enabled && self.active_adcs_mode >= 0 {
                self.adcs_sm_rt
                    .mode_default_controller
                    .get(self.active_adcs_mode as usize)
                    .copied()
                    .unwrap_or(0)
            } else {
                self.default_ctrl_idx
            };

            let changed = ctrl_idx as i64 != self.prev_ctrl_idx;
            if changed {
                self.ctrl_work = init_controller_work();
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

            // Count ADCS ticks, including the loss itself. A change of
            // controller invalidates the last command, even during a hold.
            self.failed_ticks = if sampler.health.failed() {
                self.failed_ticks.saturating_add(1)
            } else {
                0
            };
            let needs_estimate = !matches!(
                self.ctrl_rt.kinds.get(ctrl_idx).copied(),
                Some(CTRL_NONE | CTRL_BDOT | CTRL_BCROSS)
            );
            let selected_goal = self.has_adcs_sm && self.active_adcs_goal > 0;
            let needs_attitude = selected_goal
                && self
                    .adcs_sm_rt
                    .goal_objects
                    .get(self.active_adcs_goal as usize)
                    .is_some_and(|g| g.requires_attitude_feedback());
            let uses_estimate = sampler.onboard.is_none_or(|policy| {
                !policy.ideal_rate || (needs_attitude && !policy.ideal_attitude)
            });
            if needs_estimate
                && sampler.health != Health::Valid
                && (sampler.onboard.is_none()
                    || sampler.health == Health::Blocked
                    || (uses_estimate && sampler.health.failed()))
            {
                let hold = !changed
                    && sampler.health.failed()
                    && matches!(sampler.estimator_failure, EstimatorFailure::Hold(n) if self.failed_ticks <= n);
                if !hold {
                    self.wheel_commands.fill(0.0);
                    self.dipole_commands.fill(0.0);
                }
                self.apply_plant_limits(runtime);
                return Ok(());
            }

            let wheel_momenta = sampler.controller_momenta(y);
            let (q_est, w_est) = if let Some(policy) = sampler.onboard {
                let q = if policy.ideal_attitude {
                    Some([y[0], y[1], y[2], y[3]])
                } else {
                    sampler
                        .estimate
                        .as_ref()
                        .filter(|_| sampler.health == Health::Valid)
                        .map(EstimateState::quaternion)
                };
                let rate = if policy.ideal_rate {
                    Some(super::vec3(&y[RATES..]))
                } else {
                    ObcEstimate::rate(sampler)
                };
                let goal = self
                    .adcs_sm_rt
                    .goal_objects
                    .get(self.active_adcs_goal as usize);
                let missing = if needs_attitude && q.is_none() {
                    Some("attitude")
                } else if rate.is_none() {
                    Some("angular_rate")
                } else if selected_goal
                    && sampler.missing_orbit()
                    && goal.is_some_and(|g| g.requires_orbit())
                {
                    Some("orbit")
                } else if sampler.wheel_speeds.is_some()
                    && self.needs_wheel_momenta(ctrl_idx)
                    && wheel_momenta.iter().any(|h| !h.is_finite())
                {
                    Some("wheel_momentum")
                } else {
                    None
                };
                if let Some(signal) = missing.filter(|_| needs_estimate) {
                    if policy.strict {
                        return Err(format!(
                            "satellite sat_{:03}, t={t} s, ADCS mode {}: controller needs {signal}",
                            policy.member, self.active_adcs_mode
                        ));
                    }
                    self.wheel_commands.fill(0.0);
                    self.dipole_commands.fill(0.0);
                    self.apply_plant_limits(runtime);
                    return Ok(());
                }
                (q.unwrap_or([1.0, 0.0, 0.0, 0.0]), rate.unwrap_or([0.0; 3]))
            } else {
                controller_attitude(
                    y,
                    sampler.has_estimator().then_some(sampler.estimate_slice()),
                )
            };
            // Free roll depends on the feedback attitude even with an exact
            // orbit. The geometric goal is evaluated separately in record().
            let (q_goal, w_goal) = if selected_goal && (needs_estimate || sampler.onboard.is_none())
            {
                // Check only after the current GNSS sample, and only if the
                // active controller consumes a goal that needs navigation.
                // OBC bindings can add goal objects after the ADCS kind table
                // has been compiled. Ask the object that evaluate_goal uses.
                let goal = self
                    .adcs_sm_rt
                    .goal_objects
                    .get(self.active_adcs_goal as usize)
                    .ok_or_else(|| format!("Unknown ADCS goal {}", self.active_adcs_goal))?;
                if needs_estimate
                    && goal.requires_orbit()
                    && sampler
                        .orbit
                        .as_ref()
                        .is_some_and(|orbit| orbit.use_estimated && !orbit.estimate.valid)
                {
                    return Err(format!(
                        "Controller goal requires an orbit estimate before the first GNSS fix \
                         (ADCS mode {}, t={t} s). Enable GNSS or supply an OrbitEKF prior.",
                        self.active_adcs_mode
                    ));
                }
                let use_attitude = sampler.onboard.is_some()
                    || (sampler.has_estimator() && sampler.health == Health::Valid);
                let state = if use_attitude || sampler.uses_estimated_orbit() {
                    sampler.goal_state_into(y, &mut self.scratch_goal);
                    if use_attitude {
                        self.scratch_goal[..4].copy_from_slice(&q_est);
                    }
                    if sampler.onboard.is_some() {
                        self.scratch_goal[4..7].copy_from_slice(&w_est);
                        if sampler.missing_orbit() {
                            self.scratch_goal[7..13].fill(0.0);
                        }
                    }
                    self.scratch_goal.as_slice()
                } else {
                    y
                };
                evaluate_goal(
                    self.active_adcs_goal as usize,
                    &self.adcs_sm_rt,
                    // The goal uses only attitude, rate and orbit. A missing
                    // encoder belongs to the separate wheel-input check above.
                    &state[..13],
                    jd,
                    self.mu,
                )?
            } else {
                ([f64::NAN; 4], [f64::NAN; 3])
            };

            let goal_axis = if self.ctrl_rt.kinds.get(ctrl_idx) == Some(&CTRL_MAGSPIN) {
                self.adcs_sm_rt
                    .goal_objects
                    .get(self.active_adcs_goal as usize)
                    .map_or([0.0, 0.0, 1.0], |goal| goal.pointing_axis())
            } else {
                [0.0, 0.0, 1.0]
            };
            let output = step_controller_with_goal_axis(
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
                goal_axis,
            )?;

            if (self.ctrl_log_flags & mask::FEEDFORWARD_TORQUE) != 0 {
                self.scratch_ctrl[7..10].copy_from_slice(&output.feedforward_torque);
            }
            if (self.ctrl_log_flags & mask::FEEDFORWARD_ATTITUDE) != 0 {
                self.scratch_ctrl[10..14].copy_from_slice(&output.feedforward_attitude);
            }
            if (self.ctrl_log_flags & mask::FEEDFORWARD_RATE) != 0 {
                self.scratch_ctrl[14..17].copy_from_slice(&output.feedforward_rate);
            }
            if (self.ctrl_log_flags & mask::REFERENCE_TORQUE) != 0 {
                self.scratch_ctrl[17..20].copy_from_slice(&output.reference_torque);
            }

            self.apply_plant_limits(runtime);
        }
        Ok(())
    }

    /// Goal of the active ADCS goal at the state `y`, written to the goal
    /// log fields. NaN without a state machine or with no goal.
    fn log_goal(&mut self, y: &[f64], jd: f64) -> Result<(), String> {
        let (q_goal, w_goal) = if self.has_adcs_sm && self.active_adcs_goal > 0 {
            evaluate_goal(
                self.active_adcs_goal as usize,
                &self.adcs_sm_rt,
                y,
                jd,
                self.mu,
            )?
        } else {
            ([f64::NAN; 4], [f64::NAN; 3])
        };
        if (self.ctrl_log_flags & mask::GOAL_ATTITUDE) != 0 {
            self.scratch_ctrl[0..4].copy_from_slice(&q_goal);
        }
        if (self.ctrl_log_flags & mask::GOAL_RATE) != 0 {
            self.scratch_ctrl[4..7].copy_from_slice(&w_goal);
        }
        Ok(())
    }

    /// Append one recorded row at time `t` and state `y`. Rows between ADCS
    /// ticks hold the latest modes, feedforward, reference and commands
    /// (zero-order hold), and the goal is evaluated at the row's state, as in
    /// the Python and C++ backends.
    pub fn record(&mut self, t: f64, y: &[f64]) -> Result<(), String> {
        self.recorded_rows += 1;
        if self.has_obc || self.has_adcs_sm {
            self.sm_trace.extend_from_slice(&self.scratch_sm);
        }
        if (self.ctrl_log_flags & mask::GOAL) != 0 {
            self.log_goal(y, self.epoch_jd + t / 86400.0)?;
        }
        if (self.ctrl_log_flags & mask::FIXED) != 0 {
            self.ctrl_log.extend_from_slice(&self.scratch_ctrl);
        }
        if (self.ctrl_log_flags & mask::COMMANDED_WHEEL_TORQUE) != 0 {
            self.cmd_rw_log.extend_from_slice(&self.wheel_commands);
        }
        if (self.ctrl_log_flags & mask::COMMANDED_MAGNETIC_DIPOLE) != 0 {
            self.cmd_mtq_log.extend_from_slice(&self.dipole_commands);
        }
        if (self.ctrl_log_flags & mask::THRUSTER_ENABLED) != 0 {
            self.thruster_log
                .extend(self.thruster_enabled.iter().map(|&on| if on { 1.0 } else { 0.0 }));
        }
        Ok(())
    }
}
