use std::collections::BTreeMap;
use std::sync::Arc;

use adcs_subsystem::goals::{CoordinateGoal, Goal, NoGoal};
use frames_native::ecef_to_gcrf_matrix_native;
use nalgebra::Vector3;

use super::fdir::FdirMonitorSpec;
use super::obc_subsystem::OBCSubsystem;
use super::state_machine::{ADCSBinding, HardwareMaskSpec, Mode, Trigger};

#[path = "../../helpers/math/time/time_grid.rs"]
mod time_grid;
use self::time_grid::time_reached;

pub const FDIR_ANGULAR_RATE: i64 = 1;
pub const FDIR_WHEEL_SAT: i64 = 2;
pub const FDIR_ACE: i64 = 3;
pub const FDIR_COV: i64 = 4;
pub const OMEGA_EARTH: f64 = frames_native::EARTH_ROTATION_RATE_RAD_S;
pub const R_EARTH_M: f64 = 6378137.0;
pub const OBC_WORK_BASE: usize = 6;

pub const COND_AND: i64 = 1;
pub const COND_OR: i64 = 2;
pub const COND_NOT: i64 = 3;
pub const COND_RATE_BELOW: i64 = 4;
pub const COND_RATE_ABOVE: i64 = 5;
pub const COND_ACE_BELOW: i64 = 6;
pub const COND_ACE_ABOVE: i64 = 7;
pub const COND_WHEEL_ABOVE: i64 = 8;
pub const COND_WHEEL_BELOW: i64 = 9;
pub const COND_COV_ABOVE: i64 = 10;
pub const COND_COV_BELOW: i64 = 11;
pub const COND_IN_ECLIPSE: i64 = 12;
pub const COND_AFTER: i64 = 13;
pub const COND_IN_FOV: i64 = 14;
pub const COND_HOLD_FOR: i64 = 15;
pub const COND_MISSION_TIME_AFTER: i64 = 16;
pub const COND_GS_ELEV_ABOVE: i64 = 17;
pub const COND_SUN_ANGLE_BELOW: i64 = 18;
pub const COND_SUN_ANGLE_ABOVE: i64 = 19;
pub const COND_ALT_BELOW: i64 = 20;
pub const COND_ALT_ABOVE: i64 = 21;
pub const COND_WHEEL_SAT_BELOW: i64 = 22;
pub const COND_WHEEL_SAT_ABOVE: i64 = 23;
pub const COND_RATE_ERR_BELOW: i64 = 24;
pub const COND_RATE_ERR_ABOVE: i64 = 25;
pub const COND_EST_VALID: i64 = 26;

const CONDITION_STACK_SIZE: usize = 32;

// Count live operands in evaluation order. A flat And or Or reduces each
// pair immediately, whereas right-nested expressions retain earlier values.
fn check_condition_stack(ops: &[i64]) -> Result<(), String> {
    let mut depth = 0_usize;
    for &kind in ops {
        match kind {
            COND_AND | COND_OR => depth -= 1,
            COND_NOT | COND_HOLD_FOR => {}
            _ => {
                depth += 1;
                if depth > CONDITION_STACK_SIZE {
                    return Err(format!(
                        "OBC condition exceeds the limit of {CONDITION_STACK_SIZE} simultaneous operands"
                    ));
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Default)]
pub struct GoalTable {
    pub objects: Vec<Arc<dyn Goal + Send + Sync>>,
    pub names: Vec<String>,
}

impl GoalTable {
    pub fn new() -> Self {
        Self {
            objects: vec![Arc::new(NoGoal)],
            names: vec!["NoGoal".to_string()],
        }
    }

    pub fn register_named(
        &mut self,
        goal: Option<Arc<dyn Goal + Send + Sync>>,
        type_name: &str,
    ) -> usize {
        let Some(g) = goal else {
            return 0;
        };
        if type_name == "NoGoal" {
            return 0;
        }
        let idx = self.objects.len();
        self.objects.push(g);
        self.names.push(type_name.to_string());
        idx
    }
}

#[derive(Clone, Debug)]
pub struct OBCRuntime {
    pub enabled: bool,
    pub initial_state: usize,
    pub n_states: usize,
    pub tc_trans_start: Vec<usize>,
    pub tc_trans_end: Vec<usize>,
    pub tc_trans_code: Vec<i64>,
    pub tc_trans_target: Vec<usize>,
    pub tc_trans_goal: Vec<i64>,
    pub fov_trans_start: Vec<usize>,
    pub fov_trans_end: Vec<usize>,
    pub fov_ecef: Vec<[f64; 3]>,
    pub fov_cos_limit: Vec<f64>,
    pub fov_negate: Vec<bool>,
    pub fov_target: Vec<usize>,
    pub fov_goal: Vec<i64>,
    /// Timed transitions, one clock each: a top-level After, a Completion, a
    /// Mode.duration with auto_target, or an After inside a condition (target
    /// -1, only its clock is used). `after_src_mask[i * n_states + s]` is true
    /// when timer `i` belongs to a transition (or mode) whose source set
    /// contains leaf state `s`. A clock starts when its source set is entered
    /// and keeps running while the old and the new state are both in the set (a
    /// parent-level timer across a submode switch), the rule of the HoldFor
    /// timers below.
    pub n_after_timers: usize,
    pub after_src_mask: Vec<bool>,
    pub after_duration: Vec<f64>,
    pub after_target: Vec<i64>,
    pub after_priority: Vec<i32>,
    pub state_adcs_mode: Vec<i64>,
    pub state_adcs_goal: Vec<i64>,
    pub state_sensor_mask: Vec<Vec<i8>>,
    pub state_rw_mask: Vec<Vec<i8>>,
    pub state_mtq_mask: Vec<Vec<i8>>,
    pub state_thruster_mask: Vec<Vec<i8>>,
    /// Top-level mode index per OBC state; an ACE debounce timer resets when the
    /// top-level mode changes.
    pub state_root: Vec<usize>,
    pub tc_trans_sensor_mask: Vec<Vec<i8>>,
    pub tc_trans_rw_mask: Vec<Vec<i8>>,
    pub tc_trans_mtq_mask: Vec<Vec<i8>>,
    pub tc_trans_thruster_mask: Vec<Vec<i8>>,
    pub tc_times: Vec<f64>,
    pub tc_codes: Vec<i64>,
    pub tc_goals: Vec<i64>,
    pub fdir_enabled: bool,
    pub fdir_safe_state: usize,
    pub fdir_monitor_kinds: Vec<i64>,
    pub fdir_monitor_thresholds: Vec<f64>,
    pub fdir_monitor_targets: Vec<usize>,
    /// Per-monitor ACE debounce (seconds, 0 = trip immediately) and the work
    /// slot holding "above threshold since" (-1 when no debounce timer needed).
    pub fdir_monitor_durations: Vec<f64>,
    pub fdir_monitor_ace_slot: Vec<i64>,
    /// Per (monitor, state) scope: true while the monitor is evaluated there.
    pub fdir_monitor_scope: Vec<Vec<bool>>,
    pub fdir_trans_start: Vec<usize>,
    pub fdir_trans_end: Vec<usize>,
    pub fdir_trans_monitor: Vec<i64>,
    pub fdir_trans_target: Vec<usize>,
    pub cond_trans_start: Vec<usize>,
    pub cond_trans_end: Vec<usize>,
    pub cond_trans_op_start: Vec<usize>,
    pub cond_trans_op_end: Vec<usize>,
    pub cond_trans_target: Vec<usize>,
    pub cond_trans_goal: Vec<i64>,
    pub cond_op_kind: Vec<i64>,
    pub cond_op_param: Vec<f64>,
    pub cond_op_fov_idx: Vec<i64>,
    pub cond_fov_ecef: Vec<[f64; 3]>,
    pub cond_fov_cos: Vec<f64>,
    pub cond_fov_negate: Vec<bool>,
    pub cond_sun_boresights: Vec<[f64; 3]>,
    pub cond_sun_cos: Vec<f64>,
    pub rw_max_momentum: Vec<f64>,
    pub n_hold_timers: usize,
    /// `hold_src_mask[i * n_states + s]` is true when HoldFor timer `i` belongs to
    /// a transition whose source set contains leaf state `s`. Entering a state
    /// restarts every timer except those whose transition is active in both the
    /// old and the new state (a parent-level HoldFor across a submode switch).
    pub hold_src_mask: Vec<bool>,
    pub has_ace_cond: bool,
    pub has_eclipse_cond: bool,
    pub has_sun_cond: bool,
    pub has_rate_err_cond: bool,
    pub mode_names: Vec<String>,
}

fn disabled_runtime() -> OBCRuntime {
    OBCRuntime {
        enabled: false,
        initial_state: 0,
        n_states: 0,
        tc_trans_start: Vec::new(),
        tc_trans_end: Vec::new(),
        tc_trans_code: Vec::new(),
        tc_trans_target: Vec::new(),
        tc_trans_goal: Vec::new(),
        fov_trans_start: Vec::new(),
        fov_trans_end: Vec::new(),
        fov_ecef: Vec::new(),
        fov_cos_limit: Vec::new(),
        fov_negate: Vec::new(),
        fov_target: Vec::new(),
        fov_goal: Vec::new(),
        n_after_timers: 0,
        after_src_mask: Vec::new(),
        after_duration: Vec::new(),
        after_target: Vec::new(),
        after_priority: Vec::new(),
        state_adcs_mode: Vec::new(),
        state_adcs_goal: Vec::new(),
        state_sensor_mask: Vec::new(),
        state_rw_mask: Vec::new(),
        state_mtq_mask: Vec::new(),
        state_thruster_mask: Vec::new(),
        state_root: Vec::new(),
        tc_trans_sensor_mask: Vec::new(),
        tc_trans_rw_mask: Vec::new(),
        tc_trans_mtq_mask: Vec::new(),
        tc_trans_thruster_mask: Vec::new(),
        tc_times: vec![f64::INFINITY],
        tc_codes: vec![-1],
        tc_goals: vec![-1],
        fdir_enabled: false,
        fdir_safe_state: 0,
        fdir_monitor_kinds: Vec::new(),
        fdir_monitor_thresholds: Vec::new(),
        fdir_monitor_targets: Vec::new(),
        fdir_monitor_durations: Vec::new(),
        fdir_monitor_ace_slot: Vec::new(),
        fdir_monitor_scope: Vec::new(),
        fdir_trans_start: Vec::new(),
        fdir_trans_end: Vec::new(),
        fdir_trans_monitor: Vec::new(),
        fdir_trans_target: Vec::new(),
        cond_trans_start: Vec::new(),
        cond_trans_end: Vec::new(),
        cond_trans_op_start: Vec::new(),
        cond_trans_op_end: Vec::new(),
        cond_trans_target: Vec::new(),
        cond_trans_goal: Vec::new(),
        cond_op_kind: Vec::new(),
        cond_op_param: Vec::new(),
        cond_op_fov_idx: Vec::new(),
        cond_fov_ecef: Vec::new(),
        cond_fov_cos: Vec::new(),
        cond_fov_negate: Vec::new(),
        cond_sun_boresights: Vec::new(),
        cond_sun_cos: Vec::new(),
        rw_max_momentum: Vec::new(),
        n_hold_timers: 0,
        hold_src_mask: Vec::new(),
        has_ace_cond: false,
        has_eclipse_cond: false,
        has_sun_cond: false,
        has_rate_err_cond: false,
        mode_names: Vec::new(),
    }
}

fn resolve_target(
    name: &str,
    modes_by_name: &BTreeMap<String, &Mode>,
    leaf_ids: &BTreeMap<String, usize>,
) -> Result<usize, String> {
    if let Some(&id) = leaf_ids.get(name) {
        return Ok(id);
    }
    if let Some(mode) = modes_by_name.get(name) {
        if !mode.submodes.is_empty() {
            if let Some(ref sub) = mode.initial_submode {
                let full = format!("{name}.{sub}");
                if let Some(&id) = leaf_ids.get(&full) {
                    return Ok(id);
                }
            }
        }
    }
    Err(format!("unknown target mode {name:?}"))
}

fn resolve_sources(
    pattern: &str,
    modes_by_name: &BTreeMap<String, &Mode>,
    leaf_names: &[String],
    leaf_ids: &BTreeMap<String, usize>,
) -> Result<Vec<usize>, String> {
    if pattern == "*" {
        return Ok((0..leaf_names.len()).collect());
    }
    if let Some(prefix_base) = pattern.strip_suffix(".*") {
        let prefix = format!("{prefix_base}.");
        let matched: Vec<usize> = leaf_names
            .iter()
            .filter(|n| n.starts_with(&prefix))
            .map(|n| leaf_ids[n])
            .collect();
        if matched.is_empty() {
            return Err(format!("transition source {pattern:?} matched no modes"));
        }
        return Ok(matched);
    }
    if let Some(&id) = leaf_ids.get(pattern) {
        return Ok(vec![id]);
    }
    if let Some(mode) = modes_by_name.get(pattern) {
        if !mode.submodes.is_empty() {
            let prefix = format!("{pattern}.");
            return Ok(leaf_names
                .iter()
                .filter(|n| n.starts_with(&prefix))
                .map(|n| leaf_ids[n])
                .collect());
        }
    }
    Err(format!("unknown transition source {pattern:?}"))
}

fn compile_mask(
    spec: Option<&HardwareMaskSpec>,
    names: &[&str],
    aliases: &[&str],
    other_groups: &[&[&str]],
    other_aliases: &[&str],
) -> Result<Vec<i8>, String> {
    let mut mask = vec![-1_i8; names.len()];
    let Some(map) = spec else {
        return Ok(mask);
    };
    for (key, &val) in map {
        if aliases.contains(&key.as_str()) {
            mask.fill(i8::from(val));
            continue;
        }
        let mut matched = false;
        for (i, &dev) in names.iter().enumerate() {
            if dev == key {
                mask[i] = i8::from(val);
                matched = true;
            }
        }
        if !matched
            && !other_groups.iter().any(|g| g.contains(&key.as_str()))
            && !other_aliases.contains(&key.as_str())
        {
            return Err(format!("unknown hardware reference in state machine: {key:?}"));
        }
    }
    Ok(mask)
}

pub fn prepare_obc(
    obc: Option<&OBCSubsystem>,
    adcs_mode_to_id: &BTreeMap<String, usize>,
    goal_table: Option<&mut GoalTable>,
    sensor_names: &[&str],
    rw_names: &[&str],
    mtq_names: &[&str],
    thruster_names: &[&str],
) -> Result<OBCRuntime, String> {
    prepare_obc_with_rw_limits(
        obc,
        adcs_mode_to_id,
        goal_table,
        sensor_names,
        rw_names,
        mtq_names,
        thruster_names,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_obc_with_rw_limits(
    obc: Option<&OBCSubsystem>,
    adcs_mode_to_id: &BTreeMap<String, usize>,
    goal_table: Option<&mut GoalTable>,
    sensor_names: &[&str],
    rw_names: &[&str],
    mtq_names: &[&str],
    thruster_names: &[&str],
    rw_max_momentum: &[f64],
) -> Result<OBCRuntime, String> {
    let Some(obc) = obc else {
        return Ok(disabled_runtime());
    };
    let Some(ref sm) = obc.state_machine else {
        return Ok(disabled_runtime());
    };

    let mut local_gt = GoalTable::new();
    let gt = goal_table.unwrap_or(&mut local_gt);

    let mut modes_by_name = BTreeMap::new();
    for m in &sm.modes {
        modes_by_name.insert(m.name.clone(), m);
    }

    let mut leaf_names = Vec::new();
    let mut leaf_modes: Vec<&Mode> = Vec::new();
    let mut leaf_parents: Vec<Option<&Mode>> = Vec::new();
    let mut leaf_roots: Vec<usize> = Vec::new();
    for (root_idx, m) in sm.modes.iter().enumerate() {
        if !m.submodes.is_empty() {
            for sub in &m.submodes {
                leaf_names.push(format!("{}.{}", m.name, sub.name));
                leaf_modes.push(sub);
                leaf_parents.push(Some(m));
                leaf_roots.push(root_idx);
            }
        } else {
            leaf_names.push(m.name.clone());
            leaf_modes.push(m);
            leaf_parents.push(None);
            leaf_roots.push(root_idx);
        }
    }

    let mut leaf_ids = BTreeMap::new();
    for (idx, name) in leaf_names.iter().enumerate() {
        leaf_ids.insert(name.clone(), idx);
    }
    let n_states = leaf_names.len();
    let initial_state = resolve_target(&sm.initial, &modes_by_name, &leaf_ids)?;

    let mut cmd_to_code: BTreeMap<String, i64> = BTreeMap::new();
    let mut get_cmd_code = |cmd: &str| -> i64 {
        if let Some(&c) = cmd_to_code.get(cmd) {
            c
        } else {
            let c = cmd_to_code.len() as i64;
            cmd_to_code.insert(cmd.to_string(), c);
            c
        }
    };

    // Timed transitions; the index is the work slot of the clock. Mode.duration
    // timers go last, so a Completion on the same mode wins a tie against that
    // mode's auto_target.
    struct AfterTimer {
        duration: f64,
        target: i64,
        priority: i32,
        sources: Vec<usize>,
    }
    let mut mode_auto_timers: Vec<AfterTimer> = Vec::new();
    for m in &sm.modes {
        if let (false, Some(dur), Some(auto_t)) =
            (m.submodes.is_empty(), m.duration, m.auto_target.as_ref())
        {
            let prefix = format!("{}.", m.name);
            mode_auto_timers.push(AfterTimer {
                duration: dur,
                target: resolve_target(auto_t, &modes_by_name, &leaf_ids)? as i64,
                priority: 0,
                sources: leaf_names
                    .iter()
                    .filter(|n| n.starts_with(&prefix))
                    .map(|n| leaf_ids[n])
                    .collect(),
            });
        }
    }
    let mut state_adcs_mode = vec![-1_i64; n_states];
    let mut state_adcs_goal = vec![-1_i64; n_states];
    let mut state_sensor_mask = vec![vec![-1_i8; sensor_names.len()]; n_states];
    let mut state_rw_mask = vec![vec![-1_i8; rw_names.len()]; n_states];
    let mut state_mtq_mask = vec![vec![-1_i8; mtq_names.len()]; n_states];
    let mut state_thruster_mask = vec![vec![-1_i8; thruster_names.len()]; n_states];

    for idx in 0..n_states {
        let leaf = leaf_modes[idx];
        let parent = leaf_parents[idx];

        if let (Some(dur), Some(auto_t)) = (leaf.duration, leaf.auto_target.as_ref()) {
            let mut target_name = auto_t.clone();
            if let Some(p) = parent {
                if !target_name.contains('.') {
                    let scoped = format!("{}.{}", p.name, target_name);
                    if leaf_ids.contains_key(&scoped) {
                        target_name = scoped;
                    }
                }
            }
            mode_auto_timers.push(AfterTimer {
                duration: dur,
                target: resolve_target(&target_name, &modes_by_name, &leaf_ids)? as i64,
                priority: 0,
                sources: vec![idx],
            });
        }

        let binding = leaf
            .bindings
            .adcs
            .as_ref()
            .or_else(|| parent.and_then(|p| p.bindings.adcs.as_ref()));
        if let Some(b) = binding {
            match b {
                ADCSBinding::ModeName(m_name) => {
                    let Some(&id) = adcs_mode_to_id.get(m_name) else {
                        return Err(format!(
                            "OBC binding references unknown ADCS mode {m_name:?}"
                        ));
                    };
                    state_adcs_mode[idx] = id as i64;
                }
                ADCSBinding::GoalOnly(g) => {
                    state_adcs_goal[idx] = gt.register_named(Some(g.clone()), "Goal") as i64;
                }
                ADCSBinding::ModeAndGoal(m_name, g) => {
                    let Some(&id) = adcs_mode_to_id.get(m_name) else {
                        return Err(format!(
                            "OBC binding references unknown ADCS mode {m_name:?}"
                        ));
                    };
                    state_adcs_mode[idx] = id as i64;
                    state_adcs_goal[idx] = gt.register_named(Some(g.clone()), "Goal") as i64;
                }
            }
        }

        let sensor_binding = leaf
            .bindings
            .sensors
            .as_ref()
            .or_else(|| parent.and_then(|p| p.bindings.sensors.as_ref()));
        if sensor_binding.is_some() {
            state_sensor_mask[idx] = compile_mask(
                sensor_binding,
                sensor_names,
                &["*", "all", "sensors"],
                &[],
                &[],
            )?;
        }

        let actuator_binding = leaf
            .bindings
            .actuators
            .as_ref()
            .or_else(|| parent.and_then(|p| p.bindings.actuators.as_ref()));
        if actuator_binding.is_some() {
            state_rw_mask[idx] = compile_mask(
                actuator_binding,
                rw_names,
                &["*", "all", "actuators", "reaction_wheels", "ReactionWheel"],
                &[mtq_names, thruster_names],
                &["magnetorquers", "Magnetorquer", "thrusters", "Thruster"],
            )?;
            state_mtq_mask[idx] = compile_mask(
                actuator_binding,
                mtq_names,
                &["*", "all", "actuators", "magnetorquers", "Magnetorquer"],
                &[rw_names, thruster_names],
                &["reaction_wheels", "ReactionWheel", "thrusters", "Thruster"],
            )?;
            state_thruster_mask[idx] = compile_mask(
                actuator_binding,
                thruster_names,
                &["*", "all", "actuators", "thrusters", "Thruster"],
                &[rw_names, mtq_names],
                &["reaction_wheels", "ReactionWheel", "magnetorquers", "Magnetorquer"],
            )?;
        }
    }

    let mut monitor_to_id = BTreeMap::new();
    if let Some(ref fdir) = obc.fdir {
        for (idx, mon) in fdir.monitors.iter().enumerate() {
            monitor_to_id.insert(mon.name().to_string(), idx);
        }
    }

    struct TcRec {
        priority: i32,
        code: i64,
        target: usize,
        goal: i64,
        s_mask: Vec<i8>,
        rw_mask: Vec<i8>,
        mtq_mask: Vec<i8>,
        thruster_mask: Vec<i8>,
    }
    struct FovRec {
        priority: i32,
        ecef: [f64; 3],
        cos_limit: f64,
        negate: bool,
        target: usize,
        goal: i64,
    }
    struct FdirRec {
        priority: i32,
        mon_idx: i64,
        target: usize,
    }
    struct CondRec {
        priority: i32,
        op_start: usize,
        op_end: usize,
        target: usize,
        goal: i64,
    }
    let mut per_state_cond: Vec<Vec<CondRec>> = (0..n_states).map(|_| Vec::new()).collect();
    #[derive(Default)]
    struct CondCompileCtx {
        op_kind: Vec<i64>,
        op_param: Vec<f64>,
        op_fov_idx: Vec<i64>,
        fov_ecef: Vec<[f64; 3]>,
        fov_cos: Vec<f64>,
        fov_negate: Vec<bool>,
        sun_boresights: Vec<[f64; 3]>,
        sun_cos: Vec<f64>,
        n_hold_timers: usize,
        after_timers: Vec<AfterTimer>,
        // Source leaves of the transition being compiled.
        cur_sources: Vec<usize>,
        has_ace_cond: bool,
        has_eclipse_cond: bool,
        has_sun_cond: bool,
        has_rate_err_cond: bool,
    }
    let mut cctx = CondCompileCtx::default();
    let mut hold_sources: Vec<Vec<usize>> = Vec::new();

    fn compile_cond(trig: &Trigger, c: &mut CondCompileCtx) -> Result<(), String> {
        match trig {
            Trigger::And(a) => {
                compile_cond(&a.triggers[0], c)?;
                for sub in &a.triggers[1..] {
                    compile_cond(sub, c)?;
                    c.op_kind.push(COND_AND);
                    c.op_param.push(0.0);
                    c.op_fov_idx.push(-1);
                }
                Ok(())
            }
            Trigger::Or(o) => {
                compile_cond(&o.triggers[0], c)?;
                for sub in &o.triggers[1..] {
                    compile_cond(sub, c)?;
                    c.op_kind.push(COND_OR);
                    c.op_param.push(0.0);
                    c.op_fov_idx.push(-1);
                }
                Ok(())
            }
            Trigger::Not(n) => {
                compile_cond(&n.trigger, c)?;
                c.op_kind.push(COND_NOT);
                c.op_param.push(0.0);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::RateBelow(t) => {
                c.op_kind.push(COND_RATE_BELOW);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::RateAbove(t) => {
                c.op_kind.push(COND_RATE_ABOVE);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::ACEBelow(t) => {
                c.has_ace_cond = true;
                c.op_kind.push(COND_ACE_BELOW);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::ACEAbove(t) => {
                c.has_ace_cond = true;
                c.op_kind.push(COND_ACE_ABOVE);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::WheelAbove(t) => {
                c.op_kind.push(COND_WHEEL_ABOVE);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::WheelBelow(t) => {
                c.op_kind.push(COND_WHEEL_BELOW);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::CovarianceAbove(t) => {
                c.op_kind.push(COND_COV_ABOVE);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::CovarianceBelow(t) => {
                c.op_kind.push(COND_COV_BELOW);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::InEclipse(e) => {
                c.has_eclipse_cond = true;
                c.op_kind.push(COND_IN_ECLIPSE);
                c.op_param.push(0.0);
                c.op_fov_idx.push(-1);
                if e.negate {
                    c.op_kind.push(COND_NOT);
                    c.op_param.push(0.0);
                    c.op_fov_idx.push(-1);
                }
                Ok(())
            }
            Trigger::After(a) => {
                c.op_kind.push(COND_AFTER);
                c.op_param.push(a.duration);
                c.op_fov_idx.push(c.after_timers.len() as i64);
                c.after_timers.push(AfterTimer {
                    duration: a.duration,
                    target: -1,
                    priority: 0,
                    sources: c.cur_sources.clone(),
                });
                Ok(())
            }
            Trigger::HoldFor(hf) => {
                compile_cond(&hf.trigger, c)?;
                let hidx = c.n_hold_timers as i64;
                c.n_hold_timers += 1;
                c.op_kind.push(COND_HOLD_FOR);
                c.op_param.push(hf.duration);
                c.op_fov_idx.push(hidx);
                Ok(())
            }
            Trigger::MissionTimeAfter(mt) => {
                c.op_kind.push(COND_MISSION_TIME_AFTER);
                c.op_param.push(mt.time_s);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::InFOV(fv) => {
                let coord = CoordinateGoal::new(fv.lat, fv.lon, Some(fv.alt_km))?;
                let fidx = c.fov_ecef.len() as i64;
                c.fov_ecef.push(coord.target_ecef_m);
                c.fov_cos.push(fv.max_off_nadir_deg.to_radians().cos());
                c.fov_negate.push(fv.negate);
                c.op_kind.push(COND_IN_FOV);
                c.op_param.push(0.0);
                c.op_fov_idx.push(fidx);
                Ok(())
            }
            Trigger::GroundStationElevationAbove(gs) => {
                let coord = CoordinateGoal::new(gs.lat, gs.lon, Some(gs.alt_km))?;
                let gs_idx = c.fov_ecef.len() as i64;
                c.fov_ecef.push(coord.target_ecef_m);
                c.fov_cos.push(gs.min_el_deg.to_radians().sin());
                c.fov_negate.push(gs.negate);
                c.op_kind.push(COND_GS_ELEV_ABOVE);
                c.op_param.push(0.0);
                c.op_fov_idx.push(gs_idx);
                Ok(())
            }
            Trigger::SunAngleBelow(sb) => {
                c.has_sun_cond = true;
                let b = sb.boresight;
                let n = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
                let sidx = c.sun_boresights.len() as i64;
                c.sun_boresights.push([b[0] / n, b[1] / n, b[2] / n]);
                c.sun_cos.push(sb.max_deg.to_radians().cos());
                c.op_kind.push(COND_SUN_ANGLE_BELOW);
                c.op_param.push(0.0);
                c.op_fov_idx.push(sidx);
                Ok(())
            }
            Trigger::SunAngleAbove(sa) => {
                c.has_sun_cond = true;
                let b = sa.boresight;
                let n = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
                let sidx = c.sun_boresights.len() as i64;
                c.sun_boresights.push([b[0] / n, b[1] / n, b[2] / n]);
                c.sun_cos.push(sa.min_deg.to_radians().cos());
                c.op_kind.push(COND_SUN_ANGLE_ABOVE);
                c.op_param.push(0.0);
                c.op_fov_idx.push(sidx);
                Ok(())
            }
            Trigger::AltitudeBelow(t) => {
                c.op_kind.push(COND_ALT_BELOW);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::AltitudeAbove(t) => {
                c.op_kind.push(COND_ALT_ABOVE);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::WheelSaturationBelow(t) => {
                c.op_kind.push(COND_WHEEL_SAT_BELOW);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::WheelSaturationAbove(t) => {
                c.op_kind.push(COND_WHEEL_SAT_ABOVE);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::RateErrorBelow(t) => {
                c.has_rate_err_cond = true;
                c.op_kind.push(COND_RATE_ERR_BELOW);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::RateErrorAbove(t) => {
                c.has_rate_err_cond = true;
                c.op_kind.push(COND_RATE_ERR_ABOVE);
                c.op_param.push(t.threshold);
                c.op_fov_idx.push(-1);
                Ok(())
            }
            Trigger::EstimatorValid(ev) => {
                c.op_kind.push(COND_EST_VALID);
                c.op_param.push(0.0);
                c.op_fov_idx.push(-1);
                if ev.negate {
                    c.op_kind.push(COND_NOT);
                    c.op_param.push(0.0);
                    c.op_fov_idx.push(-1);
                }
                Ok(())
            }
            _ => Err("unsupported condition trigger".into()),
        }
    }

    let mut per_state_tc: Vec<Vec<TcRec>> = (0..n_states).map(|_| Vec::new()).collect();
    let mut per_state_fov: Vec<Vec<FovRec>> = (0..n_states).map(|_| Vec::new()).collect();
    let mut per_state_fdir: Vec<Vec<FdirRec>> = (0..n_states).map(|_| Vec::new()).collect();

    for tr in &sm.transitions {
        let sources = resolve_sources(&tr.source, &modes_by_name, &leaf_names, &leaf_ids)?;
        let target_id = resolve_target(&tr.target, &modes_by_name, &leaf_ids)?;
        match &tr.trigger {
            Trigger::Telecommand(tc) => {
                let code = get_cmd_code(&tc.command);
                let g_idx = if let Some(ref g) = tc.goal {
                    gt.register_named(Some(g.clone()), "Goal") as i64
                } else {
                    -1
                };
                let s_m = compile_mask(
                    tc.sensors.as_ref(),
                    sensor_names,
                    &["*", "all", "sensors"],
                    &[],
                    &[],
                )?;
                let rw_m = compile_mask(
                    tc.actuators.as_ref(),
                    rw_names,
                    &["*", "all", "actuators", "reaction_wheels", "ReactionWheel"],
                    &[mtq_names, thruster_names],
                    &["magnetorquers", "Magnetorquer", "thrusters", "Thruster"],
                )?;
                let mtq_m = compile_mask(
                    tc.actuators.as_ref(),
                    mtq_names,
                    &["*", "all", "actuators", "magnetorquers", "Magnetorquer"],
                    &[rw_names, thruster_names],
                    &["reaction_wheels", "ReactionWheel", "thrusters", "Thruster"],
                )?;
                let thr_m = compile_mask(
                    tc.actuators.as_ref(),
                    thruster_names,
                    &["*", "all", "actuators", "thrusters", "Thruster"],
                    &[rw_names, mtq_names],
                    &["reaction_wheels", "ReactionWheel", "magnetorquers", "Magnetorquer"],
                )?;
                for src in sources {
                    per_state_tc[src].push(TcRec {
                        priority: tr.priority,
                        code,
                        target: target_id,
                        goal: g_idx,
                        s_mask: s_m.clone(),
                        rw_mask: rw_m.clone(),
                        mtq_mask: mtq_m.clone(),
                        thruster_mask: thr_m.clone(),
                    });
                }
            }
            Trigger::InFOV(fov) => {
                let coord = CoordinateGoal::new(fov.lat, fov.lon, Some(fov.alt_km))?;
                let cos_limit = fov.max_off_nadir_deg.to_radians().cos();
                let g_idx = if let Some(ref g) = fov.goal {
                    gt.register_named(Some(g.clone()), "Goal") as i64
                } else if !fov.negate {
                    gt.register_named(Some(Arc::new(coord.clone())), "CoordinateGoal") as i64
                } else {
                    -1
                };
                for src in sources {
                    per_state_fov[src].push(FovRec {
                        priority: tr.priority,
                        ecef: coord.target_ecef_m,
                        cos_limit,
                        negate: fov.negate,
                        target: target_id,
                        goal: g_idx,
                    });
                }
            }
            Trigger::Completion(_) => {
                let parent_duration = modes_by_name
                    .get(&tr.source)
                    .filter(|m| !m.submodes.is_empty())
                    .and_then(|m| m.duration);
                if let Some(dur) = parent_duration {
                    // The parent's own duration, counted from the entry of the parent.
                    cctx.after_timers.push(AfterTimer {
                        duration: dur,
                        target: target_id as i64,
                        priority: tr.priority,
                        sources,
                    });
                } else {
                    // One clock per source leaf, each with that leaf's duration.
                    for src in sources {
                        let Some(dur) = leaf_modes[src].duration else {
                            return Err(completion_error(
                                &tr.source,
                                &tr.target,
                                &leaf_names[src],
                            ));
                        };
                        cctx.after_timers.push(AfterTimer {
                            duration: dur,
                            target: target_id as i64,
                            priority: tr.priority,
                            sources: vec![src],
                        });
                    }
                }
            }
            Trigger::After(after) => {
                cctx.after_timers.push(AfterTimer {
                    duration: after.duration,
                    target: target_id as i64,
                    priority: tr.priority,
                    sources,
                });
            }
            Trigger::FDIRTriggered(fdir_tr) => {
                let mon_idx = match &fdir_tr.monitor {
                    None => -1,
                    Some(name) => match monitor_to_id.get(name) {
                        Some(&id) => id as i64,
                        None => {
                            return Err(format!(
                                "FDIRTriggered references unknown monitor {name:?}"
                            ))
                        }
                    },
                };
                for src in sources {
                    per_state_fdir[src].push(FdirRec {
                        priority: tr.priority,
                        mon_idx,
                        target: target_id,
                    });
                }
            }
            other => {
                let op_start = cctx.op_kind.len();
                let hold_start = cctx.n_hold_timers;
                cctx.cur_sources = sources.clone();
                compile_cond(other, &mut cctx)?;
                let op_end = cctx.op_kind.len();
                check_condition_stack(&cctx.op_kind[op_start..op_end])?;
                for _ in hold_start..cctx.n_hold_timers {
                    hold_sources.push(sources.clone());
                }
                for src in sources {
                    per_state_cond[src].push(CondRec {
                        priority: tr.priority,
                        op_start,
                        op_end,
                        target: target_id,
                        goal: -1,
                    });
                }
            }
        }
    }

    let mut tc_trans_start = vec![0; n_states];
    let mut tc_trans_end = vec![0; n_states];
    let mut tc_trans_code = Vec::new();
    let mut tc_trans_target = Vec::new();
    let mut tc_trans_goal = Vec::new();
    let mut tc_trans_sensor_mask = Vec::new();
    let mut tc_trans_rw_mask = Vec::new();
    let mut tc_trans_mtq_mask = Vec::new();
    let mut tc_trans_thruster_mask = Vec::new();
    let mut cursor = 0;
    for s in 0..n_states {
        tc_trans_start[s] = cursor;
        per_state_tc[s].sort_by(|a, b| b.priority.cmp(&a.priority));
        for e in &per_state_tc[s] {
            tc_trans_code.push(e.code);
            tc_trans_target.push(e.target);
            tc_trans_goal.push(e.goal);
            tc_trans_sensor_mask.push(e.s_mask.clone());
            tc_trans_rw_mask.push(e.rw_mask.clone());
            tc_trans_mtq_mask.push(e.mtq_mask.clone());
            tc_trans_thruster_mask.push(e.thruster_mask.clone());
            cursor += 1;
        }
        tc_trans_end[s] = cursor;
    }

    let mut fov_trans_start = vec![0; n_states];
    let mut fov_trans_end = vec![0; n_states];
    let mut fov_ecef = Vec::new();
    let mut fov_cos_limit = Vec::new();
    let mut fov_negate = Vec::new();
    let mut fov_target = Vec::new();
    let mut fov_goal = Vec::new();
    cursor = 0;
    for s in 0..n_states {
        fov_trans_start[s] = cursor;
        per_state_fov[s].sort_by(|a, b| b.priority.cmp(&a.priority));
        for e in &per_state_fov[s] {
            fov_ecef.push(e.ecef);
            fov_cos_limit.push(e.cos_limit);
            fov_negate.push(e.negate);
            fov_target.push(e.target);
            fov_goal.push(e.goal);
            cursor += 1;
        }
        fov_trans_end[s] = cursor;
    }

    let mut fdir_trans_start = vec![0; n_states];
    let mut fdir_trans_end = vec![0; n_states];
    let mut fdir_trans_monitor = Vec::new();
    let mut fdir_trans_target = Vec::new();
    cursor = 0;
    for s in 0..n_states {
        fdir_trans_start[s] = cursor;
        per_state_fdir[s].sort_by(|a, b| b.priority.cmp(&a.priority));
        for e in &per_state_fdir[s] {
            fdir_trans_monitor.push(e.mon_idx);
            fdir_trans_target.push(e.target);
            cursor += 1;
        }
        fdir_trans_end[s] = cursor;
    }

    let mut cond_trans_start = vec![0; n_states];
    let mut cond_trans_end = vec![0; n_states];
    let mut cond_trans_op_start = Vec::new();
    let mut cond_trans_op_end = Vec::new();
    let mut cond_trans_target = Vec::new();
    let mut cond_trans_goal = Vec::new();
    cursor = 0;
    for s in 0..n_states {
        cond_trans_start[s] = cursor;
        per_state_cond[s].sort_by(|a, b| b.priority.cmp(&a.priority));
        for e in &per_state_cond[s] {
            cond_trans_op_start.push(e.op_start);
            cond_trans_op_end.push(e.op_end);
            cond_trans_target.push(e.target);
            cond_trans_goal.push(e.goal);
            cursor += 1;
        }
        cond_trans_end[s] = cursor;
    }

    let mut combined = sm.timeline.clone();
    combined.extend(obc.timeline.iter().cloned());
    combined.sort_by(|a, b| time_grid::compare_times(a.0, b.0));
    let mut tc_times = Vec::with_capacity(combined.len() + 1);
    let mut tc_codes = Vec::with_capacity(combined.len() + 1);
    let mut tc_goals = Vec::with_capacity(combined.len() + 1);
    for (t, cmd, g) in combined {
        tc_times.push(t);
        tc_codes.push(get_cmd_code(&cmd));
        let g_idx = if let Some(goal_arc) = g {
            gt.register_named(Some(goal_arc), "Goal") as i64
        } else {
            -1
        };
        tc_goals.push(g_idx);
    }
    tc_times.push(f64::INFINITY);
    tc_codes.push(-1);
    tc_goals.push(-1);

    let (
        fdir_enabled,
        fdir_safe_state,
        fdir_monitor_kinds,
        fdir_monitor_thresholds,
        fdir_monitor_targets,
        fdir_monitor_durations,
        fdir_monitor_ace_slot,
        fdir_monitor_scope,
    ) = if let Some(ref fdir) = obc.fdir {
        if !fdir.monitor_specs.is_empty() {
            let safe_s = resolve_target(&fdir.safe_mode, &modes_by_name, &leaf_ids)?;
            let n_mon = fdir.monitor_specs.len();
            let mut kinds = Vec::with_capacity(n_mon);
            let mut thresholds = Vec::with_capacity(n_mon);
            let mut targets = Vec::with_capacity(n_mon);
            let mut durations = vec![0.0f64; n_mon];
            let mut ace_slot = vec![-1i64; n_mon];
            let mut scope = vec![vec![true; leaf_names.len()]; n_mon];
            let ace_timer_base = OBC_WORK_BASE
                + cctx.n_hold_timers
                + cctx.after_timers.len()
                + mode_auto_timers.len();
            let mut n_ace_timers = 0usize;
            for (i, spec) in fdir.monitor_specs.iter().enumerate() {
                let (kind, thresh, tm) = match spec {
                    FdirMonitorSpec::AngularRate(m) => {
                        (FDIR_ANGULAR_RATE, m.max_rate, m.target_mode.as_ref())
                    }
                    FdirMonitorSpec::WheelSaturation(m) => {
                        (FDIR_WHEEL_SAT, m.max_fraction, m.target_mode.as_ref())
                    }
                    FdirMonitorSpec::ACE(m) => {
                        cctx.has_ace_cond = true;
                        durations[i] = m.duration;
                        if m.duration > 0.0 {
                            ace_slot[i] = (ace_timer_base + n_ace_timers) as i64;
                            n_ace_timers += 1;
                        }
                        if let Some(ref allowed) = m.modes {
                            for idx in 0..leaf_names.len() {
                                let in_scope = allowed.iter().any(|a| {
                                    let a: &str = a.as_str();
                                    a == leaf_names[idx].as_str()
                                        || a == leaf_modes[idx].name.as_str()
                                        || a == sm.modes[leaf_roots[idx]].name.as_str()
                                });
                                scope[i][idx] = in_scope;
                            }
                        }
                        (FDIR_ACE, m.max_ace, m.target_mode.as_ref())
                    }
                    FdirMonitorSpec::Covariance(m) => {
                        (FDIR_COV, m.max_trace, m.target_mode.as_ref())
                    }
                };
                kinds.push(kind);
                thresholds.push(thresh);
                let tgt = match tm {
                    Some(m) => resolve_target(m, &modes_by_name, &leaf_ids)?,
                    None => safe_s,
                };
                targets.push(tgt);
            }
            (
                true,
                safe_s,
                kinds,
                thresholds,
                targets,
                durations,
                ace_slot,
                scope,
            )
        } else {
            (
                false,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        }
    } else {
        (
            false,
            0,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    };

    let mut hold_src_mask = vec![false; hold_sources.len() * n_states];
    for (h, srcs) in hold_sources.iter().enumerate() {
        for &src in srcs {
            hold_src_mask[h * n_states + src] = true;
        }
    }

    let mut after_timers = std::mem::take(&mut cctx.after_timers);
    after_timers.extend(mode_auto_timers);
    let mut after_src_mask = vec![false; after_timers.len() * n_states];
    for (a, timer) in after_timers.iter().enumerate() {
        for &src in &timer.sources {
            after_src_mask[a * n_states + src] = true;
        }
    }

    Ok(OBCRuntime {
        enabled: true,
        initial_state,
        n_states,
        tc_trans_start,
        tc_trans_end,
        tc_trans_code,
        tc_trans_target,
        tc_trans_goal,
        fov_trans_start,
        fov_trans_end,
        fov_ecef,
        fov_cos_limit,
        fov_negate,
        fov_target,
        fov_goal,
        n_after_timers: after_timers.len(),
        after_src_mask,
        after_duration: after_timers.iter().map(|t| t.duration).collect(),
        after_target: after_timers.iter().map(|t| t.target).collect(),
        after_priority: after_timers.iter().map(|t| t.priority).collect(),
        state_adcs_mode,
        state_adcs_goal,
        state_sensor_mask,
        state_rw_mask,
        state_mtq_mask,
        state_thruster_mask,
        state_root: leaf_roots,
        tc_trans_sensor_mask,
        tc_trans_rw_mask,
        tc_trans_mtq_mask,
        tc_trans_thruster_mask,
        tc_times,
        tc_codes,
        tc_goals,
        fdir_enabled,
        fdir_safe_state,
        fdir_monitor_kinds,
        fdir_monitor_thresholds,
        fdir_monitor_targets,
        fdir_monitor_durations,
        fdir_monitor_ace_slot,
        fdir_monitor_scope,
        fdir_trans_start,
        fdir_trans_end,
        fdir_trans_monitor,
        fdir_trans_target,
        cond_trans_start,
        cond_trans_end,
        cond_trans_op_start,
        cond_trans_op_end,
        cond_trans_target,
        cond_trans_goal,
        cond_op_kind: cctx.op_kind,
        cond_op_param: cctx.op_param,
        cond_op_fov_idx: cctx.op_fov_idx,
        cond_fov_ecef: cctx.fov_ecef,
        cond_fov_cos: cctx.fov_cos,
        cond_fov_negate: cctx.fov_negate,
        cond_sun_boresights: cctx.sun_boresights,
        cond_sun_cos: cctx.sun_cos,
        rw_max_momentum: rw_max_momentum.to_vec(),
        n_hold_timers: cctx.n_hold_timers,
        hold_src_mask,
        has_ace_cond: cctx.has_ace_cond,
        has_eclipse_cond: cctx.has_eclipse_cond,
        has_sun_cond: cctx.has_sun_cond,
        has_rate_err_cond: cctx.has_rate_err_cond,
        mode_names: leaf_names,
    })
}

/// Mutable scalar state: `[state, tc_idx, next_timed_t, fdir_latched,
/// next_fov_t, enter_t, *hold_t, *after_t, *ace_t]`. `after_t[i]` is the start
/// time of timed transition `i` (-1 while its source set is not occupied);
/// `next_timed_t` is the earliest deadline among the ones that can fire in the
/// current state.
pub fn init_obc_work(runtime: &OBCRuntime) -> Vec<f64> {
    let n_ace = runtime.fdir_monitor_ace_slot.iter().filter(|&&s| s >= 0).count();
    let after_base = OBC_WORK_BASE + runtime.n_hold_timers;
    let mut work = vec![-1.0; after_base + runtime.n_after_timers + n_ace];
    work[0] = runtime.initial_state as f64;
    work[1] = 0.0;
    work[2] = f64::INFINITY;
    work[3] = 0.0;
    work[4] = 0.0;
    work[5] = 0.0;
    for i in 0..runtime.n_after_timers {
        if runtime.after_src_mask[i * runtime.n_states + runtime.initial_state] {
            work[after_base + i] = 0.0;
            if runtime.after_target[i] >= 0 {
                work[2] = work[2].min(runtime.after_duration[i]);
            }
        }
    }
    work
}

/// Store the earliest deadline of the timed transitions of `state`.
#[inline]
fn refresh_next_timed(state: usize, obc: &OBCRuntime, work: &mut [f64]) {
    let after_base = OBC_WORK_BASE + obc.n_hold_timers;
    let mut next_t = f64::INFINITY;
    for i in 0..obc.n_after_timers {
        if obc.after_target[i] >= 0 && obc.after_src_mask[i * obc.n_states + state] {
            let deadline = work[after_base + i] + obc.after_duration[i];
            if deadline < next_t {
                next_t = deadline;
            }
        }
    }
    work[2] = next_t;
}

/// Restart the After and HoldFor timers of a condition transition that fired.
/// Taking a transition leaves its source, so its timers start again even when
/// the target lies inside its own source set (a parent-level or `*` transition
/// into one of its own leaves).
#[inline]
fn restart_fired_timers(
    op_start: usize,
    op_end: usize,
    state: usize,
    elapsed_s: f64,
    obc: &OBCRuntime,
    work: &mut [f64],
) {
    let after_base = OBC_WORK_BASE + obc.n_hold_timers;
    for idx in op_start..op_end {
        match obc.cond_op_kind[idx] {
            COND_AFTER => {
                let timer = obc.cond_op_fov_idx[idx] as usize;
                if obc.after_src_mask[timer * obc.n_states + state] {
                    work[after_base + timer] = elapsed_s;
                }
            }
            COND_HOLD_FOR => {
                work[OBC_WORK_BASE + obc.cond_op_fov_idx[idx] as usize] = -1.0;
            }
            _ => {}
        }
    }
}

fn completion_error(source: &str, target: &str, leaf: &str) -> String {
    let location = if leaf == source {
        format!("mode '{leaf}'")
    } else {
        format!("mode '{leaf}' (matched by source '{source}')")
    };
    format!(
        "Completion transition '{source}' -> '{target}': {location} has no duration. \
         Completion fires when the Mode.duration of its source mode has elapsed: \
         set Mode(duration=...) on that mode, or use After(seconds) instead."
    )
}

#[inline]
fn enter_state(
    target: usize,
    elapsed_s: f64,
    obc: &OBCRuntime,
    work: &mut [f64],
    goal_override: i64,
) -> (usize, i64, i64) {
    let prev = work[0] as usize;
    work[0] = target as f64;
    work[4] = elapsed_s;
    work[5] = elapsed_s;
    // Entering a state restarts the HoldFor timers of its transitions. A timer
    // whose transition is active in both the old and the new state (a
    // parent-level HoldFor across a submode switch) keeps running.
    let ns = obc.n_states;
    let n_hold = obc.n_hold_timers;
    for i in 0..n_hold {
        let keep = prev != target
            && obc.hold_src_mask[i * ns + prev]
            && obc.hold_src_mask[i * ns + target];
        if !keep {
            work[OBC_WORK_BASE + i] = -1.0;
        }
    }
    // The clocks of the timed transitions follow the same rule: one starts when
    // its source set is entered and stops when the set is left.
    let after_base = OBC_WORK_BASE + n_hold;
    for i in 0..obc.n_after_timers {
        if obc.after_src_mask[i * ns + target] {
            let keep = prev != target && obc.after_src_mask[i * ns + prev];
            if !keep {
                work[after_base + i] = elapsed_s;
            }
        } else {
            work[after_base + i] = -1.0;
        }
    }
    refresh_next_timed(target, obc, work);
    // ACE debounce timers restart when the top-level mode changes.
    if obc.state_root[prev] != obc.state_root[target] {
        for slot in work.iter_mut().skip(after_base + obc.n_after_timers) {
            *slot = -1.0;
        }
    }
    let adcs_m = obc.state_adcs_mode[target];
    let adcs_g = if goal_override >= 0 {
        goal_override
    } else {
        obc.state_adcs_goal[target]
    };
    (target, adcs_m, adcs_g)
}

/// Avoid overflow and underflow from squaring the components before comparison.
#[inline]
pub fn rate_norm(x: f64, y: f64, z: f64) -> f64 {
    x.hypot(y).hypot(z)
}

#[allow(clippy::too_many_arguments)]
fn eval_cond_rpn(
    op_start: usize,
    op_end: usize,
    y: &[f64],
    elapsed_s: f64,
    epoch_jd: f64,
    obc: &OBCRuntime,
    work: &mut [f64],
    ace_rad: f64,
    cov_trace: f64,
    in_eclipse: bool,
    rate_err: f64,
    sun_pos: [f64; 3],
    est_valid: bool,
) -> bool {
    let mut stack = [false; CONDITION_STACK_SIZE];
    let mut sp = 0_usize;
    let body_rate = rate_norm(y[4], y[5], y[6]);
    let mut wheel_norm = 0.0;
    if y.len() > 13 {
        let mut h_sq = 0.0;
        for &h in &y[13..] {
            h_sq += h * h;
        }
        wheel_norm = h_sq.sqrt();
    }
    let mut max_sat = 0.0;
    let mut has_sat = y.len() > 13 && !obc.rw_max_momentum.is_empty();
    if has_sat {
        let n_check = (y.len() - 13).min(obc.rw_max_momentum.len());
        for j in 0..n_check {
            let h_max = obc.rw_max_momentum[j];
            if h_max > 0.0 {
                let sat = y[13 + j].abs() / h_max;
                if sat > max_sat {
                    max_sat = sat;
                }
            } else {
                has_sat = false;
                break;
            }
        }
    }
    let r_norm = (y[7] * y[7] + y[8] * y[8] + y[9] * y[9]).sqrt();
    let alt_m = r_norm - R_EARTH_M;
    for idx in op_start..op_end {
        let kind = obc.cond_op_kind[idx];
        let param = obc.cond_op_param[idx];
        match kind {
            COND_AND => {
                sp -= 1;
                let b = stack[sp];
                stack[sp - 1] = stack[sp - 1] && b;
            }
            COND_OR => {
                sp -= 1;
                let b = stack[sp];
                stack[sp - 1] = stack[sp - 1] || b;
            }
            COND_NOT => {
                stack[sp - 1] = !stack[sp - 1];
            }
            COND_RATE_BELOW => {
                stack[sp] = body_rate < param;
                sp += 1;
            }
            COND_RATE_ABOVE => {
                stack[sp] = body_rate > param;
                sp += 1;
            }
            COND_ACE_BELOW => {
                stack[sp] = ace_rad.is_finite() && ace_rad < param;
                sp += 1;
            }
            COND_ACE_ABOVE => {
                stack[sp] = ace_rad.is_finite() && ace_rad > param;
                sp += 1;
            }
            COND_WHEEL_ABOVE => {
                stack[sp] = y.len() > 13 && wheel_norm > param;
                sp += 1;
            }
            COND_WHEEL_BELOW => {
                stack[sp] = y.len() > 13 && wheel_norm < param;
                sp += 1;
            }
            // NaN means unavailable. A positive overflow exceeds every finite threshold.
            COND_COV_ABOVE => {
                stack[sp] = cov_trace > param;
                sp += 1;
            }
            COND_COV_BELOW => {
                stack[sp] = 0.0 <= cov_trace && cov_trace < param;
                sp += 1;
            }
            COND_IN_ECLIPSE => {
                stack[sp] = in_eclipse;
                sp += 1;
            }
            COND_AFTER => {
                // The clock of this transition, started when its source set was entered.
                let start_t =
                    work[OBC_WORK_BASE + obc.n_hold_timers + obc.cond_op_fov_idx[idx] as usize];
                stack[sp] = start_t >= 0.0 && time_reached(elapsed_s, start_t + param);
                sp += 1;
            }
            COND_HOLD_FOR => {
                let slot = OBC_WORK_BASE + obc.cond_op_fov_idx[idx] as usize;
                if stack[sp - 1] {
                    if work[slot] < 0.0 {
                        work[slot] = elapsed_s;
                    }
                    stack[sp - 1] = time_reached(elapsed_s, work[slot] + param);
                } else {
                    work[slot] = -1.0;
                    stack[sp - 1] = false;
                }
            }
            COND_MISSION_TIME_AFTER => {
                stack[sp] = time_reached(elapsed_s, param);
                sp += 1;
            }
            COND_IN_FOV => {
                let fidx = obc.cond_op_fov_idx[idx] as usize;
                let t_ecef = obc.cond_fov_ecef[fidx];
                let rot = ecef_to_gcrf_matrix_native(epoch_jd, epoch_jd, 0.0, 0.0);
                let t_eci = rot * Vector3::new(t_ecef[0], t_ecef[1], t_ecef[2]);
                let dx = t_eci[0] - y[7];
                let dy = t_eci[1] - y[8];
                let dz = t_eci[2] - y[9];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let rt_sq = t_ecef[0] * t_ecef[0] + t_ecef[1] * t_ecef[1] + t_ecef[2] * t_ecef[2];
                let r_horizon = (r_norm * r_norm - rt_sq).max(0.0).sqrt();
                let in_cone = if dist <= r_horizon {
                    let cos_off = -(dx * y[7] + dy * y[8] + dz * y[9]) / (dist * r_norm);
                    cos_off >= obc.cond_fov_cos[fidx]
                } else {
                    false
                };
                stack[sp] = if obc.cond_fov_negate[fidx] {
                    !in_cone
                } else {
                    in_cone
                };
                sp += 1;
            }
            COND_GS_ELEV_ABOVE => {
                let gs_idx = obc.cond_op_fov_idx[idx] as usize;
                let gs_ecef = obc.cond_fov_ecef[gs_idx];
                let rot = ecef_to_gcrf_matrix_native(epoch_jd, epoch_jd, 0.0, 0.0);
                let gs_eci = rot * Vector3::new(gs_ecef[0], gs_ecef[1], gs_ecef[2]);
                let rx = y[7] - gs_eci[0];
                let ry = y[8] - gs_eci[1];
                let rz = y[9] - gs_eci[2];
                let dist = (rx * rx + ry * ry + rz * rz).sqrt();
                let gs_norm =
                    (gs_eci[0] * gs_eci[0] + gs_eci[1] * gs_eci[1] + gs_eci[2] * gs_eci[2])
                        .sqrt();
                let in_el = if dist > 0.0 && gs_norm > 0.0 {
                    let sin_el =
                        (rx * gs_eci[0] + ry * gs_eci[1] + rz * gs_eci[2]) / (dist * gs_norm);
                    sin_el >= obc.cond_fov_cos[gs_idx]
                } else {
                    false
                };
                stack[sp] = if obc.cond_fov_negate[gs_idx] {
                    !in_el
                } else {
                    in_el
                };
                sp += 1;
            }
            COND_SUN_ANGLE_BELOW | COND_SUN_ANGLE_ABOVE => {
                let mut ok = false;
                if sun_pos[0].is_finite() && sun_pos[1].is_finite() && sun_pos[2].is_finite() {
                    let sx = sun_pos[0] - y[7];
                    let sy = sun_pos[1] - y[8];
                    let sz = sun_pos[2] - y[9];
                    let s_norm = (sx * sx + sy * sy + sz * sz).sqrt();
                    if s_norm > 0.0 {
                        let ux = sx / s_norm;
                        let uy = sy / s_norm;
                        let uz = sz / s_norm;
                        let (qw, qx, qy, qz) = (y[0], y[1], y[2], y[3]);
                        let bx = (qw * qw + qx * qx - qy * qy - qz * qz) * ux
                            + 2.0 * (qx * qy - qw * qz) * uy
                            + 2.0 * (qx * qz + qw * qy) * uz;
                        let by = 2.0 * (qx * qy + qw * qz) * ux
                            + (qw * qw - qx * qx + qy * qy - qz * qz) * uy
                            + 2.0 * (qy * qz - qw * qx) * uz;
                        let bz = 2.0 * (qx * qz - qw * qy) * ux
                            + 2.0 * (qy * qz + qw * qx) * uy
                            + (qw * qw - qx * qx - qy * qy + qz * qz) * uz;
                        let sidx = obc.cond_op_fov_idx[idx] as usize;
                        let bore = obc.cond_sun_boresights[sidx];
                        let cos_ang = bore[0] * bx + bore[1] * by + bore[2] * bz;
                        ok = if kind == COND_SUN_ANGLE_BELOW {
                            cos_ang > obc.cond_sun_cos[sidx]
                        } else {
                            cos_ang < obc.cond_sun_cos[sidx]
                        };
                    }
                }
                stack[sp] = ok;
                sp += 1;
            }
            COND_ALT_BELOW => {
                stack[sp] = alt_m < param;
                sp += 1;
            }
            COND_ALT_ABOVE => {
                stack[sp] = alt_m > param;
                sp += 1;
            }
            COND_WHEEL_SAT_BELOW => {
                stack[sp] = has_sat && max_sat < param;
                sp += 1;
            }
            COND_WHEEL_SAT_ABOVE => {
                stack[sp] = has_sat && max_sat > param;
                sp += 1;
            }
            COND_RATE_ERR_BELOW => {
                stack[sp] = 0.0 <= rate_err && rate_err < param;
                sp += 1;
            }
            COND_RATE_ERR_ABOVE => {
                stack[sp] = rate_err > param;
                sp += 1;
            }
            COND_EST_VALID => {
                stack[sp] = est_valid;
                sp += 1;
            }
            _ => {
                stack[sp] = false;
                sp += 1;
            }
        }
    }
    sp > 0 && stack[0]
}

#[allow(clippy::too_many_arguments)]
/// Evaluate a just-entered state's condition transitions without firing them.
/// Only the side effect matters: a HoldFor whose condition holds at the entry
/// tick starts its timer there, as After counts from the entry. Entries through
/// a telecommand or a timed transition get this from the condition step; FDIR, InFOV and
/// condition entries return early and call this instead.
#[allow(clippy::too_many_arguments)]
fn eval_entry_conditions(
    state: usize,
    y: &[f64],
    elapsed_s: f64,
    epoch_jd: f64,
    obc: &OBCRuntime,
    work: &mut [f64],
    ace_rad: f64,
    cov_trace: f64,
    in_eclipse: bool,
    rate_err: f64,
    sun_pos: [f64; 3],
    est_valid: bool,
) {
    for k in obc.cond_trans_start[state]..obc.cond_trans_end[state] {
        let _ = eval_cond_rpn(
            obc.cond_trans_op_start[k],
            obc.cond_trans_op_end[k],
            y,
            elapsed_s,
            epoch_jd,
            obc,
            work,
            ace_rad,
            cov_trace,
            in_eclipse,
            rate_err,
            sun_pos,
            est_valid,
        );
    }
}

/// Merge commands both within an OBC tick and between ADCS ticks.
/// A mode replaces the whole command. A goal alone keeps the queued mode.
pub fn merge_adcs_command(pending_mode: i64, pending_goal: i64, mode: i64, goal: i64) -> (i64, i64) {
    if mode >= 0 {
        (mode, goal)
    } else if goal >= 0 {
        (pending_mode, goal)
    } else {
        (pending_mode, pending_goal)
    }
}

pub fn step_obc_core(
    y: &[f64],
    elapsed_s: f64,
    epoch_jd: f64,
    dt_obc: f64,
    obc: &OBCRuntime,
    work: &mut [f64],
    ace_rad: f64,
    cov_trace: f64,
    in_eclipse: bool,
    rate_err: f64,
    sun_pos: [f64; 3],
    est_valid: bool,
) -> (usize, i64, i64, i64, i64) {
    step_obc_with_matches(
        y, elapsed_s, epoch_jd, dt_obc, obc, work, ace_rad, cov_trace, in_eclipse,
        rate_err, sun_pos, est_valid, None,
    )
}

/// Record which arrivals fired a transition, including multiple commands in
/// one tick. A fault can return before the command cursor advances at all.
#[allow(clippy::too_many_arguments)]
pub fn step_obc_with_matches(
    y: &[f64],
    elapsed_s: f64,
    epoch_jd: f64,
    dt_obc: f64,
    obc: &OBCRuntime,
    work: &mut [f64],
    ace_rad: f64,
    cov_trace: f64,
    in_eclipse: bool,
    rate_err: f64,
    sun_pos: [f64; 3],
    est_valid: bool,
    mut matches: Option<&mut [bool]>,
) -> (usize, i64, i64, i64, i64) {
    let mut state = work[0] as usize;
    let mut cmd_mode = -1_i64;
    let mut cmd_goal = -1_i64;
    let mut entered_state = -1_i64;
    let mut fired_tc_idx = -1_i64;

    if obc.fdir_enabled && work[3] == 0.0 {
        for i in 0..obc.fdir_monitor_kinds.len() {
            let mkind = obc.fdir_monitor_kinds[i];
            let limit = obc.fdir_monitor_thresholds[i];
            let tripped = match mkind {
                FDIR_ANGULAR_RATE => rate_norm(y[4], y[5], y[6]) > limit,
                FDIR_WHEEL_SAT => {
                    let mut hit = false;
                    if y.len() > 13 && !obc.rw_max_momentum.is_empty() {
                        let n_check = (y.len() - 13).min(obc.rw_max_momentum.len());
                        for j in 0..n_check {
                            let h_max = obc.rw_max_momentum[j];
                            if h_max > 0.0 && (y[13 + j].abs() / h_max) > limit {
                                hit = true;
                                break;
                            }
                        }
                    }
                    hit
                }
                FDIR_ACE => {
                    let ace_slot = obc.fdir_monitor_ace_slot[i];
                    if !obc.fdir_monitor_scope[i][state] {
                        if ace_slot >= 0 {
                            work[ace_slot as usize] = -1.0;
                        }
                        false
                    } else {
                        let above = ace_rad.is_finite() && ace_rad > limit;
                        if ace_slot >= 0 {
                            // Debounce: the error must stay above the limit for
                            // the monitor duration before commanding the target.
                            if above {
                                if work[ace_slot as usize] < 0.0 {
                                    work[ace_slot as usize] = elapsed_s;
                                }
                                time_reached(
                                    elapsed_s,
                                    work[ace_slot as usize] + obc.fdir_monitor_durations[i],
                                )
                            } else {
                                work[ace_slot as usize] = -1.0;
                                false
                            }
                        } else {
                            above
                        }
                    }
                }
                FDIR_COV => cov_trace > limit,
                _ => false,
            };
            if tripped {
                    work[3] = 1.0;
                    let mut fdir_target = obc.fdir_monitor_targets[i];
                    let f_start = obc.fdir_trans_start[state];
                    let f_end = obc.fdir_trans_end[state];
                    for k in f_start..f_end {
                        let mon_filter = obc.fdir_trans_monitor[k];
                        if mon_filter < 0 || mon_filter == i as i64 {
                            fdir_target = obc.fdir_trans_target[k];
                            break;
                        }
                    }
                    let (st, cm, cg) = enter_state(fdir_target, elapsed_s, obc, work, -1);
                    eval_entry_conditions(
                        st, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace, in_eclipse,
                        rate_err, sun_pos, est_valid,
                    );
                    return (st, cm, cg, st as i64, -1);
                }
        }
    }

    let mut tc_idx = work[1] as usize;
    let next_tc_t = obc.tc_times[tc_idx];
    let auto_t = work[2];
    if time_reached(elapsed_s, next_tc_t) || time_reached(elapsed_s, auto_t) {
        while time_reached(elapsed_s, obc.tc_times[tc_idx]) {
            let cmd = obc.tc_codes[tc_idx];
            let tl_goal = obc.tc_goals[tc_idx];
            tc_idx += 1;
            work[1] = tc_idx as f64;
            let start = obc.tc_trans_start[state];
            let end = obc.tc_trans_end[state];
            for k in start..end {
                if obc.tc_trans_code[k] == cmd {
                    let target = obc.tc_trans_target[k];
                    if target != state {
                        work[3] = 0.0;
                    }
                    let tr_goal = obc.tc_trans_goal[k];
                    let override_goal = if tl_goal >= 0 { tl_goal } else { tr_goal };
                    let (st, cm, cg) = enter_state(target, elapsed_s, obc, work, override_goal);
                    state = st;
                    entered_state = st as i64;
                    fired_tc_idx = k as i64;
                    if let Some(flags) = matches.as_deref_mut() {
                        flags[tc_idx - 1] = true;
                    }
                    (cmd_mode, cmd_goal) = merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
                    break;
                }
            }
        }

        // Timed transitions (After, Completion, Mode.duration), one clock each.
        // Among the ones that are due the highest priority fires; ties go to the
        // earlier deadline, then to the clock that started first (the outer
        // mode), then to declaration order. None fires on a tick a telecommand
        // already switched the state.
        if entered_state < 0 && time_reached(elapsed_s, work[2]) {
            let ns = obc.n_states;
            let after_base = OBC_WORK_BASE + obc.n_hold_timers;
            // (timer, priority, deadline, start)
            let mut best: Option<(usize, i32, f64, f64)> = None;
            for i in 0..obc.n_after_timers {
                if obc.after_target[i] < 0 || !obc.after_src_mask[i * ns + state] {
                    continue;
                }
                let start_t = work[after_base + i];
                let deadline = start_t + obc.after_duration[i];
                if start_t < 0.0 || !time_reached(elapsed_s, deadline) {
                    continue;
                }
                let prio = obc.after_priority[i];
                let better = match best {
                    None => true,
                    Some((_, bp, bd, bs)) => {
                        prio > bp
                            || (prio == bp
                                && (!time_reached(deadline, bd)
                                    || (time_reached(bd, deadline) && start_t < bs)))
                    }
                };
                if better {
                    best = Some((i, prio, deadline, start_t));
                }
            }
            if let Some((timer, _, _, _)) = best {
                let tgt = obc.after_target[timer] as usize;
                if tgt != state {
                    work[3] = 0.0;
                }
                let (st, cm, cg) = enter_state(tgt, elapsed_s, obc, work, -1);
                state = st;
                // The transition that fired starts again even when its target
                // lies inside its own source set.
                if obc.after_src_mask[timer * ns + state] {
                    work[after_base + timer] = elapsed_s;
                    refresh_next_timed(state, obc, work);
                }
                entered_state = st as i64;
                (cmd_mode, cmd_goal) = merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
            }
        }
    }

    let fov_start = obc.fov_trans_start[state];
    let fov_end = obc.fov_trans_end[state];
    if fov_start < fov_end && time_reached(elapsed_s, work[4]) {
        let r_sat = [y[7], y[8], y[9]];
        let v_sat = [y[10], y[11], y[12]];
        let r_norm = (r_sat[0] * r_sat[0] + r_sat[1] * r_sat[1] + r_sat[2] * r_sat[2]).sqrt();
        let v_norm = (v_sat[0] * v_sat[0] + v_sat[1] * v_sat[1] + v_sat[2] * v_sat[2]).sqrt();
        let rot = ecef_to_gcrf_matrix_native(epoch_jd, epoch_jd, 0.0, 0.0);
        let mut min_skip = f64::INFINITY;

        for k in fov_start..fov_end {
            let t_ecef = obc.fov_ecef[k];
            let t_eci = rot * Vector3::new(t_ecef[0], t_ecef[1], t_ecef[2]);
            let dx = t_eci[0] - r_sat[0];
            let dy = t_eci[1] - r_sat[1];
            let dz = t_eci[2] - r_sat[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            let rt_sq = t_ecef[0] * t_ecef[0] + t_ecef[1] * t_ecef[1] + t_ecef[2] * t_ecef[2];
            let r_horizon = (r_norm * r_norm - rt_sq).max(0.0).sqrt();

            let in_cone = if dist > r_horizon {
                let v_max = v_norm + OMEGA_EARTH * rt_sq.sqrt();
                let dt_skip = (dist - r_horizon) / v_max.max(1.0);
                if 0.9 * dt_skip < min_skip {
                    min_skip = 0.9 * dt_skip;
                }
                false
            } else {
                let cos_off_nadir = -(dx * r_sat[0] + dy * r_sat[1] + dz * r_sat[2]) / (dist * r_norm);
                min_skip = 0.0;
                cos_off_nadir >= obc.fov_cos_limit[k]
            };

            let triggered = if obc.fov_negate[k] { !in_cone } else { in_cone };
            if triggered {
                let fov_target = obc.fov_target[k];
                if fov_target != state {
                    work[3] = 0.0;
                }
                let (st, cm, cg) = enter_state(fov_target, elapsed_s, obc, work, obc.fov_goal[k]);
                state = st;
                entered_state = st as i64;
                (cmd_mode, cmd_goal) = merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
                eval_entry_conditions(
                    state, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace, in_eclipse,
                    rate_err, sun_pos, est_valid,
                );
                return (state, cmd_mode, cmd_goal, entered_state, fired_tc_idx);
            }
        }

        if min_skip > dt_obc && min_skip.is_finite() {
            work[4] = elapsed_s + min_skip;
        } else {
            work[4] = elapsed_s + dt_obc;
        }
    }

    // General boolean/threshold condition transitions. These are evaluated
    // even on the tick a state was entered so a HoldFor timer starts at entry;
    // the transition itself only fires when the state was not entered this tick.
    // A state entered here gets the same entry-tick evaluation.
    {
        let c_start = obc.cond_trans_start[state];
        let c_end = obc.cond_trans_end[state];
        if c_start < c_end {
            for k in c_start..c_end {
                if eval_cond_rpn(
                    obc.cond_trans_op_start[k],
                    obc.cond_trans_op_end[k],
                    y,
                    elapsed_s,
                    epoch_jd,
                    obc,
                    work,
                    ace_rad,
                    cov_trace,
                    in_eclipse,
                    rate_err,
                    sun_pos,
                    est_valid,
                ) {
                    if entered_state < 0 {
                        let cond_target = obc.cond_trans_target[k];
                        if cond_target != state {
                            work[3] = 0.0;
                        }
                        let (st, cm, cg) = enter_state(
                            cond_target,
                            elapsed_s,
                            obc,
                            work,
                            obc.cond_trans_goal[k],
                        );
                        state = st;
                        restart_fired_timers(
                            obc.cond_trans_op_start[k],
                            obc.cond_trans_op_end[k],
                            state,
                            elapsed_s,
                            obc,
                            work,
                        );
                        entered_state = st as i64;
                        (cmd_mode, cmd_goal) = merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
                        eval_entry_conditions(
                            state, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace,
                            in_eclipse, rate_err, sun_pos, est_valid,
                        );
                        return (state, cmd_mode, cmd_goal, entered_state, fired_tc_idx);
                    }
                }
            }
        }
    }

    (state, cmd_mode, cmd_goal, entered_state, fired_tc_idx)
}

pub fn step_obc(
    y: &[f64],
    elapsed_s: f64,
    epoch_jd: f64,
    dt_obc: f64,
    obc: &OBCRuntime,
    work: &mut [f64],
) -> (usize, i64, i64) {
    let (state, cmd_mode, cmd_goal, _, _) = step_obc_core(
        y,
        elapsed_s,
        epoch_jd,
        dt_obc,
        obc,
        work,
        f64::NAN,
        f64::NAN,
        false,
        f64::NAN,
        [f64::NAN; 3],
        true,
    );
    (state, cmd_mode, cmd_goal)
}
