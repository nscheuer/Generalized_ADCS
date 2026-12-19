use adcs_subsystem::state_layout::{BASE_SIZE, POSITION, RATES, VELOCITY};

use std::collections::BTreeMap;
use std::sync::Arc;

use adcs_subsystem::goals::{CoordinateGoal, Goal, NoGoal};
use frames_native::ecef_to_gcrf_matrix_native;
use nalgebra::Vector3;

use super::fdir::FdirMonitorSpec;
use super::obc_subsystem::OBCSubsystem;
use super::state_machine::{
    ADCSBinding, HardwareMaskSpec, Mode, ModeBindings, StateMachine, Transition, Trigger,
};

#[path = "../../helpers/math/time/time_grid.rs"]
mod time_grid;
use self::time_grid::time_reached;

include!("condition_codes.rs");

pub const OMEGA_EARTH: f64 = frames_native::EARTH_ROTATION_RATE_RAD_S;
// UNAVAILABLE_SLOT holds the signed, one-based index of the first unresolved
// decision on this tick. Monitors are negative. Conditions then direct InFOV
// transitions are positive. The work slots come from condition_codes.rs.

const CONDITION_STACK_SIZE: usize = 32;

// Count live operands in evaluation order. A flat And or Or reduces each
// pair immediately, whereas right-nested expressions retain earlier values.
fn check_condition_stack(ops: &[i64]) -> Result<(), String> {
    let mut depth = 0_usize;
    for &kind in ops {
        if !(CONDITION_CODE_MIN..=CONDITION_CODE_MAX).contains(&kind) {
            return Err("unknown OBC condition opcode".into());
        }
        match kind {
            COND_AND | COND_OR => depth -= 1,
            COND_NOT | COND_UNAVAILABLE | COND_HOLD_FOR => {}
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

#[derive(Clone, Copy, Debug)]
pub struct PlaceEcef {
    pub position_m: Vector3<f64>,
    pub up: Vector3<f64>,
}

/// Each mode uses -1 to inherit an ADCS mode or goal. Hardware masks use -1 to keep the
/// previous setting.
#[derive(Clone, Debug, Default)]
pub struct StateBindings {
    pub adcs_mode: Vec<i64>,
    pub adcs_goal: Vec<i64>,
    pub sensor_mask: Vec<Vec<i8>>,
    pub rw_mask: Vec<Vec<i8>>,
    pub mtq_mask: Vec<Vec<i8>>,
    pub thruster_mask: Vec<Vec<i8>>,
    /// Parent mode index for each leaf state.
    pub root: Vec<usize>,
}

/// Transition targets by source state and command code. Goal and mask entries of -1 mean no
/// override.
#[derive(Clone, Debug, Default)]
pub struct CommandTransitions {
    pub start: Vec<usize>,
    pub end: Vec<usize>,
    pub code: Vec<i64>,
    pub target: Vec<usize>,
    pub goal: Vec<i64>,
    pub sensor_mask: Vec<Vec<i8>>,
    pub rw_mask: Vec<Vec<i8>>,
    pub mtq_mask: Vec<Vec<i8>>,
    pub thruster_mask: Vec<Vec<i8>>,
}

/// Time-ordered commands end at +infinity with code and goal -1. A goal of -1 leaves the
/// current goal unchanged.
#[derive(Clone, Debug, Default)]
pub struct CommandTimeline {
    pub times: Vec<f64>,
    pub codes: Vec<i64>,
    pub goals: Vec<i64>,
}

/// Visibility transitions by source state. A goal of -1 keeps the active goal.
#[derive(Clone, Debug, Default)]
pub struct VisibilityTransitions {
    pub trans_start: Vec<usize>,
    pub trans_end: Vec<usize>,
    pub ecef: Vec<PlaceEcef>,
    pub limit_rad: Vec<f64>,
    pub negate: Vec<bool>,
    pub target: Vec<usize>,
    pub goal: Vec<i64>,
}

/// Each clock runs while its source set contains the current state. Target -1 denotes a
/// clock used in a condition.
#[derive(Clone, Debug, Default)]
pub struct TransitionTimers {
    pub count: usize,
    /// Timer-major membership, indexed by timer * n_states + state.
    pub src_mask: Vec<bool>,
    pub duration: Vec<f64>,
    pub target: Vec<i64>,
    pub priority: Vec<i32>,
}

/// Monitor scopes, actions and overrides. A debounce slot of -1 means no timer is required.
#[derive(Clone, Debug, Default)]
pub struct FaultMonitors {
    pub enabled: bool,
    pub safe_state: usize,
    pub monitor_kinds: Vec<i64>,
    pub monitor_thresholds: Vec<f64>,
    pub monitor_targets: Vec<usize>,
    pub monitor_durations: Vec<f64>,
    pub monitor_ace_slot: Vec<i64>,
    pub monitor_scope: Vec<Vec<bool>>,
    pub trans_start: Vec<usize>,
    pub trans_end: Vec<usize>,
    pub trans_monitor: Vec<i64>,
    pub trans_target: Vec<usize>,
}

/// Postfix expressions indexed by source state and transition. Goal -1 means no override.
/// Operand index -1 means no auxiliary data. HoldFor timers restart on leaving their source
/// set.
#[derive(Clone, Debug, Default)]
pub struct ConditionProgram {
    pub trans_start: Vec<usize>,
    pub trans_end: Vec<usize>,
    pub trans_op_start: Vec<usize>,
    pub trans_op_end: Vec<usize>,
    pub trans_target: Vec<usize>,
    pub trans_goal: Vec<i64>,
    pub op_kind: Vec<i64>,
    pub op_param: Vec<f64>,
    pub op_fov_idx: Vec<i64>,
    pub fov_ecef: Vec<PlaceEcef>,
    pub fov_limit_rad: Vec<f64>,
    pub fov_negate: Vec<bool>,
    pub sun_boresights: Vec<[f64; 3]>,
    pub sun_cos: Vec<f64>,
    pub n_hold_timers: usize,
    /// Timer-major membership, indexed by timer * n_states + state.
    pub hold_src_mask: Vec<bool>,
    pub has_ace: bool,
    pub has_eclipse: bool,
    pub has_sun: bool,
    pub has_rate_err: bool,
}

#[derive(Clone, Debug)]
pub struct OBCRuntime {
    pub enabled: bool,
    pub reference_radius_m: f64,
    pub initial_state: usize,
    pub n_states: usize,
    pub rw_max_momentum: Vec<f64>,
    pub mode_names: Vec<String>,
    pub states: StateBindings,
    pub commands: CommandTransitions,
    pub timeline: CommandTimeline,
    pub visibility: VisibilityTransitions,
    pub timers: TransitionTimers,
    pub faults: FaultMonitors,
    pub conditions: ConditionProgram,
}

fn disabled_runtime() -> OBCRuntime {
    OBCRuntime {
        enabled: false,
        reference_radius_m: R_EARTH_M,
        initial_state: 0,
        n_states: 0,
        rw_max_momentum: Vec::new(),
        mode_names: Vec::new(),
        states: StateBindings::default(),
        commands: CommandTransitions::default(),
        timeline: CommandTimeline {
            times: vec![f64::INFINITY],
            codes: vec![-1],
            goals: vec![-1],
        },
        visibility: VisibilityTransitions::default(),
        timers: TransitionTimers::default(),
        faults: FaultMonitors::default(),
        conditions: ConditionProgram::default(),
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

type SharedGoal = Arc<dyn Goal + Send + Sync>;

/// Leaf modes of a state machine; the index of a leaf is its OBC state.
struct ModeTree<'a> {
    by_name: BTreeMap<String, &'a Mode>,
    names: Vec<String>,
    modes: Vec<&'a Mode>,
    parents: Vec<Option<&'a Mode>>,
    roots: Vec<usize>,
    ids: BTreeMap<String, usize>,
}

impl<'a> ModeTree<'a> {
    fn new(top_modes: &'a [Mode]) -> Result<Self, String> {
        let mut tree = Self {
            by_name: top_modes.iter().map(|m| (m.name.clone(), m)).collect(),
            names: Vec::new(),
            modes: Vec::new(),
            parents: Vec::new(),
            roots: Vec::new(),
            ids: BTreeMap::new(),
        };
        for (root, mode) in top_modes.iter().enumerate() {
            if mode.submodes.is_empty() {
                tree.add_leaf(mode.name.clone(), mode, None, root);
            }
            for submode in &mode.submodes {
                let name = format!("{}.{}", mode.name, submode.name);
                if let Some(child) = submode.submodes.first() {
                    return Err(format!(
                        "OBC supports at most two mode levels. Flatten {name}.{} before simulation.",
                        child.name
                    ));
                }
                tree.add_leaf(name, submode, Some(mode), root);
            }
        }
        Ok(tree)
    }

    fn add_leaf(&mut self, name: String, leaf: &'a Mode, parent: Option<&'a Mode>, root: usize) {
        self.ids.insert(name.clone(), self.names.len());
        self.names.push(name);
        self.modes.push(leaf);
        self.parents.push(parent);
        self.roots.push(root);
    }

    fn len(&self) -> usize {
        self.names.len()
    }

    fn target(&self, name: &str) -> Result<usize, String> {
        resolve_target(name, &self.by_name, &self.ids)
    }

    fn sources(&self, pattern: &str) -> Result<Vec<usize>, String> {
        resolve_sources(pattern, &self.by_name, &self.names, &self.ids)
    }

    /// The binding of a leaf, or that of its parent if it has none.
    fn binding<T>(&self, idx: usize, key: impl Fn(&'a ModeBindings) -> Option<&'a T>) -> Option<&'a T> {
        key(&self.modes[idx].bindings)
            .or_else(|| self.parents[idx].and_then(|parent| key(&parent.bindings)))
    }
}

#[derive(Clone)]
struct ActuatorMasks {
    rw: Vec<i8>,
    mtq: Vec<i8>,
    thruster: Vec<i8>,
}

/// Names of the devices that modes and telecommands switch on and off.
struct Devices<'a> {
    sensors: &'a [&'a str],
    rws: &'a [&'a str],
    mtqs: &'a [&'a str],
    thrusters: &'a [&'a str],
}

impl Devices<'_> {
    fn sensor_mask(&self, spec: Option<&HardwareMaskSpec>) -> Result<Vec<i8>, String> {
        compile_mask(spec, self.sensors, &["*", "all", "sensors"], &[], &[])
    }

    fn actuator_masks(&self, spec: Option<&HardwareMaskSpec>) -> Result<ActuatorMasks, String> {
        Ok(ActuatorMasks {
            rw: compile_mask(
                spec,
                self.rws,
                &["*", "all", "actuators", "reaction_wheels", "ReactionWheel"],
                &[self.mtqs, self.thrusters],
                &["magnetorquers", "Magnetorquer", "thrusters", "Thruster"],
            )?,
            mtq: compile_mask(
                spec,
                self.mtqs,
                &["*", "all", "actuators", "magnetorquers", "Magnetorquer"],
                &[self.rws, self.thrusters],
                &["reaction_wheels", "ReactionWheel", "thrusters", "Thruster"],
            )?,
            thruster: compile_mask(
                spec,
                self.thrusters,
                &["*", "all", "actuators", "thrusters", "Thruster"],
                &[self.rws, self.mtqs],
                &["reaction_wheels", "ReactionWheel", "magnetorquers", "Magnetorquer"],
            )?,
        })
    }
}

/// Numbers the command names in the order in which they are first used.
#[derive(Default)]
struct CommandCodes(BTreeMap<String, i64>);

impl CommandCodes {
    fn code(&mut self, command: &str) -> i64 {
        let next = self.0.len() as i64;
        *self.0.entry(command.to_string()).or_insert(next)
    }
}

fn register_goal(goals: &mut GoalTable, goal: &SharedGoal) -> i64 {
    goals.register_named(Some(goal.clone()), "Goal") as i64
}

struct Timer {
    duration: f64,
    target: i64,
    priority: i32,
    sources: Vec<usize>,
}

/// One timer for each mode that has a duration and an auto_target.
fn duration_timers(sm: &StateMachine, tree: &ModeTree) -> Result<Vec<Timer>, String> {
    let mut timers = Vec::new();
    let mut add = |duration, target: &str, sources| -> Result<(), String> {
        timers.push(Timer {
            duration,
            target: tree.target(target)? as i64,
            priority: 0,
            sources,
        });
        Ok(())
    };
    for mode in sm.modes.iter().filter(|m| !m.submodes.is_empty()) {
        if let (Some(duration), Some(target)) = (mode.duration, &mode.auto_target) {
            add(duration, target, tree.sources(&format!("{}.*", mode.name))?)?;
        }
    }
    for (idx, (leaf, parent)) in tree.modes.iter().zip(&tree.parents).enumerate() {
        if let (Some(duration), Some(target)) = (leaf.duration, &leaf.auto_target) {
            // A plain name means a sibling submode before a top-level mode.
            let sibling = parent
                .filter(|_| !target.contains('.'))
                .map(|p| format!("{}.{target}", p.name))
                .filter(|name| tree.ids.contains_key(name));
            add(duration, sibling.as_ref().unwrap_or(target), vec![idx])?;
        }
    }
    Ok(timers)
}

/// Sets the ADCS mode, goal and device masks that each state applies.
fn set_state_bindings(
    tree: &ModeTree,
    adcs_mode_to_id: &BTreeMap<String, usize>,
    devices: &Devices,
    goals: &mut GoalTable,
    rt: &mut OBCRuntime,
) -> Result<(), String> {
    let adcs_mode = |name: &String| {
        adcs_mode_to_id
            .get(name)
            .map(|&id| id as i64)
            .ok_or_else(|| format!("OBC binding references unknown ADCS mode {name:?}"))
    };
    let n_states = tree.len();
    let unset = |names: &[&str]| vec![vec![-1_i8; names.len()]; n_states];
    rt.states.root = tree.roots.clone();
    rt.states.adcs_mode = vec![-1; n_states];
    rt.states.adcs_goal = vec![-1; n_states];
    rt.states.sensor_mask = unset(devices.sensors);
    rt.states.rw_mask = unset(devices.rws);
    rt.states.mtq_mask = unset(devices.mtqs);
    rt.states.thruster_mask = unset(devices.thrusters);

    for idx in 0..n_states {
        match tree.binding(idx, |b| b.adcs.as_ref()) {
            None => {}
            Some(ADCSBinding::ModeName(name)) => rt.states.adcs_mode[idx] = adcs_mode(name)?,
            Some(ADCSBinding::GoalOnly(goal)) => {
                rt.states.adcs_goal[idx] = register_goal(goals, goal);
            }
            Some(ADCSBinding::ModeAndGoal(name, goal)) => {
                rt.states.adcs_mode[idx] = adcs_mode(name)?;
                rt.states.adcs_goal[idx] = register_goal(goals, goal);
            }
        }
        let sensors = tree.binding(idx, |b| b.sensors.as_ref());
        if sensors.is_some() {
            rt.states.sensor_mask[idx] = devices.sensor_mask(sensors)?;
        }
        let actuators = tree.binding(idx, |b| b.actuators.as_ref());
        if actuators.is_some() {
            let masks = devices.actuator_masks(actuators)?;
            rt.states.rw_mask[idx] = masks.rw;
            rt.states.mtq_mask[idx] = masks.mtq;
            rt.states.thruster_mask[idx] = masks.thruster;
        }
    }
    Ok(())
}

/// Writes the postfix condition program. Each operation has a kind, a numeric
/// argument and an optional table index. Composite conditions emit their
/// children first. A clock belongs to the transition that created it, even
/// when several source modes share it.
#[derive(Default)]
struct ConditionCompiler {
    after_timers: Vec<Timer>,
    hold_sources: Vec<Vec<usize>>,
}

impl ConditionCompiler {
    /// Returns the half-open range of operations of one transition.
    fn compile(
        &mut self,
        trigger: &Trigger,
        sources: &[usize],
        rt: &mut OBCRuntime,
    ) -> Result<(usize, usize), String> {
        let start = rt.conditions.op_kind.len();
        self.visit(trigger, sources, rt)?;
        let end = rt.conditions.op_kind.len();
        check_condition_stack(&rt.conditions.op_kind[start..end])?;
        Ok((start, end))
    }

    fn visit_all(
        &mut self,
        triggers: &[Trigger],
        operation: i64,
        sources: &[usize],
        rt: &mut OBCRuntime,
    ) -> Result<(), String> {
        self.visit(&triggers[0], sources, rt)?;
        for trigger in &triggers[1..] {
            self.visit(trigger, sources, rt)?;
            emit(rt, operation, 0.0, -1);
        }
        Ok(())
    }

    fn visit(
        &mut self,
        trigger: &Trigger,
        sources: &[usize],
        rt: &mut OBCRuntime,
    ) -> Result<(), String> {
        match trigger {
            Trigger::And(t) => self.visit_all(&t.triggers, COND_AND, sources, rt)?,
            Trigger::Or(t) => self.visit_all(&t.triggers, COND_OR, sources, rt)?,
            Trigger::Not(t) => {
                self.visit(&t.trigger, sources, rt)?;
                emit(rt, COND_NOT, 0.0, -1);
            }
            Trigger::Unavailable(t) => {
                self.visit(&t.trigger, sources, rt)?;
                emit(rt, COND_UNAVAILABLE, 0.0, -1);
            }
            Trigger::After(t) => {
                emit(rt, COND_AFTER, t.duration, self.after_timers.len() as i64);
                self.after_timers.push(Timer {
                    duration: t.duration,
                    target: -1,
                    priority: 0,
                    sources: sources.to_vec(),
                });
            }
            Trigger::HoldFor(t) => {
                self.visit(&t.trigger, sources, rt)?;
                emit(rt, COND_HOLD_FOR, t.duration, self.hold_sources.len() as i64);
                self.hold_sources.push(sources.to_vec());
            }
            Trigger::InFOV(t) => {
                let place = CoordinateGoal::new(t.lat, t.lon, Some(t.alt_km))?;
                let limit = t.max_off_nadir_deg.to_radians();
                emit_place(rt, COND_IN_FOV, &place, limit, t.negate);
            }
            Trigger::GroundStationElevationAbove(t) => {
                let place = CoordinateGoal::new(t.lat, t.lon, Some(t.alt_km))?;
                let limit = t.min_el_deg.to_radians();
                emit_place(rt, COND_GS_ELEV_ABOVE, &place, limit, t.negate);
            }
            Trigger::SunAngleBelow(t) => {
                emit_sun(rt, COND_SUN_ANGLE_BELOW, t.boresight, t.max_deg);
            }
            Trigger::SunAngleAbove(t) => {
                emit_sun(rt, COND_SUN_ANGLE_ABOVE, t.boresight, t.min_deg);
            }
            Trigger::InEclipse(t) => {
                rt.conditions.has_eclipse = true;
                emit_flag(rt, COND_IN_ECLIPSE, t.negate);
            }
            Trigger::EstimatorValid(t) => emit_flag(rt, COND_EST_VALID, t.negate),
            Trigger::EstimatorFailed(t) => emit_flag(rt, COND_EST_FAILED, t.negate),
            Trigger::MissionTimeAfter(t) => emit(rt, COND_MISSION_TIME_AFTER, t.time_s, -1),
            other => {
                let (kind, threshold) = threshold_condition(other)?;
                rt.conditions.has_ace |= matches!(kind, COND_ACE_BELOW | COND_ACE_ABOVE);
                rt.conditions.has_rate_err |=
                    matches!(kind, COND_RATE_ERR_BELOW | COND_RATE_ERR_ABOVE);
                emit(rt, kind, threshold, -1);
            }
        }
        Ok(())
    }
}

/// The operation and threshold of a condition that compares one number.
fn threshold_condition(trigger: &Trigger) -> Result<(i64, f64), String> {
    let (kind, t) = match trigger {
        Trigger::RateBelow(t) => (COND_RATE_BELOW, t),
        Trigger::RateAbove(t) => (COND_RATE_ABOVE, t),
        Trigger::ACEBelow(t) => (COND_ACE_BELOW, t),
        Trigger::ACEAbove(t) => (COND_ACE_ABOVE, t),
        Trigger::WheelAbove(t) => (COND_WHEEL_ABOVE, t),
        Trigger::WheelBelow(t) => (COND_WHEEL_BELOW, t),
        Trigger::CovarianceAbove(t) => (COND_COV_ABOVE, t),
        Trigger::CovarianceBelow(t) => (COND_COV_BELOW, t),
        Trigger::AltitudeBelow(t) => (COND_ALT_BELOW, t),
        Trigger::AltitudeAbove(t) => (COND_ALT_ABOVE, t),
        Trigger::WheelSaturationBelow(t) => (COND_WHEEL_SAT_BELOW, t),
        Trigger::WheelSaturationAbove(t) => (COND_WHEEL_SAT_ABOVE, t),
        Trigger::RateErrorBelow(t) => (COND_RATE_ERR_BELOW, t),
        Trigger::RateErrorAbove(t) => (COND_RATE_ERR_ABOVE, t),
        _ => return Err("unsupported condition trigger".into()),
    };
    Ok((kind, t.threshold))
}

fn emit(rt: &mut OBCRuntime, kind: i64, parameter: f64, index: i64) {
    rt.conditions.op_kind.push(kind);
    rt.conditions.op_param.push(parameter);
    rt.conditions.op_fov_idx.push(index);
}

fn emit_flag(rt: &mut OBCRuntime, kind: i64, negate: bool) {
    emit(rt, kind, 0.0, -1);
    if negate {
        emit(rt, COND_NOT, 0.0, -1);
    }
}

impl From<&CoordinateGoal> for PlaceEcef {
    fn from(place: &CoordinateGoal) -> Self {
        // The local vertical depends on geodetic latitude, independent of height.
        let (sin_lat, cos_lat) = place.lat_deg.to_radians().sin_cos();
        let (sin_lon, cos_lon) = place.lon_deg.to_radians().sin_cos();
        Self {
            position_m: place.target_ecef_m.into(),
            up: Vector3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat),
        }
    }
}

/// InFOV and GroundStationElevationAbove share one table of places.
fn emit_place(rt: &mut OBCRuntime, kind: i64, place: &CoordinateGoal, limit: f64, negate: bool) {
    emit(rt, kind, 0.0, rt.conditions.fov_ecef.len() as i64);
    rt.conditions.fov_ecef.push(place.into());
    rt.conditions.fov_limit_rad.push(limit);
    rt.conditions.fov_negate.push(negate);
}

fn emit_sun(rt: &mut OBCRuntime, kind: i64, boresight: [f64; 3], angle_deg: f64) {
    let [x, y, z] = boresight;
    let norm = (x * x + y * y + z * z).sqrt();
    rt.conditions.has_sun = true;
    emit(rt, kind, 0.0, rt.conditions.sun_boresights.len() as i64);
    rt.conditions
        .sun_boresights
        .push(boresight.map(|v| v / norm));
    rt.conditions.sun_cos.push(angle_deg.to_radians().cos());
}

#[derive(Clone)]
struct TelecommandRow {
    code: i64,
    target: usize,
    goal: i64,
    sensor_mask: Vec<i8>,
    actuators: ActuatorMasks,
}

#[derive(Clone)]
struct FovRow {
    ecef: PlaceEcef,
    limit_rad: f64,
    negate: bool,
    target: usize,
    goal: i64,
}

#[derive(Clone)]
struct FdirRow {
    monitor: i64,
    target: usize,
}

#[derive(Clone)]
struct ConditionRow {
    operations: (usize, usize),
    target: usize,
}

/// Priority and row of each transition, per source state.
struct PerState<Row>(Vec<Vec<(i32, Row)>>);

impl<Row: Clone> PerState<Row> {
    fn new(n_states: usize) -> Self {
        Self(vec![Vec::new(); n_states])
    }

    fn add(&mut self, sources: &[usize], priority: i32, row: Row) {
        for &source in sources {
            self.0[source].push((priority, row.clone()));
        }
    }

    /// Appends the rows of each state, from high to low priority, and returns
    /// the start and end row of each state. Equal priorities keep the order of
    /// the state machine.
    fn flatten(self, mut append: impl FnMut(Row)) -> (Vec<usize>, Vec<usize>) {
        let (mut start, mut end) = (Vec::new(), Vec::new());
        let mut cursor = 0;
        for mut rows in self.0 {
            rows.sort_by(|a, b| b.0.cmp(&a.0));
            start.push(cursor);
            cursor += rows.len();
            end.push(cursor);
            rows.into_iter().for_each(|(_, row)| append(row));
        }
        (start, end)
    }
}

/// Transitions per OBC state, one table for each kind of trigger.
struct Transitions {
    telecommand: PerState<TelecommandRow>,
    fov: PerState<FovRow>,
    fdir: PerState<FdirRow>,
    condition: PerState<ConditionRow>,
}

fn completion_timers(tr: &Transition, tree: &ModeTree) -> Result<Vec<Timer>, String> {
    let target = tree.target(&tr.target)? as i64;
    let sources = tree.sources(&tr.source)?;
    let timer = |duration, sources| Timer {
        duration,
        target,
        priority: tr.priority,
        sources,
    };
    let parent = tree.by_name.get(&tr.source).filter(|m| !m.submodes.is_empty());
    if let Some(duration) = parent.and_then(|m| m.duration) {
        // The parent's own duration, counted from the entry of the parent.
        return Ok(vec![timer(duration, sources)]);
    }
    // One clock per source leaf, each with that leaf's duration.
    sources
        .into_iter()
        .map(|src| match tree.modes[src].duration {
            Some(duration) => Ok(timer(duration, vec![src])),
            None => Err(completion_error(&tr.source, &tr.target, &tree.names[src])),
        })
        .collect()
}

fn monitor_index(obc: &OBCSubsystem, name: Option<&String>) -> Result<i64, String> {
    let Some(name) = name else {
        return Ok(-1);
    };
    obc.fdir
        .as_ref()
        .and_then(|fdir| fdir.monitors.iter().position(|m| m.name() == name))
        .map(|idx| idx as i64)
        .ok_or_else(|| format!("FDIRTriggered references unknown monitor {name:?}"))
}

/// Sorts the transitions by trigger kind and source state. Timed transitions go
/// to `conditions.after_timers`: they share one list of clocks with the `After`
/// triggers inside conditions.
#[allow(clippy::too_many_arguments)]
fn collect_transitions(
    obc: &OBCSubsystem,
    sm: &StateMachine,
    tree: &ModeTree,
    devices: &Devices,
    commands: &mut CommandCodes,
    goals: &mut GoalTable,
    conditions: &mut ConditionCompiler,
    rt: &mut OBCRuntime,
) -> Result<Transitions, String> {
    let mut table = Transitions {
        telecommand: PerState::new(tree.len()),
        fov: PerState::new(tree.len()),
        fdir: PerState::new(tree.len()),
        condition: PerState::new(tree.len()),
    };
    for tr in &sm.transitions {
        let sources = tree.sources(&tr.source)?;
        let target = tree.target(&tr.target)?;
        match &tr.trigger {
            Trigger::Telecommand(t) => {
                let row = TelecommandRow {
                    code: commands.code(&t.command),
                    target,
                    goal: t.goal.as_ref().map_or(-1, |goal| register_goal(goals, goal)),
                    sensor_mask: devices.sensor_mask(t.sensors.as_ref())?,
                    actuators: devices.actuator_masks(t.actuators.as_ref())?,
                };
                table.telecommand.add(&sources, tr.priority, row);
            }
            Trigger::InFOV(t) => {
                let place = CoordinateGoal::new(t.lat, t.lon, Some(t.alt_km))?;
                let ecef = PlaceEcef::from(&place);
                let goal = match &t.goal {
                    Some(goal) => register_goal(goals, goal),
                    None if t.negate => -1,
                    None => goals.register_named(Some(Arc::new(place)), "CoordinateGoal") as i64,
                };
                let row = FovRow {
                    ecef,
                    limit_rad: t.max_off_nadir_deg.to_radians(),
                    negate: t.negate,
                    target,
                    goal,
                };
                table.fov.add(&sources, tr.priority, row);
            }
            Trigger::Completion(_) => {
                conditions.after_timers.extend(completion_timers(tr, tree)?);
            }
            Trigger::After(t) => conditions.after_timers.push(Timer {
                duration: t.duration,
                target: target as i64,
                priority: tr.priority,
                sources,
            }),
            Trigger::FDIRTriggered(t) => {
                let monitor = monitor_index(obc, t.monitor.as_ref())?;
                table.fdir.add(&sources, tr.priority, FdirRow { monitor, target });
            }
            condition => {
                let operations = conditions.compile(condition, &sources, rt)?;
                let row = ConditionRow { operations, target };
                table.condition.add(&sources, tr.priority, row);
            }
        }
    }
    Ok(table)
}

fn set_transitions(table: Transitions, rt: &mut OBCRuntime) {
    (rt.commands.start, rt.commands.end) = table.telecommand.flatten(|row| {
        rt.commands.code.push(row.code);
        rt.commands.target.push(row.target);
        rt.commands.goal.push(row.goal);
        rt.commands.sensor_mask.push(row.sensor_mask);
        rt.commands.rw_mask.push(row.actuators.rw);
        rt.commands.mtq_mask.push(row.actuators.mtq);
        rt.commands.thruster_mask.push(row.actuators.thruster);
    });
    (rt.visibility.trans_start, rt.visibility.trans_end) = table.fov.flatten(|row| {
        rt.visibility.ecef.push(row.ecef);
        rt.visibility.limit_rad.push(row.limit_rad);
        rt.visibility.negate.push(row.negate);
        rt.visibility.target.push(row.target);
        rt.visibility.goal.push(row.goal);
    });
    (rt.faults.trans_start, rt.faults.trans_end) = table.fdir.flatten(|row| {
        rt.faults.trans_monitor.push(row.monitor);
        rt.faults.trans_target.push(row.target);
    });
    (rt.conditions.trans_start, rt.conditions.trans_end) = table.condition.flatten(|row| {
        rt.conditions.trans_op_start.push(row.operations.0);
        rt.conditions.trans_op_end.push(row.operations.1);
        rt.conditions.trans_target.push(row.target);
        rt.conditions.trans_goal.push(-1);
    });
}

/// Merges the timelines of the OBC and its state machine, sorted by time.
fn set_command_timeline(
    obc: &OBCSubsystem,
    sm: &StateMachine,
    commands: &mut CommandCodes,
    goals: &mut GoalTable,
    rt: &mut OBCRuntime,
) {
    let mut entries: Vec<_> = sm.timeline.iter().chain(&obc.timeline).collect();
    entries.sort_by(|a, b| time_grid::compare_times(a.0, b.0));
    rt.timeline.times = entries.iter().map(|entry| entry.0).collect();
    rt.timeline.codes = entries
        .iter()
        .map(|entry| commands.code(&entry.1))
        .collect();
    rt.timeline.goals = entries
        .iter()
        .map(|entry| entry.2.as_ref().map_or(-1, |goal| register_goal(goals, goal)))
        .collect();
    rt.timeline.times.push(f64::INFINITY);
    rt.timeline.codes.push(-1);
    rt.timeline.goals.push(-1);
}

/// Marks states whose full name, own name or top-level mode is in `names`.
fn states_named(names: &[String], tree: &ModeTree) -> Result<Vec<bool>, String> {
    let mut marked = vec![false; tree.len()];
    for name in names {
        let mut found = false;
        for (idx, flag) in marked.iter_mut().enumerate() {
            let leaf = tree.modes[idx];
            let root = tree.parents[idx].unwrap_or(leaf);
            if [&tree.names[idx], &leaf.name, &root.name].contains(&name) {
                *flag = true;
                found = true;
            }
        }
        if !found {
            return Err(format!("ACEMonitor.modes contains unknown mode '{name}'"));
        }
    }
    Ok(marked)
}

/// Fills the monitor table; ACE clocks start at work slot `ace_timer_base`.
fn set_fdir(
    obc: &OBCSubsystem,
    tree: &ModeTree,
    ace_timer_base: usize,
    rt: &mut OBCRuntime,
) -> Result<(), String> {
    let Some(fdir) = obc.fdir.as_ref().filter(|f| !f.monitor_specs.is_empty()) else {
        return Ok(());
    };
    rt.faults.enabled = true;
    rt.faults.safe_state = tree.target(&fdir.safe_mode)?;
    let mut next_ace_slot = ace_timer_base as i64;
    for spec in &fdir.monitor_specs {
        let mut duration = 0.0;
        let mut ace_slot = -1;
        let mut scope = vec![true; tree.len()];
        let (kind, threshold, target) = match spec {
            FdirMonitorSpec::AngularRate(m) => (FDIR_ANGULAR_RATE, m.max_rate, &m.target_mode),
            FdirMonitorSpec::WheelSaturation(m) => (FDIR_WHEEL_SAT, m.max_fraction, &m.target_mode),
            FdirMonitorSpec::Covariance(m) => (FDIR_COV, m.max_trace, &m.target_mode),
            FdirMonitorSpec::ACE(m) => {
                rt.conditions.has_ace = true;
                duration = m.duration;
                if duration > 0.0 {
                    ace_slot = next_ace_slot;
                    next_ace_slot += 1;
                }
                if let Some(modes) = &m.modes {
                    scope = states_named(modes, tree)?;
                }
                (FDIR_ACE, m.max_ace, &m.target_mode)
            }
        };
        rt.faults.monitor_kinds.push(kind);
        rt.faults.monitor_thresholds.push(threshold);
        rt.faults.monitor_targets.push(match target {
            Some(name) => tree.target(name)?,
            None => rt.faults.safe_state,
        });
        rt.faults.monitor_durations.push(duration);
        rt.faults.monitor_ace_slot.push(ace_slot);
        rt.faults.monitor_scope.push(scope);
    }
    Ok(())
}

/// Row `i` marks the states in `sources[i]`.
fn source_mask<'a>(sources: impl Iterator<Item = &'a Vec<usize>>, n_states: usize) -> Vec<bool> {
    sources
        .flat_map(|row| (0..n_states).map(move |state| row.contains(&state)))
        .collect()
}

fn set_timers(timers: &[Timer], hold_sources: &[Vec<usize>], rt: &mut OBCRuntime) {
    rt.timers.count = timers.len();
    rt.timers.src_mask = source_mask(timers.iter().map(|t| &t.sources), rt.n_states);
    rt.timers.duration = timers.iter().map(|t| t.duration).collect();
    rt.timers.target = timers.iter().map(|t| t.target).collect();
    rt.timers.priority = timers.iter().map(|t| t.priority).collect();
    rt.conditions.n_hold_timers = hold_sources.len();
    rt.conditions.hold_src_mask = source_mask(hold_sources.iter(), rt.n_states);
}

/// The Python and C++ versions have the same steps under the same names. Goals
/// and command codes are numbered in the order of these steps.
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
    let Some(sm) = &obc.state_machine else {
        return Ok(disabled_runtime());
    };

    let mut local_goals = GoalTable::new();
    let goals = goal_table.unwrap_or(&mut local_goals);
    let devices = Devices {
        sensors: sensor_names,
        rws: rw_names,
        mtqs: mtq_names,
        thrusters: thruster_names,
    };
    let tree = ModeTree::new(&sm.modes)?;

    let mut rt = disabled_runtime();
    rt.enabled = true;
    rt.rw_max_momentum = rw_max_momentum.to_vec();
    rt.initial_state = tree.target(&sm.initial)?;
    rt.n_states = tree.len();
    rt.mode_names = tree.names.clone();

    let mode_timers = duration_timers(sm, &tree)?;
    set_state_bindings(&tree, adcs_mode_to_id, &devices, goals, &mut rt)?;
    let mut commands = CommandCodes::default();
    let mut conditions = ConditionCompiler::default();
    let transitions = collect_transitions(
        obc,
        sm,
        &tree,
        &devices,
        &mut commands,
        goals,
        &mut conditions,
        &mut rt,
    )?;
    set_transitions(transitions, &mut rt);
    set_command_timeline(obc, sm, &mut commands, goals, &mut rt);

    // The index of a timer is the work slot of its clock. Mode.duration timers
    // go last, so a Completion on the same mode wins a tie against that mode's
    // auto_target.
    let mut timers = conditions.after_timers;
    timers.extend(mode_timers);
    set_timers(&timers, &conditions.hold_sources, &mut rt);
    let ace_timer_base = OBC_WORK_BASE + rt.conditions.n_hold_timers + rt.timers.count;
    set_fdir(obc, &tree, ace_timer_base, &mut rt)?;
    Ok(rt)
}

/// Mutable scalar state: `[state, tc_idx, next_timed_t, fdir_latched,
/// unavailable, estimator_failed, *hold_t, *after_t, *ace_t]`. `after_t[i]` is the start
/// time of timed transition `i` (-1 while its source set is not occupied);
/// `next_timed_t` is the earliest deadline among the ones that can fire in the
/// current state. `unavailable` is zero when no decision lacks an input.
pub fn init_obc_work(runtime: &OBCRuntime) -> Vec<f64> {
    let n_ace = runtime
        .faults
        .monitor_ace_slot
        .iter()
        .filter(|&&s| s >= 0)
        .count();
    let after_base = OBC_WORK_BASE + runtime.conditions.n_hold_timers;
    let mut work = vec![-1.0; after_base + runtime.timers.count + n_ace];
    work[0] = runtime.initial_state as f64;
    work[1] = 0.0;
    work[2] = f64::INFINITY;
    work[3] = 0.0;
    work[UNAVAILABLE_SLOT] = 0.0;
    work[ESTIMATOR_FAILED_SLOT] = 0.0;
    for i in 0..runtime.timers.count {
        if runtime.timers.src_mask[i * runtime.n_states + runtime.initial_state] {
            work[after_base + i] = 0.0;
            if runtime.timers.target[i] >= 0 {
                work[2] = work[2].min(runtime.timers.duration[i]);
            }
        }
    }
    work
}

/// Store the earliest deadline of the timed transitions of `state`.
#[inline]
fn refresh_next_timed(state: usize, obc: &OBCRuntime, work: &mut [f64]) {
    let after_base = OBC_WORK_BASE + obc.conditions.n_hold_timers;
    let mut next_t = f64::INFINITY;
    for i in 0..obc.timers.count {
        if obc.timers.target[i] >= 0 && obc.timers.src_mask[i * obc.n_states + state] {
            let deadline = work[after_base + i] + obc.timers.duration[i];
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
    let after_base = OBC_WORK_BASE + obc.conditions.n_hold_timers;
    for idx in op_start..op_end {
        match obc.conditions.op_kind[idx] {
            COND_AFTER => {
                let timer = obc.conditions.op_fov_idx[idx] as usize;
                if obc.timers.src_mask[timer * obc.n_states + state] {
                    work[after_base + timer] = elapsed_s;
                }
            }
            COND_HOLD_FOR => {
                work[OBC_WORK_BASE + obc.conditions.op_fov_idx[idx] as usize] = -1.0;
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
    // Entering a state restarts the HoldFor timers of its transitions. A timer
    // whose transition is active in both the old and the new state (a
    // parent-level HoldFor across a submode switch) keeps running.
    let ns = obc.n_states;
    let n_hold = obc.conditions.n_hold_timers;
    for i in 0..n_hold {
        let keep = prev != target
            && obc.conditions.hold_src_mask[i * ns + prev]
            && obc.conditions.hold_src_mask[i * ns + target];
        if !keep {
            work[OBC_WORK_BASE + i] = -1.0;
        }
    }
    // The clocks of the timed transitions follow the same rule: one starts when
    // its source set is entered and stops when the set is left.
    let after_base = OBC_WORK_BASE + n_hold;
    for i in 0..obc.timers.count {
        if obc.timers.src_mask[i * ns + target] {
            let keep = prev != target && obc.timers.src_mask[i * ns + prev];
            if !keep {
                work[after_base + i] = elapsed_s;
            }
        } else {
            work[after_base + i] = -1.0;
        }
    }
    refresh_next_timed(target, obc, work);
    // Each ACE timer follows its monitor's scope. A latched fault suspends all monitors.
    for (i, &slot) in obc.faults.monitor_ace_slot.iter().enumerate() {
        if slot >= 0
            && (work[3] != 0.0
                || !obc.faults.monitor_scope[i][prev]
                || !obc.faults.monitor_scope[i][target])
        {
            work[slot as usize] = -1.0;
        }
    }
    let adcs_m = obc.states.adcs_mode[target];
    let adcs_g = if goal_override >= 0 {
        goal_override
    } else {
        obc.states.adcs_goal[target]
    };
    (target, adcs_m, adcs_g)
}

/// Avoid overflow and underflow from squaring the components before comparison.
#[inline]
pub fn rate_norm(x: f64, y: f64, z: f64) -> f64 {
    x.hypot(y).hypot(z)
}

/// Test the station elevation mask or the local horizon plus off-nadir cone.
fn visible(sat: Vector3<f64>, place: &PlaceEcef, limit: f64, kind: i64) -> bool {
    let rel = sat - place.position_m;
    let distance = rel.norm();
    let radius = sat.norm();
    let tol = 32.0 * f64::EPSILON;
    if distance <= tol * radius || radius == 0.0 {
        return false;
    }
    // atan2 retains angular resolution near zenith and in very narrow cones.
    let vertical = rel.dot(&place.up);
    if kind == COND_GS_ELEV_ABOVE {
        return vertical.atan2(rel.cross(&place.up).norm()) + tol >= limit;
    }
    vertical >= -tol * distance && rel.cross(&sat).norm().atan2(rel.dot(&sat)) <= limit + tol
}

// False < unknown < true. A decisive operand resolves an AND (min) or OR (max).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Decision {
    False,
    Unknown,
    True,
}

fn condition(holds: bool, available: bool) -> Decision {
    if !available {
        Decision::Unknown
    } else if holds {
        Decision::True
    } else {
        Decision::False
    }
}

/// Direct measurements whose first sampling opportunity follows this OBC tick.
#[derive(Clone, Copy, Default)]
pub struct PendingReadings {
    pub wheels: bool,
    pub gyro: bool,
    pub rate_error: bool, // Gyro pending, but the reference rate is available.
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
    body_rate: f64,
    pending: PendingReadings,
) -> (Decision, bool) {
    let mut stack = [Decision::False; CONDITION_STACK_SIZE];
    // Keep the reason for an unknown separate from its three-valued result.
    // Only unresolved operands contribute to a strict error.
    let mut missing = [false; CONDITION_STACK_SIZE];
    let mut sp = 0_usize;
    let mut wheel_norm = 0.0;
    if y.len() > BASE_SIZE {
        let mut h_sq = 0.0;
        for &h in &y[BASE_SIZE..] {
            h_sq += h * h;
        }
        wheel_norm = h_sq.sqrt();
    }
    let mut max_sat = 0.0;
    let mut has_sat = y.len() > BASE_SIZE
        && obc.rw_max_momentum.len() == y.len() - BASE_SIZE
        && !wheel_norm.is_nan();
    if has_sat {
        let n_check = (y.len() - BASE_SIZE).min(obc.rw_max_momentum.len());
        for j in 0..n_check {
            let h_max = obc.rw_max_momentum[j];
            if h_max > 0.0 {
                let sat = y[BASE_SIZE + j].abs() / h_max;
                if sat > max_sat {
                    max_sat = sat;
                }
            } else {
                has_sat = false;
                break;
            }
        }
    }
    let r_norm = (y[POSITION] * y[POSITION]
        + y[POSITION + 1] * y[POSITION + 1]
        + y[POSITION + 2] * y[POSITION + 2])
        .sqrt();
    let alt_m = r_norm - obc.reference_radius_m;
    for idx in op_start..op_end {
        let kind = obc.conditions.op_kind[idx];
        let param = obc.conditions.op_param[idx];
        let previous = sp;
        match kind {
            COND_AND | COND_OR => {
                sp -= 1;
                let (a, b) = (stack[sp - 1], stack[sp]);
                missing[sp - 1] = (a == Decision::Unknown && missing[sp - 1])
                    || (b == Decision::Unknown && missing[sp]);
                stack[sp - 1] = if kind == COND_AND { a.min(b) } else { a.max(b) };
            }
            COND_NOT => {
                stack[sp - 1] = match stack[sp - 1] {
                    Decision::False => Decision::True,
                    Decision::Unknown => Decision::Unknown,
                    Decision::True => Decision::False,
                };
            }
            COND_UNAVAILABLE => {
                stack[sp - 1] = condition(stack[sp - 1] == Decision::Unknown, true);
            }
            COND_RATE_BELOW => {
                stack[sp] = condition(body_rate < param, body_rate >= 0.0);
                sp += 1;
            }
            COND_RATE_ABOVE => {
                stack[sp] = condition(body_rate > param, body_rate >= 0.0);
                sp += 1;
            }
            COND_ACE_BELOW => {
                stack[sp] = condition(ace_rad < param, ace_rad.is_finite());
                sp += 1;
            }
            COND_ACE_ABOVE => {
                stack[sp] = condition(ace_rad > param, ace_rad.is_finite());
                sp += 1;
            }
            COND_WHEEL_ABOVE => {
                stack[sp] = condition(
                    wheel_norm > param,
                    y.len() > BASE_SIZE && !wheel_norm.is_nan(),
                );
                sp += 1;
            }
            COND_WHEEL_BELOW => {
                stack[sp] = condition(
                    wheel_norm < param,
                    y.len() > BASE_SIZE && !wheel_norm.is_nan(),
                );
                sp += 1;
            }
            // NaN means unavailable. A positive overflow exceeds every finite threshold.
            COND_COV_ABOVE => {
                stack[sp] = condition(cov_trace > param, cov_trace >= 0.0);
                sp += 1;
            }
            COND_COV_BELOW => {
                stack[sp] = condition(cov_trace < param, cov_trace >= 0.0);
                sp += 1;
            }
            COND_IN_ECLIPSE => {
                stack[sp] = condition(in_eclipse, r_norm.is_finite());
                sp += 1;
            }
            COND_AFTER => {
                // The clock of this transition, started when its source set was entered.
                let start_t = work[OBC_WORK_BASE
                    + obc.conditions.n_hold_timers
                    + obc.conditions.op_fov_idx[idx] as usize];
                stack[sp] = condition(
                    start_t >= 0.0 && time_reached(elapsed_s, start_t + param),
                    true,
                );
                sp += 1;
            }
            COND_HOLD_FOR => {
                let slot = OBC_WORK_BASE + obc.conditions.op_fov_idx[idx] as usize;
                if stack[sp - 1] == Decision::True {
                    if work[slot] < 0.0 {
                        work[slot] = elapsed_s;
                    }
                    stack[sp - 1] = condition(time_reached(elapsed_s, work[slot] + param), true);
                } else {
                    work[slot] = -1.0;
                }
            }
            COND_MISSION_TIME_AFTER => {
                stack[sp] = condition(time_reached(elapsed_s, param), true);
                sp += 1;
            }
            COND_IN_FOV | COND_GS_ELEV_ABOVE => {
                let site = obc.conditions.op_fov_idx[idx] as usize;
                let rot = ecef_to_gcrf_matrix_native(epoch_jd, epoch_jd, 0.0, 0.0);
                let sat_ecef =
                    rot.transpose() * Vector3::new(y[POSITION], y[POSITION + 1], y[POSITION + 2]);
                let seen = visible(
                    sat_ecef,
                    &obc.conditions.fov_ecef[site],
                    obc.conditions.fov_limit_rad[site],
                    obc.conditions.op_kind[idx],
                );
                stack[sp] = condition(seen != obc.conditions.fov_negate[site], r_norm.is_finite());
                sp += 1;
            }
            COND_SUN_ANGLE_BELOW | COND_SUN_ANGLE_ABOVE => {
                let mut result = Decision::Unknown;
                if sun_pos[0].is_finite() && sun_pos[1].is_finite() && sun_pos[2].is_finite() {
                    let sx = sun_pos[0] - y[POSITION];
                    let sy = sun_pos[1] - y[POSITION + 1];
                    let sz = sun_pos[2] - y[POSITION + 2];
                    let s_norm = (sx * sx + sy * sy + sz * sz).sqrt();
                    if s_norm > 0.0 && s_norm.is_finite() {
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
                        let sidx = obc.conditions.op_fov_idx[idx] as usize;
                        let bore = obc.conditions.sun_boresights[sidx];
                        let cos_ang = bore[0] * bx + bore[1] * by + bore[2] * bz;
                        let matches = if kind == COND_SUN_ANGLE_BELOW {
                            cos_ang > obc.conditions.sun_cos[sidx]
                        } else {
                            cos_ang < obc.conditions.sun_cos[sidx]
                        };
                        result = condition(matches, cos_ang.is_finite());
                    }
                }
                stack[sp] = result;
                sp += 1;
            }
            COND_ALT_BELOW => {
                stack[sp] = condition(alt_m < param, alt_m.is_finite());
                sp += 1;
            }
            COND_ALT_ABOVE => {
                stack[sp] = condition(alt_m > param, alt_m.is_finite());
                sp += 1;
            }
            COND_WHEEL_SAT_BELOW => {
                stack[sp] = condition(max_sat < param, has_sat);
                sp += 1;
            }
            COND_WHEEL_SAT_ABOVE => {
                stack[sp] = condition(max_sat > param, has_sat);
                sp += 1;
            }
            COND_RATE_ERR_BELOW => {
                stack[sp] = condition(rate_err < param, rate_err >= 0.0);
                sp += 1;
            }
            COND_RATE_ERR_ABOVE => {
                stack[sp] = condition(rate_err > param, rate_err >= 0.0);
                sp += 1;
            }
            COND_EST_FAILED => {
                stack[sp] = condition(work[ESTIMATOR_FAILED_SLOT] != 0.0, true);
                sp += 1;
            }
            COND_EST_VALID => {
                stack[sp] = condition(est_valid, true);
                sp += 1;
            }
            _ => {
                stack[sp] = Decision::Unknown;
                sp += 1;
            }
        }
        if sp > previous && stack[previous] == Decision::Unknown {
            missing[previous] = match kind {
                COND_WHEEL_ABOVE | COND_WHEEL_BELOW | COND_WHEEL_SAT_ABOVE
                | COND_WHEEL_SAT_BELOW => !pending.wheels,
                COND_RATE_ABOVE | COND_RATE_BELOW => !pending.gyro,
                COND_RATE_ERR_ABOVE | COND_RATE_ERR_BELOW => !pending.rate_error,
                _ => true,
            };
        }
    }
    (stack[0], stack[0] == Decision::Unknown && missing[0])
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
    body_rate: f64,
) {
    for k in obc.conditions.trans_start[state]..obc.conditions.trans_end[state] {
        let _ = eval_cond_rpn(
            obc.conditions.trans_op_start[k],
            obc.conditions.trans_op_end[k],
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
            body_rate,
            PendingReadings::default(),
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
        y,
        elapsed_s,
        epoch_jd,
        dt_obc,
        obc,
        work,
        ace_rad,
        cov_trace,
        in_eclipse,
        rate_err,
        sun_pos,
        est_valid,
        rate_norm(y[RATES], y[RATES + 1], y[RATES + 2]),
        None,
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
    body_rate: f64,
    matches: Option<&mut [bool]>,
) -> (usize, i64, i64, i64, i64) {
    step_obc_with_entries(
        y,
        elapsed_s,
        epoch_jd,
        dt_obc,
        obc,
        work,
        ace_rad,
        cov_trace,
        in_eclipse,
        rate_err,
        sun_pos,
        est_valid,
        body_rate,
        PendingReadings::default(),
        matches,
        |_, _| {},
    )
}

/// Report each actual entry and its optional telecommand transition in
/// execution order. A poll can accept several commands, including self-loops.
#[allow(clippy::too_many_arguments)]
pub fn step_obc_with_entries(
    y: &[f64],
    elapsed_s: f64,
    epoch_jd: f64,
    _dt_obc: f64,
    obc: &OBCRuntime,
    work: &mut [f64],
    ace_rad: f64,
    cov_trace: f64,
    in_eclipse: bool,
    rate_err: f64,
    sun_pos: [f64; 3],
    est_valid: bool,
    body_rate: f64,
    pending: PendingReadings,
    mut matches: Option<&mut [bool]>,
    mut on_entry: impl FnMut(usize, Option<usize>),
) -> (usize, i64, i64, i64, i64) {
    work[UNAVAILABLE_SLOT] = 0.0;
    let mut state = work[0] as usize;
    let mut cmd_mode = -1_i64;
    let mut cmd_goal = -1_i64;
    let mut entered_state = -1_i64;
    let mut fired_tc_idx = -1_i64;

    if obc.faults.enabled && work[3] == 0.0 {
        for i in 0..obc.faults.monitor_kinds.len() {
            let mkind = obc.faults.monitor_kinds[i];
            let limit = obc.faults.monitor_thresholds[i];
            let mut missing = false;
            let tripped = match mkind {
                FDIR_ANGULAR_RATE => {
                    missing = body_rate.is_nan() && !pending.gyro;
                    body_rate > limit
                }
                FDIR_WHEEL_SAT => {
                    let mut hit = false;
                    missing =
                        y.len() <= BASE_SIZE || obc.rw_max_momentum.len() != y.len() - BASE_SIZE;
                    if y.len() > BASE_SIZE && !obc.rw_max_momentum.is_empty() {
                        let n_check = (y.len() - BASE_SIZE).min(obc.rw_max_momentum.len());
                        for j in 0..n_check {
                            let h_max = obc.rw_max_momentum[j];
                            if h_max <= 0.0 || (y[BASE_SIZE + j].is_nan() && !pending.wheels) {
                                missing = true;
                            } else if (y[BASE_SIZE + j].abs() / h_max) > limit {
                                hit = true;
                                break;
                            }
                        }
                    }
                    hit
                }
                FDIR_ACE => {
                    let ace_slot = obc.faults.monitor_ace_slot[i];
                    if !obc.faults.monitor_scope[i][state] {
                        if ace_slot >= 0 {
                            work[ace_slot as usize] = -1.0;
                        }
                        false
                    } else {
                        missing = !ace_rad.is_finite();
                        let above = !missing && ace_rad > limit;
                        if ace_slot >= 0 {
                            // Debounce: the error must stay above the limit for
                            // the monitor duration before commanding the target.
                            if above {
                                if work[ace_slot as usize] < 0.0 {
                                    work[ace_slot as usize] = elapsed_s;
                                }
                                time_reached(
                                    elapsed_s,
                                    work[ace_slot as usize] + obc.faults.monitor_durations[i],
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
                FDIR_COV => {
                    missing = cov_trace.is_nan() || cov_trace < 0.0;
                    cov_trace > limit
                }
                _ => false,
            };
            if missing && !tripped && work[UNAVAILABLE_SLOT] == 0.0 {
                work[UNAVAILABLE_SLOT] = -((i + 1) as f64);
            }
            if tripped {
                work[3] = 1.0;
                let mut fdir_target = obc.faults.monitor_targets[i];
                let f_start = obc.faults.trans_start[state];
                let f_end = obc.faults.trans_end[state];
                for k in f_start..f_end {
                    let mon_filter = obc.faults.trans_monitor[k];
                    if mon_filter < 0 || mon_filter == i as i64 {
                        fdir_target = obc.faults.trans_target[k];
                        break;
                    }
                }
                let (st, cm, cg) = enter_state(fdir_target, elapsed_s, obc, work, -1);
                on_entry(st, None);
                eval_entry_conditions(
                    st, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace, in_eclipse,
                    rate_err, sun_pos, est_valid, body_rate,
                );
                return (st, cm, cg, st as i64, -1);
            }
        }
    }

    let mut tc_idx = work[1] as usize;
    let next_tc_t = obc.timeline.times[tc_idx];
    let auto_t = work[2];
    if time_reached(elapsed_s, next_tc_t) || time_reached(elapsed_s, auto_t) {
        while time_reached(elapsed_s, obc.timeline.times[tc_idx]) {
            let cmd = obc.timeline.codes[tc_idx];
            let tl_goal = obc.timeline.goals[tc_idx];
            tc_idx += 1;
            work[1] = tc_idx as f64;
            let start = obc.commands.start[state];
            let end = obc.commands.end[state];
            for k in start..end {
                if obc.commands.code[k] == cmd {
                    let target = obc.commands.target[k];
                    if target != state {
                        work[3] = 0.0;
                    }
                    let tr_goal = obc.commands.goal[k];
                    let override_goal = if tl_goal >= 0 { tl_goal } else { tr_goal };
                    let (st, cm, cg) = enter_state(target, elapsed_s, obc, work, override_goal);
                    on_entry(st, Some(k));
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
            let after_base = OBC_WORK_BASE + obc.conditions.n_hold_timers;
            // (timer, priority, deadline, start)
            let mut best: Option<(usize, i32, f64, f64)> = None;
            for i in 0..obc.timers.count {
                if obc.timers.target[i] < 0 || !obc.timers.src_mask[i * ns + state] {
                    continue;
                }
                let start_t = work[after_base + i];
                let deadline = start_t + obc.timers.duration[i];
                if start_t < 0.0 || !time_reached(elapsed_s, deadline) {
                    continue;
                }
                let prio = obc.timers.priority[i];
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
                let tgt = obc.timers.target[timer] as usize;
                if tgt != state {
                    work[3] = 0.0;
                }
                let (st, cm, cg) = enter_state(tgt, elapsed_s, obc, work, -1);
                on_entry(st, None);
                state = st;
                // The transition that fired starts again even when its target
                // lies inside its own source set.
                if obc.timers.src_mask[timer * ns + state] {
                    work[after_base + timer] = elapsed_s;
                    refresh_next_timed(state, obc, work);
                }
                entered_state = st as i64;
                (cmd_mode, cmd_goal) = merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
            }
        }
    }

    // A newly entered mode cannot take an automatic exit until the next poll.
    // Still evaluate the general conditions below to start HoldFor at entry.
    let fov_start = obc.visibility.trans_start[state];
    let fov_end = obc.visibility.trans_end[state];
    let check_fov = entered_state < 0 && fov_start < fov_end;
    if check_fov && !y[POSITION..VELOCITY].iter().all(|v| v.is_finite()) {
        if work[UNAVAILABLE_SLOT] == 0.0 {
            work[UNAVAILABLE_SLOT] = (obc.conditions.trans_target.len() + fov_start + 1) as f64;
        }
    } else if check_fov {
        let rot = ecef_to_gcrf_matrix_native(epoch_jd, epoch_jd, 0.0, 0.0);
        let sat_ecef =
            rot.transpose() * Vector3::new(y[POSITION], y[POSITION + 1], y[POSITION + 2]);
        for k in fov_start..fov_end {
            let in_cone = visible(
                sat_ecef,
                &obc.visibility.ecef[k],
                obc.visibility.limit_rad[k],
                COND_IN_FOV,
            );
            let triggered = if obc.visibility.negate[k] {
                !in_cone
            } else {
                in_cone
            };
            if triggered {
                let fov_target = obc.visibility.target[k];
                if fov_target != state {
                    work[3] = 0.0;
                }
                let (st, cm, cg) =
                    enter_state(fov_target, elapsed_s, obc, work, obc.visibility.goal[k]);
                on_entry(st, None);
                state = st;
                entered_state = st as i64;
                (cmd_mode, cmd_goal) = merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
                eval_entry_conditions(
                    state, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace, in_eclipse,
                    rate_err, sun_pos, est_valid, body_rate,
                );
                return (state, cmd_mode, cmd_goal, entered_state, fired_tc_idx);
            }
        }
    }

    // General boolean/threshold condition transitions. These are evaluated
    // even on the tick a state was entered so a HoldFor timer starts at entry;
    // the transition itself only fires when the state was not entered this tick.
    // A state entered here gets the same entry-tick evaluation.
    {
        let c_start = obc.conditions.trans_start[state];
        let c_end = obc.conditions.trans_end[state];
        if c_start < c_end {
            for k in c_start..c_end {
                let (decision, missing) = eval_cond_rpn(
                    obc.conditions.trans_op_start[k],
                    obc.conditions.trans_op_end[k],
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
                    body_rate,
                    pending,
                );
                if missing && entered_state < 0 && work[UNAVAILABLE_SLOT] == 0.0 {
                    work[UNAVAILABLE_SLOT] = (k + 1) as f64;
                }
                if decision == Decision::True && entered_state < 0 {
                    let cond_target = obc.conditions.trans_target[k];
                    if cond_target != state {
                        work[3] = 0.0;
                    }
                    let (st, cm, cg) = enter_state(
                        cond_target,
                        elapsed_s,
                        obc,
                        work,
                        obc.conditions.trans_goal[k],
                    );
                    on_entry(st, None);
                    state = st;
                    restart_fired_timers(
                        obc.conditions.trans_op_start[k],
                        obc.conditions.trans_op_end[k],
                        state,
                        elapsed_s,
                        obc,
                        work,
                    );
                    entered_state = st as i64;
                    (cmd_mode, cmd_goal) = merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
                    eval_entry_conditions(
                        state, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace, in_eclipse,
                        rate_err, sun_pos, est_valid, body_rate,
                    );
                    return (state, cmd_mode, cmd_goal, entered_state, fired_tc_idx);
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
