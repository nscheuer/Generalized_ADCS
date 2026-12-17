use std::collections::BTreeMap;
use std::sync::Arc;

use adcs_subsystem::controllers::attitude_controller::AttitudeController;
use adcs_subsystem::controllers::controller::{Controller, NoController};
use adcs_subsystem::controllers::feedback::MRPFeedbackLinearized;
use adcs_subsystem::controllers::runtime::{prepare_controllers, ControllerTable};
use adcs_subsystem::goals::{NoGoal, QuaternionGoal};
use adcs_subsystem::state_machine::{
    prepare_adcs_sm, ADCSMode, ADCSStateMachine, ADCSTimelineTarget, GoalTable, GOAL_NONE,
    GOAL_PARAM_WIDTH, GOAL_QUATERNION,
};
use obc_subsystem::obc_subsystem::OBCSubsystem;
use obc_subsystem::runtime::{prepare_obc, GoalTable as ObcGoalTable};
use obc_subsystem::state_machine::{After, Mode, ModeBindings, StateMachine, Transition, Trigger};

use crate::control_loop::ControlLoopContext;
use crate::simulation_sampling::SimulationSampler;
use crate::Runtime;

const DT: f64 = 0.25;
const ADCS_EVERY: usize = 4;
const STEPS: usize = 16;
const EPOCH_JD: f64 = 2_461_000.5;

fn goal_quaternion() -> [f64; 4] {
    [0.3_f64.cos(), 0.0, 0.3_f64.sin(), 0.0]
}

fn wheel_runtime() -> Runtime {
    let inertia = [[0.13, 0.0, 0.0], [0.0, 0.10, 0.0], [0.0, 0.0, 0.05]];
    let inverse = [
        [1.0 / 0.13, 0.0, 0.0],
        [0.0, 1.0 / 0.10, 0.0],
        [0.0, 0.0, 1.0 / 0.05],
    ];
    let axes = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 12.0,
        inertia,
        inverse_inertia: inverse,
        zonals: Vec::new(),
        normals: Vec::new(),
        arms: Vec::new(),
        areas: Vec::new(),
        drag_coefficients: Vec::new(),
        optical_coefficients: Vec::new(),
        dipole: [0.0; 3],
        body_disturbances: crate::BodyDisturbances::default(),
        drag_force: false,
        drag_torque: false,
        sentman: None,
        srp_force: false,
        srp_torque: false,
        gravity_gradient: false,
        third_body: false,
        space_weather: Default::default(),
        atmosphere: atmosphere_native::NativeAtmosphere::Nrlmsise,
        ephemeris: None,
        magnetic: None,
        wheel_axes: axes,
        wheel_inertias: vec![1e-4; 3],
        inverse_bus_inertia: inverse,
        wheel_commands: vec![0.0; 3],
        wheel_max_momentum: vec![0.5; 3],
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
    }
}

// ADCS: "idle" (no goal, no controller) until t = 1 s, then "point" (fixed
// QuaternionGoal, attitude controller). OBC runs every step and leaves "safe"
// for "nominal" after 1.5 s, which is not an ADCS tick. All logs on.
fn context(runtime: &Runtime, sampler: &SimulationSampler) -> ControlLoopContext {
    let rw_names = ["", "", ""];
    let idle = ADCSMode::new(
        "idle".to_string(),
        Some(Arc::new(NoGoal)),
        GOAL_NONE,
        [0.0; GOAL_PARAM_WIDTH],
        "NoGoal".to_string(),
        Some(Arc::new(NoController) as Arc<dyn Controller>),
        BTreeMap::new(),
        BTreeMap::new(),
    )
    .unwrap();
    let mut params = [0.0; GOAL_PARAM_WIDTH];
    params[..4].copy_from_slice(&goal_quaternion());
    let point = ADCSMode::new(
        "point".to_string(),
        Some(Arc::new(
            QuaternionGoal::new(goal_quaternion(), None).unwrap(),
        )),
        GOAL_QUATERNION,
        params,
        "QuaternionGoal".to_string(),
        Some(Arc::new(AttitudeController::new(
            Arc::new(MRPFeedbackLinearized::new(0.5, 0.2).unwrap()),
            None,
            None,
            None,
        )) as Arc<dyn Controller>),
        BTreeMap::new(),
        BTreeMap::new(),
    )
    .unwrap();
    let sm = ADCSStateMachine::new(
        "idle".to_string(),
        vec![idle, point],
        vec![(1.0, ADCSTimelineTarget::ModeName("point".to_string()))],
    )
    .unwrap();
    let mut goal_table = GoalTable::new();
    let mut ctrl_table = ControllerTable::new();
    let adcs_sm_rt = prepare_adcs_sm(
        Some(&sm),
        Some(&mut goal_table),
        Some(&mut ctrl_table),
        &[],
        &rw_names,
        &[],
        &[],
    )
    .unwrap();

    let obc_sm = StateMachine::new(
        "safe".to_string(),
        vec![
            Mode::new(
                "safe".to_string(),
                vec![],
                None,
                None,
                None,
                ModeBindings::default(),
            )
            .unwrap(),
            Mode::new(
                "nominal".to_string(),
                vec![],
                None,
                None,
                None,
                ModeBindings::default(),
            )
            .unwrap(),
        ],
        vec![Transition::new(
            "safe".to_string(),
            "nominal".to_string(),
            Trigger::After(After::new(1.5).unwrap()),
            0,
        )
        .unwrap()],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(obc_sm), None, 1, vec![]).unwrap();
    let mut adcs_mode_to_id = BTreeMap::new();
    adcs_mode_to_id.insert("idle".to_string(), 0);
    adcs_mode_to_id.insert("point".to_string(), 1);
    let obc_rt = prepare_obc(
        Some(&obc),
        &adcs_mode_to_id,
        Some(&mut ObcGoalTable::new()),
        &[],
        &rw_names,
        &[],
        &[],
    )
    .unwrap();

    let ctrl_rt = prepare_controllers(
        &[],
        &[],
        Vec::new(),
        Vec::new(),
        Some(&mut ctrl_table),
        Some(runtime.wheel_axes.clone()),
        Some(vec![0.05; 3]),
        Some(runtime.inertia),
        Some(runtime.inertia),
    )
    .unwrap();

    ControlLoopContext::new(
        true,
        obc_rt,
        true,
        adcs_sm_rt,
        true,
        0,
        ctrl_rt,
        sampler,
        runtime.mu,
        EPOCH_JD,
        DT * ADCS_EVERY as f64,
        DT,
        255,
        3,
        0,
        vec![true; 3],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
}

// A tumbling state that changes every step, so a command computed off-tick
// would differ from the held one.
fn state_at(k: usize) -> Vec<f64> {
    let half = 0.02 * k as f64;
    vec![
        half.cos(),
        0.3 * half.sin(),
        -0.5 * half.sin(),
        (1.0 - 0.34_f64).sqrt() * half.sin(),
        0.02 - 0.001 * k as f64,
        -0.01,
        0.03,
        7.0e6,
        0.0,
        0.0,
        0.0,
        7546.05,
        0.0,
    ]
}

// Drive the context as the solver's observer does, recording every step.
fn run() -> ControlLoopContext {
    let mut runtime = wheel_runtime();
    let mut sampler = SimulationSampler::new(Vec::new(), [0; 8], None, EPOCH_JD, 0, false);
    let mut ctx = context(&runtime, &sampler);
    for k in 0..=STEPS {
        let t = k as f64 * DT;
        let y = state_at(k);
        let on_sensor = k % ADCS_EVERY == 0;
        ctx.step_state_machines(t, &y, &mut sampler, &mut runtime, true, on_sensor).unwrap();
        if on_sensor {
            ctx.step_control(t, &y, &sampler, &mut runtime).unwrap();
        }
        ctx.record(t, &y).unwrap();
    }
    ctx
}

#[test]
fn modes_between_adcs_ticks_are_the_active_modes() {
    let ctx = run();
    assert_eq!(ctx.recorded_rows, STEPS + 1);
    for k in 0..=STEPS {
        let t = k as f64 * DT;
        let expected = [
            if t < 1.5 { 0 } else { 1 },
            if t < 1.0 { 0 } else { 1 },
            if t < 1.0 { 0 } else { 1 },
        ];
        assert_eq!(
            &ctx.sm_trace[3 * k..3 * k + 3],
            &expected,
            "row {k}, t = {t}"
        );
    }
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn commands_and_logs_are_held_between_adcs_ticks() {
    let ctx = run();
    let q_goal = goal_quaternion();
    for k in 0..=STEPS {
        let tick = k - k % ADCS_EVERY;
        let row = &ctx.ctrl_log[20 * k..20 * k + 20];
        let tick_row = &ctx.ctrl_log[20 * tick..20 * tick + 20];
        let wheel = &ctx.cmd_rw_log[3 * k..3 * k + 3];
        let tick_wheel = &ctx.cmd_rw_log[3 * tick..3 * tick + 3];
        // Commanded wheel torque, feedforward and reference: the last tick's.
        assert!(
            same_bits(wheel, tick_wheel),
            "row {k}: {wheel:?} vs {tick_wheel:?}"
        );
        assert!(same_bits(&row[7..20], &tick_row[7..20]), "row {k}: {row:?}");
        if k < ADCS_EVERY {
            continue; // idle until the tick at t = 1 s
        }
        assert_eq!(&row[..4], &q_goal, "goal attitude, row {k}");
        assert!(row[7..20].iter().all(|v| v.is_finite()), "row {k}: {row:?}");
        assert!(wheel.iter().all(|v| v.is_finite()), "row {k}: {wheel:?}");
    }
    // Each tick computes a new command, so the held value is not a constant.
    assert_ne!(&ctx.cmd_rw_log[12..15], &ctx.cmd_rw_log[24..27]);
}

#[test]
fn hold_expires_after_two_failed_adcs_ticks_and_is_never_used_while_acquiring() {
    use crate::estimator_health::Health;
    use obc_subsystem::{runtime::ESTIMATOR_FAILED_SLOT, EstimatorFailure};
    let mut runtime = wheel_runtime();
    let mut sampler = SimulationSampler::new(Vec::new(), [0; 8], None, EPOCH_JD, 0, false);
    sampler.estimator_failure = EstimatorFailure::Hold(2);
    let mut ctx = context(&runtime, &sampler);
    let mut last_good = Vec::new();
    for k in 0..=6 {
        let t = k as f64;
        let y = state_at(k * ADCS_EVERY);
        ctx.step_state_machines(t, &y, &mut sampler, &mut runtime, true, true)
            .unwrap();
        // The OBC reads the status of the preceding ADCS sample.
        assert_eq!(
            ctx.obc_work[ESTIMATOR_FAILED_SLOT] != 0.0,
            (3..=5).contains(&k)
        );
        sampler.health = match k {
            2..=4 => Health::Lost,
            6 => Health::Acquiring,
            _ => Health::Valid,
        };
        ctx.step_control(t, &y, &sampler, &mut runtime).unwrap();
        match k {
            1 | 5 => {
                last_good = runtime.wheel_commands.clone();
                assert!(last_good.iter().any(|v| *v != 0.0));
            }
            2 | 3 => assert_eq!(runtime.wheel_commands, last_good),
            _ => assert_eq!(runtime.wheel_commands, [0.0; 3]),
        }
    }
}
