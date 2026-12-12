//! OBC estimate conditions at t=0 see the initial estimate.
//!
//! The control loop steps the OBC at t=0 before the first sensor sample and
//! estimator update. Its attitude-error and covariance conditions must then read
//! the estimator's initial quaternion and the trace of its initial covariance P0,
//! as the C++ and Python loops do, not the true attitude or a NaN.
//!
//! Expected values are written out here: the initial quaternion given to each
//! estimator and the hand-summed diagonal of each P0 (the full (6 + n_aug)^2
//! matrix for the augmented filters).

use std::collections::BTreeMap;
use std::sync::Arc;

use adcs_subsystem::controllers::runtime::{prepare_controllers, ControllerTable};
use adcs_subsystem::goals::{NoGoal, QuaternionGoal};
use adcs_subsystem::state_machine::{
    prepare_adcs_sm, ADCSMode, ADCSStateMachine, GoalTable as AdcsGoalTable, GOAL_NONE,
    GOAL_PARAM_WIDTH,
};
use obc_subsystem::obc_subsystem::OBCSubsystem;
use obc_subsystem::runtime::{prepare_obc, GoalTable as ObcGoalTable};
use obc_subsystem::state_machine::{
    ADCSBinding, And, Mode, ModeBindings, StateMachine, ThresholdTrigger, Transition, Trigger,
};

use crate::augmented_attitude_mekf::{AugmentedAttitudeMEKF, PsdSpec};
use crate::augmented_attitude_srukf::AugmentedSrukfRuntimeState;
use crate::augmented_attitude_ukf::AugmentedUkfRuntimeState;
use crate::base::AttitudeEstimator;
use crate::control_loop::ControlLoopContext;
use crate::simulation_sampling::{EstimateState, SimulationSampler};
use crate::Runtime;

const DT: f64 = 0.25;
const EPOCH_JD: f64 = 2_461_000.5;
const MU: f64 = 3.986_004_418e14;
const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 0.0];
// 30 deg about z: cos 15 deg, sin 15 deg.
const Q0: [f64; 4] = [0.965_925_826_289_068_3, 0.0, 0.0, 0.258_819_045_102_520_7];
const W0: [f64; 3] = [0.01, -0.02, 0.03];

fn bare_runtime() -> Runtime {
    let eye = [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]];
    let inv = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
    Runtime {
        mu: MU,
        radius: 6_378_137.0,
        mass: 10.0,
        inertia: eye,
        inverse_inertia: inv,
        zonals: Vec::new(),
        normals: Vec::new(),
        arms: Vec::new(),
        areas: Vec::new(),
        drag_coefficients: Vec::new(),
        optical_coefficients: Vec::new(),
        dipole: [0.0; 3],
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
        drag_force: false,
        drag_torque: false,
        srp_force: false,
        srp_torque: false,
        gravity_gradient: false,
        third_body: false,
        ephemeris: None,
        magnetic: None,
        wheel_axes: Vec::new(),
        wheel_inertias: Vec::new(),
        inverse_bus_inertia: inv,
        wheel_commands: Vec::new(),
        wheel_max_momentum: Vec::new(),
    }
}

fn diag6(d: [f64; 6]) -> [[f64; 6]; 6] {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { d[i] } else { 0.0 }))
}

const P0_DIAG: [f64; 6] = [1e-4, 2e-4, 3e-4, 4e-5, 5e-5, 6e-5];
const P0_TRACE: f64 = 7.5e-4; // (1 + 2 + 3) e-4 + (4 + 5 + 6) e-5
const ACC_PSD: [[f64; 3]; 3] = [[1e-8, 0.0, 0.0], [0.0, 1e-8, 0.0], [0.0, 0.0, 1e-8]];

fn base() -> AttitudeEstimator {
    AttitudeEstimator::new(Q0, W0, diag6(P0_DIAG), ACC_PSD, Vec::new()).unwrap()
}

// Augmented: external torque (3 states), P0 = diag(P0_DIAG, 7e-6, 8e-6, 9e-6).
const AUG_TRACE: f64 = 7.74e-4; // P0_TRACE + (7 + 8 + 9) e-6

fn augmented() -> AugmentedAttitudeMEKF {
    let d = [1e-4, 2e-4, 3e-4, 4e-5, 5e-5, 6e-5, 7e-6, 8e-6, 9e-6];
    let cov: Vec<Vec<f64>> = (0..9)
        .map(|i| (0..9).map(|j| if i == j { d[i] } else { 0.0 }).collect())
        .collect();
    AugmentedAttitudeMEKF::new(
        Q0,
        W0,
        cov,
        ACC_PSD,
        PsdSpec::Scalar(0.0),
        None,
        false,
        None,
        PsdSpec::Scalar(0.0),
        false,
        None,
        PsdSpec::Scalar(0.0),
        true,
        None,
        PsdSpec::Scalar(1e-12),
        None,
        Vec::new(),
    )
    .unwrap()
}

fn augmented_state() -> crate::augmented_attitude_mekf::AugmentedRuntimeState {
    augmented()
        .into_runtime_state(&[], Some(bare_runtime().inertia))
        .unwrap()
}

/// Every estimator kind, with its hand-computed trace(P0).
fn every_estimator() -> Vec<(&'static str, EstimateState, f64)> {
    let ekf_p: [[f64; 7]; 7] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if i != j {
                0.0
            } else if i < 6 {
                P0_DIAG[i]
            } else {
                1e-5
            }
        })
    });
    vec![
        ("MEKF", EstimateState::Mekf(base()), P0_TRACE),
        (
            "EKF",
            EstimateState::Ekf(
                crate::attitude_ekf::AttitudeEKF::new(Q0, W0, ekf_p, ACC_PSD, Vec::new()).unwrap(),
            ),
            P0_TRACE + 1e-5,
        ),
        (
            "SequentialUKF",
            EstimateState::Ukf(
                crate::attitude_sequential_ukf::AttitudeSequentialUKF::new(base(), 1e-3, 2.0, 0.0)
                    .unwrap(),
            ),
            P0_TRACE,
        ),
        (
            "BatchedUKF",
            EstimateState::BatchedUkf(
                crate::attitude_batched_ukf::AttitudeBatchedUKF::new(base(), 1e-3, 2.0, 0.0)
                    .unwrap(),
            ),
            P0_TRACE,
        ),
        (
            "SequentialSRUKF",
            EstimateState::Srukf(
                crate::attitude_sequential_srukf::AttitudeSequentialSRUKF::new(
                    base(),
                    1e-3,
                    2.0,
                    0.0,
                )
                .unwrap(),
            ),
            P0_TRACE,
        ),
        ("AugmentedMEKF", EstimateState::AugmentedMekf(augmented_state()), AUG_TRACE),
        (
            "AugmentedUKF",
            EstimateState::AugmentedUkf(AugmentedUkfRuntimeState {
                base: augmented_state(),
                alpha: 1e-3,
                beta: 2.0,
                kappa: 0.0,
            }),
            AUG_TRACE,
        ),
        (
            "AugmentedSRUKF",
            EstimateState::AugmentedSrukf(AugmentedSrukfRuntimeState {
                base: augmented_state(),
                alpha: 1e-3,
                beta: 2.0,
                kappa: 0.0,
            }),
            AUG_TRACE,
        ),
    ]
}

fn sampler(estimate: Option<EstimateState>) -> SimulationSampler {
    SimulationSampler::new(Vec::new(), [0; 8], estimate, EPOCH_JD, 0, false)
}

#[test]
fn sampler_reports_initial_estimate_before_first_sample() {
    for (name, est, trace) in every_estimator() {
        let s = sampler(Some(est));
        let q = s.estimate_quaternion().unwrap();
        for k in 0..4 {
            assert!((q[k] - Q0[k]).abs() < 1e-15, "{name}: q = {q:?}");
        }
        let got = s.covariance_trace();
        assert!(
            (got - trace).abs() < 1e-18,
            "{name}: trace {got:e}, expected {trace:e}"
        );
    }
    let none = sampler(None);
    assert!(none.estimate_quaternion().is_none());
    assert!(none.covariance_trace().is_nan());
}

fn threshold(value: f64) -> ThresholdTrigger {
    ThresholdTrigger::new(value, "threshold").unwrap()
}

fn mode(name: &str, bindings: ModeBindings) -> Mode {
    Mode::new(name.to_string(), Vec::new(), None, None, None, bindings).unwrap()
}

/// Steps the state machines once at t = 0 (before any sample, as the
/// propagators do) and returns the OBC mode index the loop records.
fn obc_mode_at_t0(
    sm: StateMachine,
    estimate: Option<EstimateState>,
    truth_q: [f64; 4],
) -> i64 {
    let hold = ADCSMode::new(
        "hold".to_string(),
        Some(Arc::new(NoGoal)),
        GOAL_NONE,
        [0.0; GOAL_PARAM_WIDTH],
        "NoGoal".to_string(),
        None,
        BTreeMap::new(),
        BTreeMap::new(),
    )
    .unwrap();
    let adcs_sm = ADCSStateMachine::new("hold".to_string(), vec![hold], Vec::new()).unwrap();
    let mut adcs_gt = AdcsGoalTable::new();
    let mut ctrl_table = ControllerTable::new();
    let mut adcs_sm_rt = prepare_adcs_sm(
        Some(&adcs_sm),
        Some(&mut adcs_gt),
        Some(&mut ctrl_table),
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    // Same goal-table hand-off as the production loop.
    let mut obc_gt = ObcGoalTable::new();
    for i in 1..adcs_sm_rt.goal_objects.len() {
        obc_gt.register_named(Some(adcs_sm_rt.goal_objects[i].clone()), "Goal");
    }
    let mut mode_ids = BTreeMap::new();
    for (idx, name) in adcs_sm_rt.mode_names.iter().enumerate() {
        mode_ids.insert(name.clone(), idx);
    }
    let obc = OBCSubsystem::new(Some(sm), None, 1, Vec::new()).unwrap();
    let obc_rt = prepare_obc(Some(&obc), &mode_ids, Some(&mut obc_gt), &[], &[], &[], &[]).unwrap();
    for obj in obc_gt.objects.into_iter().skip(adcs_sm_rt.goal_objects.len()) {
        adcs_sm_rt.goal_objects.push(obj);
    }
    let mut runtime = bare_runtime();
    let ctrl_rt = prepare_controllers(
        &[],
        &[],
        Vec::new(),
        Vec::new(),
        Some(&mut ctrl_table),
        None,
        None,
        Some(runtime.inertia),
        Some(runtime.inertia),
    )
    .unwrap();
    let mut sampler = sampler(estimate);
    let mut ctx = ControlLoopContext::new(
        true,
        obc_rt,
        true,
        adcs_sm_rt,
        false,
        0,
        ctrl_rt,
        &sampler,
        MU,
        EPOCH_JD,
        DT,
        DT,
        0,
        0,
        0,
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let r = 6_878_137.0;
    let v = (MU / r).sqrt();
    let y = [
        truth_q[0], truth_q[1], truth_q[2], truth_q[3], 0.0, 0.0, 0.0, r, 0.0, 0.0, 0.0, v, 0.0,
    ];
    ctx.step_state_machines(0.0, &y, &mut sampler, &mut runtime, true, true);
    ctx.record(0.0, &y);
    ctx.sm_trace[0]
}

/// init -> large if ACE > 0.5 rad (priority 10), init -> fine if ACE < 0.1 rad.
fn ace_machine(goal_q: [f64; 4]) -> StateMachine {
    let goal = Arc::new(QuaternionGoal::new(goal_q, None).unwrap());
    let init = mode(
        "init",
        ModeBindings {
            adcs: Some(ADCSBinding::ModeAndGoal("hold".to_string(), goal)),
            ..Default::default()
        },
    );
    StateMachine::new(
        "init".to_string(),
        vec![init, mode("fine", ModeBindings::default()), mode("large", ModeBindings::default())],
        vec![
            Transition::new(
                "init".to_string(),
                "large".to_string(),
                Trigger::ACEAbove(threshold(0.5)),
                10,
            )
            .unwrap(),
            Transition::new(
                "init".to_string(),
                "fine".to_string(),
                Trigger::ACEBelow(threshold(0.1)),
                5,
            )
            .unwrap(),
        ],
        Vec::new(),
    )
    .unwrap()
}

/// init -> at_p0 when trace(P) is within 1e-9 (relative) of `trace`.
fn covariance_machine(trace: f64) -> StateMachine {
    let bracket = And::new(vec![
        Trigger::CovarianceAbove(threshold(trace * (1.0 - 1e-9))),
        Trigger::CovarianceBelow(threshold(trace * (1.0 + 1e-9))),
    ])
    .unwrap();
    StateMachine::new(
        "init".to_string(),
        vec![mode("init", ModeBindings::default()), mode("at_p0", ModeBindings::default())],
        vec![Transition::new("init".to_string(), "at_p0".to_string(), Trigger::And(bracket), 0)
            .unwrap()],
        Vec::new(),
    )
    .unwrap()
}

// Truth 90 deg about x; the estimate Q0 is 30 deg about z.
const TRUTH_90X: [f64; 4] = [
    std::f64::consts::FRAC_1_SQRT_2,
    std::f64::consts::FRAC_1_SQRT_2,
    0.0,
    0.0,
];

#[test]
fn t0_attitude_error_uses_the_initial_estimate() {
    // Goal = Q0: the estimate error is 0 rad -> "fine" (1). The truth is
    // 90 deg away from it (ACE = pi/2 > 0.5) and would give "large" (2).
    for (name, est, _) in every_estimator() {
        let mode = obc_mode_at_t0(ace_machine(Q0), Some(est), TRUTH_90X);
        assert_eq!(mode, 1, "{name}");
    }
}

#[test]
fn t0_attitude_error_without_estimator_uses_the_truth() {
    let mode = obc_mode_at_t0(ace_machine(IDENTITY), None, TRUTH_90X);
    assert_eq!(mode, 2);
}

#[test]
fn t0_covariance_condition_uses_trace_of_initial_covariance() {
    for (name, est, trace) in every_estimator() {
        let mode = obc_mode_at_t0(covariance_machine(trace), Some(est), IDENTITY);
        assert_eq!(mode, 1, "{name}: trace(P0) = {trace:e}");
    }
}

#[test]
fn augmented_covariance_condition_uses_the_full_trace() {
    // The attitude/rate block alone has trace P0_TRACE: it must not match.
    let mode = obc_mode_at_t0(
        covariance_machine(P0_TRACE),
        Some(EstimateState::AugmentedMekf(augmented_state())),
        IDENTITY,
    );
    assert_eq!(mode, 0);
}

#[test]
fn t0_covariance_condition_without_estimator_does_not_fire() {
    let mode = obc_mode_at_t0(covariance_machine(P0_TRACE), None, IDENTITY);
    assert_eq!(mode, 0);
}
