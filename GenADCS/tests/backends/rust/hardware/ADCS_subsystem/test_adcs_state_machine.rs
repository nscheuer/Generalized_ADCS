use std::collections::BTreeMap;
use std::sync::Arc;

use crate::controllers::{BDot, ControllerTable};
use crate::goals::{NadirGoal, NoGoal, QuaternionGoal};
use crate::state_machine::{
    evaluate_goal_default_mu, init_adcs_work, prepare_adcs_sm, step_adcs_sm, ADCSMode,
    ADCSStateMachine, ADCSTimelineTarget, GoalTable, GOAL_NADIR, GOAL_NONE, GOAL_PARAM_WIDTH,
    GOAL_QUATERNION,
};

#[test]
fn test_adcs_state_machine_modes_masks_and_timeline() {
    let mut gt = GoalTable::new();
    let mut ct = ControllerTable::new();

    let mut detumble_act = BTreeMap::new();
    detumble_act.insert("Magnetorquer".to_string(), true);
    let detumble = ADCSMode::new(
        "detumble".to_string(),
        Some(Arc::new(NoGoal)),
        GOAL_NONE,
        [0.0; GOAL_PARAM_WIDTH],
        "NoGoal".to_string(),
        Some(Arc::new(BDot::new(5e4).unwrap())),
        BTreeMap::new(),
        detumble_act,
    )
    .unwrap();

    let mut point_sens = BTreeMap::new();
    point_sens.insert("Gyroscope".to_string(), false);
    let point = ADCSMode::new(
        "point".to_string(),
        Some(Arc::new(NadirGoal::new())),
        GOAL_NADIR,
        [0.0; GOAL_PARAM_WIDTH],
        "NadirGoal".to_string(),
        None,
        point_sens,
        BTreeMap::new(),
    )
    .unwrap();

    let q_goal = Arc::new(QuaternionGoal::new([1.0, 0.0, 0.0, 0.0], None).unwrap());
    let sm = ADCSStateMachine::new(
        "detumble".to_string(),
        vec![detumble.clone(), point],
        vec![
            (1.5, ADCSTimelineTarget::ModeName("point".to_string())),
            (
                3.0,
                ADCSTimelineTarget::GoalSpec {
                    goal: q_goal,
                    kind: GOAL_QUATERNION,
                    params: [1.0, 0.0, 0.0, 0.0],
                    label: "QuaternionGoal".to_string(),
                },
            ),
        ],
    )
    .unwrap();

    let rt = prepare_adcs_sm(
        Some(&sm),
        Some(&mut gt),
        Some(&mut ct),
        &["Gyroscope"],
        &[],
        &["Magnetorquer"],
        &[],
    )
    .unwrap();
    assert!(rt.enabled);
    assert_eq!(rt.initial_mode, 0);
    assert_eq!(rt.mode_sensor_mask[1][0], 0);
    assert_eq!(rt.mode_mtq_mask[0][0], 1);

    let mut work = init_adcs_work(&rt);
    assert_eq!(work, [0, 0, 0]);

    let (m1, g1) = step_adcs_sm(0.5, &rt, &mut work, 1, -1);
    assert_eq!(m1, 1);
    assert_eq!(rt.goal_names[g1], "NadirGoal");

    let (m2, g2) = step_adcs_sm(3.0, &rt, &mut work, -1, -1);
    assert_eq!(m2, 1);
    assert_eq!(rt.goal_names[g2], "QuaternionGoal");

    let mut state = [0.0; 13];
    state[0] = 1.0;
    state[7] = 6_878_137.0;
    state[11] = 7_612.6;
    let (q_ref, w_ref) = evaluate_goal_default_mu(g2, &rt, &state, 2_461_000.5);
    assert!((q_ref[0] - 1.0).abs() < 1e-12);
    assert!(w_ref.iter().all(|&v| v.abs() < 1e-12));

    assert!(ADCSStateMachine::new(
        "detumble".to_string(),
        vec![detumble],
        vec![(1.0, ADCSTimelineTarget::ModeName("missing".to_string()))],
    )
    .is_err());
}

fn quaternion_goal_spec(q: [f64; 4]) -> ADCSTimelineTarget {
    ADCSTimelineTarget::GoalSpec {
        goal: Arc::new(QuaternionGoal::new(q, None).unwrap()),
        kind: GOAL_QUATERNION,
        params: q,
        label: "QuaternionGoal".to_string(),
    }
}

fn goal_list_mode(qa: [f64; 4]) -> ADCSMode {
    ADCSMode::new(
        "goal_list".to_string(),
        Some(Arc::new(QuaternionGoal::new(qa, None).unwrap())),
        GOAL_QUATERNION,
        qa,
        "QuaternionGoal".to_string(),
        None,
        BTreeMap::new(),
        BTreeMap::new(),
    )
    .unwrap()
}

/// A single mode with a Goal-only timeline, the form GoalList produces.
/// Expected rows follow from the rule "apply every entry with
/// elapsed >= t_i, in time order", worked out by hand below.
#[test]
fn test_adcs_state_machine_goal_only_schedule() {
    let qa = [1.0, 0.0, 0.0, 0.0];
    let qb = [0.0, 1.0, 0.0, 0.0];
    let qc = [0.0, 0.0, 1.0, 0.0];

    // Unsorted input {2.5: C, 2.0: B}, stepped at 0, 1, 2, 3 s:
    // t=0 and t=1 keep A, t=2 fires the 2.0 entry (>=), t=3 fires 2.5.
    let sm = ADCSStateMachine::new(
        "goal_list".to_string(),
        vec![goal_list_mode(qa)],
        vec![(2.5, quaternion_goal_spec(qc)), (2.0, quaternion_goal_spec(qb))],
    )
    .unwrap();
    let mut gt = GoalTable::new();
    let mut ct = ControllerTable::new();
    let rt = prepare_adcs_sm(Some(&sm), Some(&mut gt), Some(&mut ct), &[], &[], &[], &[])
        .unwrap();
    let mut work = init_adcs_work(&rt);
    for (t, expected) in [(0.0, qa), (1.0, qa), (2.0, qb), (3.0, qc)] {
        let (mode, goal) = step_adcs_sm(t, &rt, &mut work, -1, -1);
        assert_eq!(mode, 0);
        assert_eq!(rt.goal_params[goal], expected, "t = {t}");
    }

    // {2.5: B, 3.5: C} stepped every 2 s: both entries are due at t=4 and
    // apply in time order, so C wins and B is never active.
    let sm = ADCSStateMachine::new(
        "goal_list".to_string(),
        vec![goal_list_mode(qa)],
        vec![(2.5, quaternion_goal_spec(qb)), (3.5, quaternion_goal_spec(qc))],
    )
    .unwrap();
    let mut gt = GoalTable::new();
    let mut ct = ControllerTable::new();
    let rt = prepare_adcs_sm(Some(&sm), Some(&mut gt), Some(&mut ct), &[], &[], &[], &[])
        .unwrap();
    let mut work = init_adcs_work(&rt);
    for (t, expected) in [(0.0, qa), (2.0, qa), (4.0, qc)] {
        let (mode, goal) = step_adcs_sm(t, &rt, &mut work, -1, -1);
        assert_eq!(mode, 0);
        assert_eq!(rt.goal_params[goal], expected, "t = {t}");
    }
    assert_eq!(work[2], 2);
}
