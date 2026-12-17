use std::collections::BTreeMap;

use adcs_subsystem::goals::CoordinateGoal;
use frames_native::ecef_to_gcrf_matrix_native;
use nalgebra::Vector3;

use crate::fdir::{
    ACEMonitor, CovarianceMonitor, FdirMonitorSpec, WheelSaturationMonitor, FDIR,
};
use crate::obc_subsystem::OBCSubsystem;
use crate::runtime::{
    init_obc_work, prepare_obc, prepare_obc_with_rw_limits, step_obc, step_obc_core, GoalTable,
};
use crate::state_machine::{
    After, And, EstimatorValid, FDIRTriggered, GroundStationElevationAbove, HoldFor, MissionTimeAfter, Mode,
    ModeBindings, Not, Or, StateMachine, SunAngleAbove, SunAngleBelow, Telecommand, ThresholdTrigger,
    Transition, Trigger,
};

const EPOCH_JD: f64 = 2461000.5;
const R_EARTH_M: f64 = 6378137.0;

fn make_state(
    q: [f64; 4],
    rates: [f64; 3],
    pos: [f64; 3],
    vel: [f64; 3],
    wheels: &[f64],
) -> Vec<f64> {
    let mut y = Vec::with_capacity(13 + wheels.len());
    y.extend_from_slice(&q);
    y.extend_from_slice(&rates);
    y.extend_from_slice(&pos);
    y.extend_from_slice(&vel);
    y.extend_from_slice(wheels);
    y
}

fn default_state() -> Vec<f64> {
    make_state(
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [R_EARTH_M + 500_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[],
    )
}

#[test]
fn test_validation_errors() {
    assert!(HoldFor::new(
        Trigger::Telecommand(Telecommand::new("GO".into(), None, None, None).unwrap()),
        1.0,
    )
    .is_err());
    assert!(HoldFor::new(
        Trigger::RateBelow(ThresholdTrigger::new(0.1, "RateBelow").unwrap()),
        0.0,
    )
    .is_err());
    assert!(MissionTimeAfter::new(-1.0).is_err());
    assert!(GroundStationElevationAbove::new(95.0, 0.0, 0.0, 5.0, false).is_err());
    assert!(GroundStationElevationAbove::new(0.0, 0.0, 0.0, 90.0, false).is_err());
    assert!(SunAngleBelow::new([0.0, 0.0, 0.0], 10.0).is_err());
    assert!(SunAngleAbove::new([0.0, 0.0, 1.0], 181.0).is_err());
    assert!(ThresholdTrigger::new(-10.0, "AltitudeBelow").is_err());
    assert!(ThresholdTrigger::new(-0.1, "WheelSaturationAbove").is_err());
    assert!(ThresholdTrigger::new(f64::NAN, "RateErrorBelow").is_err());
    assert!(WheelSaturationMonitor::new(0.0, None, None).is_err());
    assert!(ACEMonitor::new(-0.5, None, None).is_err());
    assert!(CovarianceMonitor::new(f64::INFINITY, None, None).is_err());
}

#[test]
fn test_condition_stack_limit() {
    let prepare = |condition| {
        let sm = StateMachine::new(
            "start".into(),
            vec![leaf("start"), leaf("done")],
            vec![Transition::new("start".into(), "done".into(), condition, 0).unwrap()],
            vec![],
        )
        .unwrap();
        let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
        prepare_obc(Some(&obc), &BTreeMap::new(), None, &[], &[], &[], &[])
    };
    let low = Trigger::RateBelow(ThresholdTrigger::new(1.0, "RateBelow").unwrap());
    // Alternate operators to avoid flattening. Not and HoldFor reuse After's slot.
    let after = Trigger::After(After::new(1.0).unwrap());
    let held = Trigger::HoldFor(HoldFor::new(after, 1.0).unwrap());
    let mut nested = Trigger::Not(Not::new(held).unwrap());
    for i in 1..32 {
        let pair = vec![low.clone(), nested];
        nested = if i % 2 == 1 {
            Trigger::And(And::new(pair).unwrap())
        } else {
            Trigger::Or(Or::new(pair).unwrap())
        };
    }
    assert!(prepare(nested.clone()).unwrap().enabled);
    let overflow = Trigger::Or(Or::new(vec![low.clone(), nested]).unwrap());
    assert!(prepare(overflow).unwrap_err().contains("32 simultaneous operands"));
    assert!(prepare(Trigger::Or(Or::new(vec![low; 80]).unwrap())).unwrap().enabled);
}

#[test]
fn test_hold_for_resets_on_dip_and_fires_after_duration() {
    let sm = StateMachine::new(
        "detumble".into(),
        vec![
            Mode::new("detumble".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("nominal".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
        ],
        vec![Transition::new(
            "detumble".into(),
            "nominal".into(),
            Trigger::HoldFor(
                HoldFor::new(
                    Trigger::RateBelow(ThresholdTrigger::new(0.05, "RateBelow").unwrap()),
                    5.0,
                )
                .unwrap(),
            ),
            0,
        )
        .unwrap()],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let mut gt = GoalTable::new();
    let rt = prepare_obc(
        Some(&obc),
        &BTreeMap::new(),
        Some(&mut gt),
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    let mut work = init_obc_work(&rt);

    let low_rate = make_state(
        [1.0, 0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [R_EARTH_M + 500_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[],
    );
    let high_rate = make_state(
        [1.0, 0.0, 0.0, 0.0],
        [0.10, 0.0, 0.0],
        [R_EARTH_M + 500_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[],
    );

    let (st, _, _) = step_obc(&low_rate, 0.0, EPOCH_JD, 1.0, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "detumble");
    let (st, _, _) = step_obc(&low_rate, 4.0, EPOCH_JD, 1.0, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "detumble");

    let (st, _, _) = step_obc(&high_rate, 4.5, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "detumble");

    let (st, _, _) = step_obc(&low_rate, 5.0, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "detumble");
    let (st, _, _) = step_obc(&low_rate, 9.0, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "detumble");

    let (st, _, _) = step_obc(&low_rate, 10.0, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "nominal");
}

#[test]
fn test_hold_for_starts_timer_at_entry_tick() {
    let sm = StateMachine::new(
        "init".into(),
        vec![
            Mode::new("init".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("detumble".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("nominal".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
        ],
        vec![
            Transition::new(
                "init".into(),
                "detumble".into(),
                Trigger::Telecommand(Telecommand::new("GO".into(), None, None, None).unwrap()),
                0,
            )
            .unwrap(),
            Transition::new(
                "detumble".into(),
                "nominal".into(),
                Trigger::HoldFor(
                    HoldFor::new(
                        Trigger::RateBelow(ThresholdTrigger::new(0.05, "RateBelow").unwrap()),
                        5.0,
                    )
                    .unwrap(),
                ),
                0,
            )
            .unwrap(),
        ],
        vec![(0.0, "GO".to_string(), None)],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let mut gt = GoalTable::new();
    let rt = prepare_obc(
        Some(&obc),
        &BTreeMap::new(),
        Some(&mut gt),
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    let mut work = init_obc_work(&rt);
    let low_rate = make_state(
        [1.0, 0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [R_EARTH_M + 500_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[],
    );

    // The telecommand enters detumble at t=0, so the HoldFor timer must start
    // on the entry tick and nominal must fire at exactly t=5.0.
    let (st, _, _) = step_obc(&low_rate, 0.0, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "detumble");
    let (st, _, _) = step_obc(&low_rate, 4.5, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "detumble");
    let (st, _, _) = step_obc(&low_rate, 5.0, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "nominal");
}

#[test]
fn test_hold_for_survives_submode_switch() {
    let sm = StateMachine::new(
        "nominal.sun".into(),
        vec![
            Mode::new(
                "nominal".into(),
                vec![
                    Mode::new("sun".into(), vec![], None, None, None, ModeBindings::default())
                        .unwrap(),
                    Mode::new(
                        "downlink".into(),
                        vec![],
                        None,
                        None,
                        None,
                        ModeBindings::default(),
                    )
                    .unwrap(),
                ],
                None,
                None,
                None,
                ModeBindings::default(),
            )
            .unwrap(),
            Mode::new("safe".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
        ],
        vec![
            Transition::new(
                "nominal.sun".into(),
                "nominal.downlink".into(),
                Trigger::Telecommand(Telecommand::new("SWITCH".into(), None, None, None).unwrap()),
                0,
            )
            .unwrap(),
            Transition::new(
                "nominal.*".into(),
                "safe".into(),
                Trigger::HoldFor(
                    HoldFor::new(
                        Trigger::RateBelow(ThresholdTrigger::new(0.05, "RateBelow").unwrap()),
                        5.0,
                    )
                    .unwrap(),
                ),
                0,
            )
            .unwrap(),
        ],
        vec![(2.0, "SWITCH".to_string(), None)],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let mut gt = GoalTable::new();
    let rt = prepare_obc(
        Some(&obc),
        &BTreeMap::new(),
        Some(&mut gt),
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    let mut work = init_obc_work(&rt);
    let low_rate = make_state(
        [1.0, 0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [R_EARTH_M + 500_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[],
    );

    // The timer starts at t=0 in nominal.sun, survives the submode switch at
    // t=2.0 (same parent mode), and safe fires at exactly t=5.0.
    let (st, _, _) = step_obc(&low_rate, 0.0, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "nominal.sun");
    let (st, _, _) = step_obc(&low_rate, 2.0, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "nominal.downlink");
    let (st, _, _) = step_obc(&low_rate, 4.0, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "nominal.downlink");
    let (st, _, _) = step_obc(&low_rate, 5.0, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "safe");
}

fn leaf(name: &str) -> Mode {
    Mode::new(name.into(), vec![], None, None, None, ModeBindings::default()).unwrap()
}

fn hold_true(duration: f64) -> Trigger {
    Trigger::HoldFor(
        HoldFor::new(
            Trigger::RateBelow(ThresholdTrigger::new(0.05, "RateBelow").unwrap()),
            duration,
        )
        .unwrap(),
    )
}

/// Step the OBC every 0.5 s for `n_ticks` ticks at a low rate (so `hold_true`
/// holds) and return the leaf name at each tick.
fn run_ticks(sm: StateMachine, n_ticks: usize) -> Vec<String> {
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let mut gt = GoalTable::new();
    let rt = prepare_obc(Some(&obc), &BTreeMap::new(), Some(&mut gt), &[], &[], &[], &[])
        .unwrap();
    let mut work = init_obc_work(&rt);
    let low_rate = make_state(
        [1.0, 0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [R_EARTH_M + 500_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[],
    );
    (0..n_ticks)
        .map(|i| {
            let (st, _, _) = step_obc(&low_rate, 0.5 * i as f64, EPOCH_JD, 0.5, &rt, &mut work);
            rt.mode_names[st].clone()
        })
        .collect()
}

#[test]
fn test_hold_for_after_condition_entry_counts_from_the_entry() {
    // A condition transition enters "hold" at t=2.0; the HoldFor in "hold" is
    // credited from that tick, as After(3) would be, so "done" fires at 5.0.
    let sm = StateMachine::new(
        "wait".into(),
        vec![leaf("wait"), leaf("hold"), leaf("done")],
        vec![
            Transition::new(
                "wait".into(),
                "hold".into(),
                Trigger::MissionTimeAfter(MissionTimeAfter::new(2.0).unwrap()),
                0,
            )
            .unwrap(),
            Transition::new("hold".into(), "done".into(), hold_true(3.0), 0).unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let names = run_ticks(sm, 13);
    assert_eq!(names[3], "wait");
    assert_eq!(names[4], "hold");
    assert_eq!(names[9], "hold");
    assert_eq!(names[10], "done");
}

#[test]
fn test_leaf_hold_for_restarts_when_its_leaf_is_reentered() {
    // n.x -HoldFor(true, 3)-> n.y -After(1)-> n.x: every entry of n.x restarts
    // its own timer, so the leaves switch at 3, 4, 7, 8, 11.
    let parent = Mode::new(
        "n".into(),
        vec![leaf("x"), leaf("y")],
        Some("x".into()),
        None,
        None,
        ModeBindings::default(),
    )
    .unwrap();
    let sm = StateMachine::new(
        "n".into(),
        vec![parent],
        vec![
            Transition::new("n.x".into(), "n.y".into(), hold_true(3.0), 0).unwrap(),
            Transition::new(
                "n.y".into(),
                "n.x".into(),
                Trigger::After(After::new(1.0).unwrap()),
                0,
            )
            .unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let names = run_ticks(sm, 24);
    let switch_ticks: Vec<usize> = (1..names.len()).filter(|&i| names[i] != names[i - 1]).collect();
    assert_eq!(switch_ticks, vec![6, 8, 14, 16, 22]);
}

#[test]
fn test_mission_time_after() {
    let sm = StateMachine::new(
        "boot".into(),
        vec![
            Mode::new("boot".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("ops".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
        ],
        vec![Transition::new(
            "boot".into(),
            "ops".into(),
            Trigger::MissionTimeAfter(MissionTimeAfter::new(12.0).unwrap()),
            0,
        )
        .unwrap()],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let mut gt = GoalTable::new();
    let rt = prepare_obc(
        Some(&obc),
        &BTreeMap::new(),
        Some(&mut gt),
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    let mut work = init_obc_work(&rt);
    let y = default_state();

    let (st, _, _) = step_obc(&y, 11.5, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "boot");
    let (st, _, _) = step_obc(&y, 12.0, EPOCH_JD, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "ops");
}

#[test]
fn test_ground_station_elevation_above_and_invert() {
    let gs_goal = CoordinateGoal::new(0.0, 0.0, Some(0.0)).unwrap();
    let rot = ecef_to_gcrf_matrix_native(EPOCH_JD, EPOCH_JD, 0.0, 0.0);
    let gs_eci = rot * Vector3::new(
        gs_goal.target_ecef_m[0],
        gs_goal.target_ecef_m[1],
        gs_goal.target_ecef_m[2],
    );
    let gs_dir = gs_eci.normalize();
    let overhead = [
        (R_EARTH_M + 500_000.0) * gs_dir[0],
        (R_EARTH_M + 500_000.0) * gs_dir[1],
        (R_EARTH_M + 500_000.0) * gs_dir[2],
    ];
    let opposite = [-overhead[0], -overhead[1], -overhead[2]];

    let gs_cond = GroundStationElevationAbove::new(0.0, 0.0, 0.0, 10.0, false).unwrap();
    let sm = StateMachine::new(
        "wait".into(),
        vec![
            Mode::new("wait".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("pass".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
        ],
        vec![
            Transition::new(
                "wait".into(),
                "pass".into(),
                Trigger::GroundStationElevationAbove(gs_cond),
                0,
            )
            .unwrap(),
            Transition::new(
                "pass".into(),
                "wait".into(),
                Trigger::GroundStationElevationAbove(gs_cond.inverted()),
                0,
            )
            .unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let mut gt = GoalTable::new();
    let rt = prepare_obc(
        Some(&obc),
        &BTreeMap::new(),
        Some(&mut gt),
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    let mut work = init_obc_work(&rt);

    let y_opp = make_state([1.0, 0.0, 0.0, 0.0], [0.0; 3], opposite, [0.0, 7_612.6, 0.0], &[]);
    let y_ovh = make_state([1.0, 0.0, 0.0, 0.0], [0.0; 3], overhead, [0.0, 7_612.6, 0.0], &[]);

    let (st, _, _) = step_obc(&y_opp, 0.0, EPOCH_JD, 1.0, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "wait");
    let (st, _, _) = step_obc(&y_ovh, 1.0, EPOCH_JD, 1.0, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "pass");
    let (st, _, _) = step_obc(&y_opp, 2.0, EPOCH_JD, 1.0, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "wait");
}

#[test]
fn test_sun_angle_below_and_above() {
    let sm = StateMachine::new(
        "acquire".into(),
        vec![
            Mode::new("acquire".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("sun_locked".into(), vec![], None, None, None, ModeBindings::default())
                .unwrap(),
            Mode::new("lost_sun".into(), vec![], None, None, None, ModeBindings::default())
                .unwrap(),
        ],
        vec![
            Transition::new(
                "acquire".into(),
                "sun_locked".into(),
                Trigger::SunAngleBelow(SunAngleBelow::new([0.0, 0.0, 1.0], 15.0).unwrap()),
                0,
            )
            .unwrap(),
            Transition::new(
                "sun_locked".into(),
                "lost_sun".into(),
                Trigger::SunAngleAbove(SunAngleAbove::new([0.0, 0.0, 1.0], 45.0).unwrap()),
                0,
            )
            .unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let mut gt = GoalTable::new();
    let rt = prepare_obc(
        Some(&obc),
        &BTreeMap::new(),
        Some(&mut gt),
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    let mut work = init_obc_work(&rt);

    let y_aligned = default_state();
    let (st, _, _, _, _) = step_obc_core(
        &y_aligned,
        0.0,
        EPOCH_JD,
        1.0,
        &rt,
        &mut work,
        f64::NAN,
        f64::NAN,
        false,
        f64::NAN,
        [0.0, 0.0, 1.5e11],
        true,
    );
    assert_eq!(rt.mode_names[st], "sun_locked");

    let s = 0.5_f64.sqrt();
    let y_rot90 = make_state(
        [s, s, 0.0, 0.0],
        [0.0; 3],
        [R_EARTH_M + 500_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[],
    );
    let (st, _, _, _, _) = step_obc_core(
        &y_rot90,
        1.0,
        EPOCH_JD,
        1.0,
        &rt,
        &mut work,
        f64::NAN,
        f64::NAN,
        false,
        f64::NAN,
        [0.0, 0.0, 1.5e11],
        true,
    );
    assert_eq!(rt.mode_names[st], "lost_sun");
}

#[test]
fn test_altitude_below_and_above() {
    let sm = StateMachine::new(
        "cruise".into(),
        vec![
            Mode::new("cruise".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("perigee".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("apogee".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
        ],
        vec![
            Transition::new(
                "cruise".into(),
                "perigee".into(),
                Trigger::AltitudeBelow(ThresholdTrigger::new(400_000.0, "AltitudeBelow").unwrap()),
                0,
            )
            .unwrap(),
            Transition::new(
                "perigee".into(),
                "apogee".into(),
                Trigger::AltitudeAbove(ThresholdTrigger::new(600_000.0, "AltitudeAbove").unwrap()),
                0,
            )
            .unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let mut gt = GoalTable::new();
    let rt = prepare_obc(
        Some(&obc),
        &BTreeMap::new(),
        Some(&mut gt),
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    let mut work = init_obc_work(&rt);

    let y_low = make_state(
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        [R_EARTH_M + 350_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[],
    );
    let y_high = make_state(
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        [R_EARTH_M + 650_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[],
    );

    let (st, _, _) = step_obc(&y_low, 0.0, EPOCH_JD, 1.0, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "perigee");
    let (st, _, _) = step_obc(&y_high, 1.0, EPOCH_JD, 1.0, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "apogee");
}

#[test]
fn test_wheel_saturation_below_and_above() {
    let sm = StateMachine::new(
        "nominal".into(),
        vec![
            Mode::new("nominal".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("desat".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
        ],
        vec![
            Transition::new(
                "nominal".into(),
                "desat".into(),
                Trigger::WheelSaturationAbove(
                    ThresholdTrigger::new(0.8, "WheelSaturationAbove").unwrap(),
                ),
                0,
            )
            .unwrap(),
            Transition::new(
                "desat".into(),
                "nominal".into(),
                Trigger::WheelSaturationBelow(
                    ThresholdTrigger::new(0.3, "WheelSaturationBelow").unwrap(),
                ),
                0,
            )
            .unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let mut gt = GoalTable::new();
    let rt = prepare_obc_with_rw_limits(
        Some(&obc),
        &BTreeMap::new(),
        Some(&mut gt),
        &[],
        &[],
        &[],
        &[],
        &[0.10, 0.10],
    )
    .unwrap();
    let mut work = init_obc_work(&rt);

    let y_hi = make_state(
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        [R_EARTH_M + 500_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[0.09, 0.0],
    );
    let y_lo = make_state(
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        [R_EARTH_M + 500_000.0, 0.0, 0.0],
        [0.0, 7_612.6, 0.0],
        &[0.02, -0.02],
    );

    let (st, _, _) = step_obc(&y_hi, 0.0, EPOCH_JD, 1.0, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "desat");
    let (st, _, _) = step_obc(&y_lo, 1.0, EPOCH_JD, 1.0, &rt, &mut work);
    assert_eq!(rt.mode_names[st], "nominal");
}

#[test]
fn test_rate_error_and_estimator_valid() {
    let sm = StateMachine::new(
        "slew".into(),
        vec![
            Mode::new("slew".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("settled".into(), vec![], None, None, None, ModeBindings::default()).unwrap(),
            Mode::new("fallback".into(), vec![], None, None, None, ModeBindings::default())
                .unwrap(),
        ],
        vec![
            Transition::new(
                "slew".into(),
                "settled".into(),
                Trigger::And(
                    And::new(vec![
                        Trigger::RateErrorBelow(
                            ThresholdTrigger::new(0.01, "RateErrorBelow").unwrap(),
                        ),
                        Trigger::EstimatorValid(EstimatorValid::new(false)),
                    ])
                    .unwrap(),
                ),
                0,
            )
            .unwrap(),
            Transition::new(
                "settled".into(),
                "fallback".into(),
                Trigger::Or(
                    Or::new(vec![
                        Trigger::RateErrorAbove(
                            ThresholdTrigger::new(0.05, "RateErrorAbove").unwrap(),
                        ),
                        Trigger::EstimatorValid(EstimatorValid::new(true)),
                    ])
                    .unwrap(),
                ),
                0,
            )
            .unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let mut gt = GoalTable::new();
    let rt = prepare_obc(
        Some(&obc),
        &BTreeMap::new(),
        Some(&mut gt),
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    let mut work = init_obc_work(&rt);
    let y = default_state();

    let (st, _, _, _, _) = step_obc_core(
        &y,
        0.0,
        EPOCH_JD,
        1.0,
        &rt,
        &mut work,
        f64::NAN,
        f64::NAN,
        false,
        0.001,
        [f64::NAN; 3],
        false,
    );
    assert_eq!(rt.mode_names[st], "slew");

    let (st, _, _, _, _) = step_obc_core(
        &y,
        1.0,
        EPOCH_JD,
        1.0,
        &rt,
        &mut work,
        f64::NAN,
        f64::NAN,
        false,
        0.005,
        [f64::NAN; 3],
        true,
    );
    assert_eq!(rt.mode_names[st], "settled");

    let (st, _, _, _, _) = step_obc_core(
        &y,
        2.0,
        EPOCH_JD,
        1.0,
        &rt,
        &mut work,
        f64::NAN,
        f64::NAN,
        false,
        0.005,
        [f64::NAN; 3],
        false,
    );
    assert_eq!(rt.mode_names[st], "fallback");
}

#[test]
fn test_new_fdir_monitors() {
    let make_obc = || {
        let sm = StateMachine::new(
            "nominal".into(),
            vec![
                Mode::new("nominal".into(), vec![], None, None, None, ModeBindings::default())
                    .unwrap(),
                Mode::new("safe_mode".into(), vec![], None, None, None, ModeBindings::default())
                    .unwrap(),
                Mode::new("cov_safe".into(), vec![], None, None, None, ModeBindings::default())
                    .unwrap(),
            ],
            vec![Transition::new(
                "nominal".into(),
                "cov_safe".into(),
                Trigger::FDIRTriggered(FDIRTriggered {
                    monitor: Some("covariance".into()),
                }),
                0,
            )
            .unwrap()],
            vec![],
        )
        .unwrap();
        let fdir = FDIR::from_specs(
            vec![
                FdirMonitorSpec::WheelSaturation(
                    WheelSaturationMonitor::new(0.85, None, None).unwrap(),
                ),
                FdirMonitorSpec::ACE(ACEMonitor::new(0.1, None, None).unwrap()),
                FdirMonitorSpec::Covariance(CovarianceMonitor::new(1.0, None, None).unwrap()),
            ],
            Some("safe_mode".into()),
        )
        .unwrap();
        OBCSubsystem::new(Some(sm), Some(fdir), 1, vec![]).unwrap()
    };

    // 1. Wheel saturation monitor
    {
        let obc = make_obc();
        let mut gt = GoalTable::new();
        let rt = prepare_obc_with_rw_limits(
            Some(&obc),
            &BTreeMap::new(),
            Some(&mut gt),
            &[],
            &[],
            &[],
            &[],
            &[0.10, 0.10],
        )
        .unwrap();
        let mut work = init_obc_work(&rt);
        let y = make_state(
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            [R_EARTH_M + 500_000.0, 0.0, 0.0],
            [0.0, 7_612.6, 0.0],
            &[0.09, 0.0],
        );
        let (st, _, _, _, _) = step_obc_core(
            &y,
            0.0,
            EPOCH_JD,
            1.0,
            &rt,
            &mut work,
            f64::NAN,
            f64::NAN,
            false,
            f64::NAN,
            [f64::NAN; 3],
            true,
        );
        assert_eq!(rt.mode_names[st], "safe_mode");
    }

    // 2. ACE monitor
    {
        let obc = make_obc();
        let mut gt = GoalTable::new();
        let rt = prepare_obc(
            Some(&obc),
            &BTreeMap::new(),
            Some(&mut gt),
            &[],
            &[],
            &[],
            &[],
        )
        .unwrap();
        let mut work = init_obc_work(&rt);
        let y = default_state();
        let (st, _, _, _, _) = step_obc_core(
            &y,
            0.0,
            EPOCH_JD,
            1.0,
            &rt,
            &mut work,
            0.2,
            f64::NAN,
            false,
            f64::NAN,
            [f64::NAN; 3],
            true,
        );
        assert_eq!(rt.mode_names[st], "safe_mode");
    }

    // 3. Covariance monitor -> custom FDIRTriggered target
    {
        let obc = make_obc();
        let mut gt = GoalTable::new();
        let rt = prepare_obc(
            Some(&obc),
            &BTreeMap::new(),
            Some(&mut gt),
            &[],
            &[],
            &[],
            &[],
        )
        .unwrap();
        let mut work = init_obc_work(&rt);
        let y = default_state();
        let (st, _, _, _, _) = step_obc_core(
            &y,
            0.0,
            EPOCH_JD,
            1.0,
            &rt,
            &mut work,
            f64::NAN,
            2.5,
            false,
            f64::NAN,
            [f64::NAN; 3],
            true,
        );
        assert_eq!(rt.mode_names[st], "cov_safe");
    }
}

#[test]
fn test_ace_monitor_debounce_and_scope() {
    // Debounce: 5 s of continuous exceedance trips; a dip restarts the window.
    {
        let sm = StateMachine::new(
            "nominal".into(),
            vec![
                Mode::new(
                    "nominal".into(),
                    vec![],
                    None,
                    None,
                    None,
                    ModeBindings::default(),
                )
                .unwrap(),
                Mode::new(
                    "safe_mode".into(),
                    vec![],
                    None,
                    None,
                    None,
                    ModeBindings::default(),
                )
                .unwrap(),
            ],
            vec![Transition::new(
                "nominal".into(),
                "safe_mode".into(),
                Trigger::FDIRTriggered(FDIRTriggered { monitor: None }),
                0,
            )
            .unwrap()],
            vec![],
        )
        .unwrap();
        let fdir = FDIR::from_specs(
            vec![FdirMonitorSpec::ACE(
                ACEMonitor::with_scope(0.1, None, None, 5.0, None).unwrap(),
            )],
            Some("safe_mode".into()),
        )
        .unwrap();
        let obc = OBCSubsystem::new(Some(sm), Some(fdir), 1, vec![]).unwrap();
        let mut gt = GoalTable::new();
        let rt = prepare_obc(
            Some(&obc),
            &BTreeMap::new(),
            Some(&mut gt),
            &[],
            &[],
            &[],
            &[],
        )
        .unwrap();
        let mut work = init_obc_work(&rt);
        let y = default_state();

        // First exceedance starts the debounce timer; 3 s later still below 5 s.
        let (st, _, _, _, _) = step_obc_core(
            &y, 0.0, EPOCH_JD, 1.0, &rt, &mut work, 0.2, f64::NAN, false,
            f64::NAN, [f64::NAN; 3], true,
        );
        assert_eq!(rt.mode_names[st], "nominal");
        let (st, _, _, _, _) = step_obc_core(
            &y, 3.0, EPOCH_JD, 1.0, &rt, &mut work, 0.2, f64::NAN, false,
            f64::NAN, [f64::NAN; 3], true,
        );
        assert_eq!(rt.mode_names[st], "nominal");
        // A dip below the limit resets the timer, so the 5 s window restarts.
        let (st, _, _, _, _) = step_obc_core(
            &y, 3.5, EPOCH_JD, 1.0, &rt, &mut work, 0.05, f64::NAN, false,
            f64::NAN, [f64::NAN; 3], true,
        );
        assert_eq!(rt.mode_names[st], "nominal");
        let (st, _, _, _, _) = step_obc_core(
            &y, 4.0, EPOCH_JD, 1.0, &rt, &mut work, 0.2, f64::NAN, false,
            f64::NAN, [f64::NAN; 3], true,
        );
        assert_eq!(rt.mode_names[st], "nominal");
        let (st, _, _, _, _) = step_obc_core(
            &y, 8.0, EPOCH_JD, 1.0, &rt, &mut work, 0.2, f64::NAN, false,
            f64::NAN, [f64::NAN; 3], true,
        );
        assert_eq!(rt.mode_names[st], "nominal");
        // 5 s of continuous exceedance (t=4 .. t=9) trips the monitor.
        let (st, _, _, _, _) = step_obc_core(
            &y, 9.0, EPOCH_JD, 1.0, &rt, &mut work, 0.2, f64::NAN, false,
            f64::NAN, [f64::NAN; 3], true,
        );
        assert_eq!(rt.mode_names[st], "safe_mode");
    }

    // Scope: inert while the satellite is slewing, active once pointing.
    {
        let make_sm = |initial: &str| {
            StateMachine::new(
                initial.into(),
                vec![
                    Mode::new(
                        "slew".into(),
                        vec![],
                        None,
                        None,
                        None,
                        ModeBindings::default(),
                    )
                    .unwrap(),
                    Mode::new(
                        "point".into(),
                        vec![],
                        None,
                        None,
                        None,
                        ModeBindings::default(),
                    )
                    .unwrap(),
                    Mode::new(
                        "safe_mode".into(),
                        vec![],
                        None,
                        None,
                        None,
                        ModeBindings::default(),
                    )
                    .unwrap(),
                ],
                vec![Transition::new(
                    initial.into(),
                    "safe_mode".into(),
                    Trigger::FDIRTriggered(FDIRTriggered { monitor: None }),
                    0,
                )
                .unwrap()],
                vec![],
            )
            .unwrap()
        };
        let fdir = FDIR::from_specs(
            vec![FdirMonitorSpec::ACE(
                ACEMonitor::with_scope(
                    0.1,
                    None,
                    None,
                    0.0,
                    Some(vec!["point".to_string()]),
                )
                .unwrap(),
            )],
            Some("safe_mode".into()),
        )
        .unwrap();
        let y = default_state();

        let obc = OBCSubsystem::new(Some(make_sm("slew")), Some(fdir.clone()), 1, vec![])
            .unwrap();
        let mut gt = GoalTable::new();
        let rt = prepare_obc(
            Some(&obc),
            &BTreeMap::new(),
            Some(&mut gt),
            &[],
            &[],
            &[],
            &[],
        )
        .unwrap();
        let mut work = init_obc_work(&rt);
        let (st, _, _, _, _) = step_obc_core(
            &y, 0.0, EPOCH_JD, 1.0, &rt, &mut work, 0.2, f64::NAN, false,
            f64::NAN, [f64::NAN; 3], true,
        );
        assert_eq!(rt.mode_names[st], "slew");

        let obc = OBCSubsystem::new(
            Some(make_sm("point")),
            Some(fdir),
            1,
            vec![],
        )
        .unwrap();
        let mut gt = GoalTable::new();
        let rt = prepare_obc(
            Some(&obc),
            &BTreeMap::new(),
            Some(&mut gt),
            &[],
            &[],
            &[],
            &[],
        )
        .unwrap();
        let mut work = init_obc_work(&rt);
        let (st, _, _, _, _) = step_obc_core(
            &y, 0.0, EPOCH_JD, 1.0, &rt, &mut work, 0.2, f64::NAN, false,
            f64::NAN, [f64::NAN; 3], true,
        );
        assert_eq!(rt.mode_names[st], "safe_mode");
    }

    // A parent-mode scope also covers its submodes.
    {
        let sm = StateMachine::new(
            "nominal.acquire".into(),
            vec![
                Mode::new(
                    "nominal".into(),
                    vec![
                        Mode::new(
                            "acquire".into(),
                            vec![],
                            None,
                            None,
                            None,
                            ModeBindings::default(),
                        )
                        .unwrap(),
                        Mode::new(
                            "scan".into(),
                            vec![],
                            None,
                            None,
                            None,
                            ModeBindings::default(),
                        )
                        .unwrap(),
                    ],
                    None,
                    None,
                    None,
                    ModeBindings::default(),
                )
                .unwrap(),
                Mode::new(
                    "safe_mode".into(),
                    vec![],
                    None,
                    None,
                    None,
                    ModeBindings::default(),
                )
                .unwrap(),
            ],
            vec![Transition::new(
                "nominal.*".into(),
                "safe_mode".into(),
                Trigger::FDIRTriggered(FDIRTriggered { monitor: None }),
                0,
            )
            .unwrap()],
            vec![],
        )
        .unwrap();
        let fdir = FDIR::from_specs(
            vec![FdirMonitorSpec::ACE(
                ACEMonitor::with_scope(
                    0.1,
                    None,
                    None,
                    0.0,
                    Some(vec!["nominal".to_string()]),
                )
                .unwrap(),
            )],
            Some("safe_mode".into()),
        )
        .unwrap();
        let obc = OBCSubsystem::new(Some(sm), Some(fdir), 1, vec![]).unwrap();
        let mut gt = GoalTable::new();
        let rt = prepare_obc(
            Some(&obc),
            &BTreeMap::new(),
            Some(&mut gt),
            &[],
            &[],
            &[],
            &[],
        )
        .unwrap();
        let mut work = init_obc_work(&rt);
        let y = default_state();
        let (st, _, _, _, _) = step_obc_core(
            &y, 0.0, EPOCH_JD, 1.0, &rt, &mut work, 0.2, f64::NAN, false,
            f64::NAN, [f64::NAN; 3], true,
        );
        assert_eq!(rt.mode_names[st], "safe_mode");
    }

    // Validation: negative duration and empty modes are rejected.
    assert!(ACEMonitor::with_scope(0.1, None, None, -1.0, None).is_err());
    assert!(
        ACEMonitor::with_scope(0.1, None, None, 0.0, Some(vec![])).is_err()
    );
}

#[test]
fn estimator_failed_and_its_negation_do_not_depend_on_estimator_valid() {
    use crate::{runtime::ESTIMATOR_FAILED_SLOT, EstimatorFailed};
    let mode = |name: &str| {
        Mode::new(
            name.into(),
            vec![],
            None,
            None,
            None,
            ModeBindings::default(),
        )
        .unwrap()
    };
    let failed = EstimatorFailed::new(false);
    let sm = StateMachine::new(
        "waiting".into(),
        vec![mode("waiting"), mode("safe")],
        vec![
            Transition::new(
                "waiting".into(),
                "safe".into(),
                Trigger::EstimatorFailed(failed),
                0,
            )
            .unwrap(),
            Transition::new(
                "safe".into(),
                "waiting".into(),
                Trigger::EstimatorFailed(failed.inverted()),
                0,
            )
            .unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let rt = prepare_obc(
        Some(&obc),
        &BTreeMap::new(),
        Some(&mut GoalTable::new()),
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    let mut work = init_obc_work(&rt);
    for (i, flag) in [0.0, 1.0, 1.0, 0.0].into_iter().enumerate() {
        work[ESTIMATOR_FAILED_SLOT] = flag;
        let (st, _, _, _, _) = step_obc_core(
            &default_state(),
            i as f64,
            EPOCH_JD,
            1.0,
            &rt,
            &mut work,
            f64::NAN,
            f64::NAN,
            false,
            f64::NAN,
            [f64::NAN; 3],
            false,
        );
        assert_eq!(
            rt.mode_names[st],
            if flag > 0.0 { "safe" } else { "waiting" }
        );
    }
}
