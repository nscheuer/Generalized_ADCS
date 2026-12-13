use std::collections::BTreeMap;
use std::sync::Arc;

use adcs_subsystem::goals::{NadirGoal, QuaternionGoal};
use frames_native::ecef_to_gcrf_matrix_native;
use nalgebra::Vector3;

use crate::fdir::{AngularRateMonitor, FDIR};
use crate::obc_subsystem::OBCSubsystem;
use crate::runtime::{init_obc_work, prepare_obc, step_obc, GoalTable};
use crate::state_machine::{
    ADCSBinding, After, Completion, FDIRTriggered, InFOV, Mode, ModeBindings, StateMachine,
    Telecommand, Transition, Trigger,
};

fn make_state_vec(rates: [f64; 3], pos: [f64; 3], vel: [f64; 3]) -> [f64; 13] {
    [
        1.0, 0.0, 0.0, 0.0, rates[0], rates[1], rates[2], pos[0], pos[1], pos[2], vel[0], vel[1],
        vel[2],
    ]
}

#[test]
fn test_obc_telecommand_same_step_preserves_adcs_binding_and_goal() {
    let mut gt = GoalTable::new();
    let mut adcs_modes = BTreeMap::new();
    adcs_modes.insert("detumble".to_string(), 0);
    adcs_modes.insert("nominal".to_string(), 1);

    let q_override = Arc::new(QuaternionGoal::new([0.0, 1.0, 0.0, 0.0], None).unwrap());
    let sm = StateMachine::new(
        "boot".to_string(),
        vec![
            Mode::new(
                "boot".to_string(),
                vec![],
                None,
                None,
                None,
                ModeBindings {
                    adcs: Some(ADCSBinding::ModeName("detumble".to_string())),
                    ..Default::default()
                },
            )
            .unwrap(),
            Mode::new(
                "nominal".to_string(),
                vec![],
                None,
                None,
                None,
                ModeBindings {
                    adcs: Some(ADCSBinding::ModeAndGoal(
                        "nominal".to_string(),
                        Arc::new(NadirGoal::new()),
                    )),
                    ..Default::default()
                },
            )
            .unwrap(),
            Mode::new("logging".to_string(), vec![], None, None, None, ModeBindings::default())
                .unwrap(),
        ],
        vec![
            Transition::new(
                "boot".to_string(),
                "nominal".to_string(),
                Trigger::Telecommand(
                    Telecommand::new("GO_NOMINAL".to_string(), Some(q_override), None, None)
                        .unwrap(),
                ),
                0,
            )
            .unwrap(),
            Transition::new(
                "nominal".to_string(),
                "logging".to_string(),
                Trigger::Telecommand(
                    Telecommand::new("START_LOG".to_string(), None, None, None).unwrap(),
                ),
                0,
            )
            .unwrap(),
        ],
        vec![
            (1.0, "GO_NOMINAL".to_string(), None),
            (1.0, "START_LOG".to_string(), None),
        ],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let rt = prepare_obc(Some(&obc), &adcs_modes, Some(&mut gt), &[], &[], &[], &[]).unwrap();
    let mut work = init_obc_work(&rt);
    let y = make_state_vec([0.0; 3], [6_878_137.0, 0.0, 0.0], [0.0, 7_612.6, 0.0]);

    let (state, cm, cg) = step_obc(&y, 1.0, 2_461_000.5, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[state], "logging");
    assert_eq!(cm, 1);
    assert!(cg > 0);
}

#[test]
fn test_obc_after_and_completion_transitions() {
    let mut gt = GoalTable::new();
    let mut adcs_modes = BTreeMap::new();
    adcs_modes.insert("idle".to_string(), 0);

    let sm = StateMachine::new(
        "warmup".to_string(),
        vec![
            Mode::new("warmup".to_string(), vec![], None, None, None, ModeBindings::default())
                .unwrap(),
            Mode::new("work".to_string(), vec![], None, Some(3.0), None, ModeBindings::default())
                .unwrap(),
            Mode::new("done".to_string(), vec![], None, None, None, ModeBindings::default())
                .unwrap(),
        ],
        vec![
            Transition::new(
                "warmup".to_string(),
                "work".to_string(),
                Trigger::After(After::new(2.0).unwrap()),
                0,
            )
            .unwrap(),
            Transition::new(
                "work".to_string(),
                "done".to_string(),
                Trigger::Completion(Completion),
                0,
            )
            .unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let rt = prepare_obc(Some(&obc), &adcs_modes, Some(&mut gt), &[], &[], &[], &[]).unwrap();
    let mut work = init_obc_work(&rt);
    let y = make_state_vec([0.0; 3], [6_878_137.0, 0.0, 0.0], [0.0, 7_612.6, 0.0]);

    let (s0, _, _) = step_obc(&y, 0.0, 2_461_000.5, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[s0], "warmup");
    let (s1, _, _) = step_obc(&y, 2.0, 2_461_000.5, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[s1], "work");
    let (s2, _, _) = step_obc(&y, 4.9, 2_461_000.5, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[s2], "work");
    let (s3, _, _) = step_obc(&y, 5.0, 2_461_000.5, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[s3], "done");
}

#[test]
fn test_obc_infov_entry_and_exit() {
    let jd = 2_461_000.5;
    let r_eci = Vector3::new(6_878_137.0, 0.0, 0.0);
    let r_ecef = ecef_to_gcrf_matrix_native(jd, jd, 0.0, 0.0).transpose() * r_eci;
    let subsat_lon = r_ecef[1].atan2(r_ecef[0]).to_degrees();
    let swath = InFOV::new(0.0, subsat_lon, 0.0, 15.0, false, None).unwrap();
    let swath_exit = swath.inverted();

    let mut gt = GoalTable::new();
    let mut adcs_modes = BTreeMap::new();
    adcs_modes.insert("idle".to_string(), 0);
    let sm = StateMachine::new(
        "idle".to_string(),
        vec![
            Mode::new("idle".to_string(), vec![], None, None, None, ModeBindings::default())
                .unwrap(),
            Mode::new("payload".to_string(), vec![], None, None, None, ModeBindings::default())
                .unwrap(),
        ],
        vec![
            Transition::new("idle".to_string(), "payload".to_string(), Trigger::InFOV(swath), 0)
                .unwrap(),
            Transition::new(
                "payload".to_string(),
                "idle".to_string(),
                Trigger::InFOV(swath_exit),
                0,
            )
            .unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let rt = prepare_obc(Some(&obc), &adcs_modes, Some(&mut gt), &[], &[], &[], &[]).unwrap();
    let mut work = init_obc_work(&rt);

    let y_over = make_state_vec([0.0; 3], [6_878_137.0, 0.0, 0.0], [0.0, 7_612.6, 0.0]);
    let (s_in, _, cg) = step_obc(&y_over, 0.0, jd, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[s_in], "payload");
    assert!(gt.names[cg as usize].contains("CoordinateGoal"));

    let y_far = make_state_vec([0.0; 3], [-6_878_137.0, 0.0, 0.0], [0.0, 7_612.6, 0.0]);
    let (s_out, _, _) = step_obc(&y_far, 1.0, jd, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[s_out], "idle");
}

#[test]
fn test_obc_fdir_triggered_custom_target_and_unlatch() {
    let mut gt = GoalTable::new();
    let mut adcs_modes = BTreeMap::new();
    adcs_modes.insert("nominal".to_string(), 0);
    adcs_modes.insert("safe".to_string(), 1);

    let sm = StateMachine::new(
        "nominal".to_string(),
        vec![
            Mode::new(
                "nominal".to_string(),
                vec![],
                None,
                None,
                None,
                ModeBindings {
                    adcs: Some(ADCSBinding::ModeName("nominal".to_string())),
                    ..Default::default()
                },
            )
            .unwrap(),
            Mode::new(
                "alt_safe".to_string(),
                vec![],
                None,
                None,
                None,
                ModeBindings {
                    adcs: Some(ADCSBinding::ModeName("safe".to_string())),
                    ..Default::default()
                },
            )
            .unwrap(),
            Mode::new(
                "safe_mode".to_string(),
                vec![],
                None,
                None,
                None,
                ModeBindings {
                    adcs: Some(ADCSBinding::ModeName("safe".to_string())),
                    ..Default::default()
                },
            )
            .unwrap(),
        ],
        vec![
            Transition::new(
                "nominal".to_string(),
                "alt_safe".to_string(),
                Trigger::FDIRTriggered(FDIRTriggered {
                    monitor: Some("rate_mon".to_string()),
                }),
                0,
            )
            .unwrap(),
            Transition::new(
                "alt_safe".to_string(),
                "nominal".to_string(),
                Trigger::After(After::new(2.0).unwrap()),
                0,
            )
            .unwrap(),
        ],
        vec![],
    )
    .unwrap();
    let fdir = FDIR::new(
        vec![AngularRateMonitor::new(0.05, Some("rate_mon".to_string()), None).unwrap()],
        None,
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), Some(fdir), 1, vec![]).unwrap();
    let rt = prepare_obc(Some(&obc), &adcs_modes, Some(&mut gt), &[], &[], &[], &[]).unwrap();
    let mut work = init_obc_work(&rt);

    let y_fast = make_state_vec([0.1, 0.0, 0.0], [6_878_137.0, 0.0, 0.0], [0.0, 7_612.6, 0.0]);
    let (s1, cm1, _) = step_obc(&y_fast, 0.0, 2_461_000.5, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[s1], "alt_safe");
    assert_eq!(cm1, 1);
    assert_eq!(work[3], 1.0);

    let y_calm = make_state_vec([0.0; 3], [6_878_137.0, 0.0, 0.0], [0.0, 7_612.6, 0.0]);
    let (s2, cm2, _) = step_obc(&y_calm, 2.0, 2_461_000.5, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[s2], "nominal");
    assert_eq!(cm2, 0);
    assert_eq!(work[3], 0.0);

    let (s3, _, _) = step_obc(&y_fast, 2.5, 2_461_000.5, 0.5, &rt, &mut work);
    assert_eq!(rt.mode_names[s3], "alt_safe");
    assert_eq!(work[3], 1.0);
}

#[test]
fn test_obc_fdir_triggered_unknown_monitor_raises() {
    let sm = StateMachine::new(
        "nominal".to_string(),
        vec![
            Mode::new("nominal".to_string(), vec![], None, None, None, ModeBindings::default())
                .unwrap(),
            Mode::new("safe_mode".to_string(), vec![], None, None, None, ModeBindings::default())
                .unwrap(),
        ],
        vec![Transition::new(
            "nominal".to_string(),
            "safe_mode".to_string(),
            Trigger::FDIRTriggered(FDIRTriggered {
                monitor: Some("missing".to_string()),
            }),
            0,
        )
        .unwrap()],
        vec![],
    )
    .unwrap();
    let fdir = FDIR::new(
        vec![AngularRateMonitor::new(0.05, Some("rate_mon".to_string()), None).unwrap()],
        None,
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), Some(fdir), 1, vec![]).unwrap();
    assert!(prepare_obc(Some(&obc), &BTreeMap::new(), None, &[], &[], &[], &[]).is_err());
}

#[test]
fn earth_rotation_rate_is_the_nominal_value() {
    // WGS 84 / GRS80 defining value (NIMA TR8350.2 Table 3.1), one constant
    // for the OBC conditions and the FMC goal.
    assert_eq!(frames_native::EARTH_ROTATION_RATE_RAD_S, 7.292115e-5);
    assert_eq!(crate::runtime::OMEGA_EARTH, 7.292115e-5);
}

fn empty_mode(name: &str) -> Mode {
    Mode::new(
        name.to_string(),
        vec![],
        None,
        None,
        None,
        ModeBindings::default(),
    )
    .unwrap()
}

#[test]
fn test_angular_rate_threshold() {
    let sm = StateMachine::new(
        "nominal".into(),
        vec![empty_mode("nominal"), empty_mode("safe_mode")],
        vec![],
        vec![],
    )
    .unwrap();
    let monitor = AngularRateMonitor::new(0.125, Some("rate_mon".into()), None).unwrap();
    let fdir = FDIR::new(vec![monitor], None).unwrap();
    let obc = OBCSubsystem::new(Some(sm), Some(fdir), 1, vec![]).unwrap();
    let rt = prepare_obc(Some(&obc), &BTreeMap::new(), None, &[], &[], &[], &[]).unwrap();
    let above = f64::from_bits(0.125_f64.to_bits() + 1);
    for (rates, expected) in [
        ([0.0, 0.0, 0.125], "nominal"),
        ([0.0, 0.0, -above], "safe_mode"),
        ([0.08, -0.08, 0.08], "safe_mode"),
        ([-0.08, 0.08, 0.0], "nominal"),
    ] {
        let y = make_state_vec(rates, [7e6, 0.0, 0.0], [0.0, 7500.0, 0.0]);
        let (mode, _, _) = step_obc(&y, 0.0, 2451545.0, 0.5, &rt, &mut init_obc_work(&rt));
        assert_eq!(rt.mode_names[mode], expected);
    }
}

#[test]
fn test_combined_dispatch_guard() {
    use crate::runtime::step_obc_core;
    use crate::state_machine::{And, InEclipse, Not, Or, ThresholdTrigger};
    let quality = Trigger::Or(
        Or::new(vec![
            Trigger::ACEBelow(ThresholdTrigger::new(0.02, "ACEBelow").unwrap()),
            Trigger::CovarianceBelow(ThresholdTrigger::new(0.2, "CovarianceBelow").unwrap()),
        ])
        .unwrap(),
    );
    let ready = Trigger::And(
        And::new(vec![
            Trigger::After(After::new(2.0).unwrap()),
            Trigger::RateBelow(ThresholdTrigger::new(0.1, "RateBelow").unwrap()),
            Trigger::WheelBelow(ThresholdTrigger::new(0.05, "WheelBelow").unwrap()),
            quality,
            Trigger::Not(Not::new(Trigger::InEclipse(InEclipse::new(false))).unwrap()),
        ])
        .unwrap(),
    );
    let transition = Transition::new("wait".into(), "observe".into(), ready, 0).unwrap();
    let sm = StateMachine::new(
        "wait".into(),
        vec![empty_mode("wait"), empty_mode("observe")],
        vec![transition],
        vec![],
    )
    .unwrap();
    let obc = OBCSubsystem::new(Some(sm), None, 1, vec![]).unwrap();
    let rt = prepare_obc(Some(&obc), &BTreeMap::new(), None, &[], &[], &[], &[]).unwrap();
    let missing = f64::NAN;
    let allow = |time, spin, momentum: Option<f64>, ace, trace, eclipse| {
        let mut y = make_state_vec([0.0, 0.0, spin], [7e6, 0.0, 0.0], [0.0, 7500.0, 0.0]).to_vec();
        if let Some(h) = momentum {
            y.push(-h);
        }
        let (mode, ..) = step_obc_core(
            &y,
            time,
            2451545.0,
            0.1,
            &rt,
            &mut init_obc_work(&rt),
            ace,
            trace,
            eclipse,
            f64::NAN,
            [0.0, 0.0, 1.5e11],
            true,
        );
        rt.mode_names[mode] == "observe"
    };
    let nominal = Some(0.04);
    assert!(allow(2.0, 0.05, nominal, 0.01, 0.1, false));
    assert!(!allow(1.9, 0.05, nominal, 0.01, 0.1, false));
    assert!(!allow(2.0, 0.10, nominal, 0.01, 0.1, false));
    assert!(!allow(2.0, 0.05, Some(0.05), 0.01, 0.1, false));
    assert!(allow(2.0, 0.05, Some(0.0), 0.01, 0.1, false));
    assert!(!allow(2.0, 0.05, None, 0.01, 0.1, false));
    assert!(!allow(2.0, 0.05, nominal, 0.01, 0.1, true));
    assert!(!allow(2.0, 0.05, nominal, 0.02, 0.2, false));
    assert!(!allow(2.0, 0.05, nominal, missing, missing, false));
    assert!(allow(2.0, 0.05, nominal, missing, 0.1, false));
    assert!(allow(2.0, 0.05, nominal, 0.01, missing, false));
}
