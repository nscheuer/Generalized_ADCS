//! Timed OBC transitions: one clock per After / Completion / Mode.duration.
//!
//! The runtime is stepped by hand every 0.5 s from t = 0. The expected switch
//! times are worked out from the scenario, not taken from a run.

use std::collections::BTreeMap;

use crate::obc_subsystem::OBCSubsystem;
use crate::runtime::{init_obc_work, prepare_obc, step_obc, GoalTable, OBCRuntime};
use crate::state_machine::{
    After, And, Completion, HoldFor, MissionTimeAfter, Mode, ModeBindings, StateMachine,
    Telecommand, ThresholdTrigger, TimelineEntry, Transition, Trigger,
};

const EPOCH_JD: f64 = 2461000.5;
const DT: f64 = 0.5;

fn compile(
    modes: Vec<Mode>,
    transitions: Vec<Transition>,
    timeline: Vec<TimelineEntry>,
) -> Result<OBCRuntime, String> {
    let initial = modes[0].name.clone();
    let sm = StateMachine::new(initial, modes, transitions, vec![])?;
    let obc = OBCSubsystem::new(Some(sm), None, 1, timeline)?;
    let mut gt = GoalTable::new();
    prepare_obc(Some(&obc), &BTreeMap::new(), Some(&mut gt), &[], &[], &[], &[])
}

/// (time, new leaf) for every change of the OBC leaf, ticks at 0, 0.5, ..., tf.
fn switches(
    modes: Vec<Mode>,
    transitions: Vec<Transition>,
    tf: f64,
    timeline: Vec<TimelineEntry>,
) -> Vec<(f64, String)> {
    let rt = compile(modes, transitions, timeline).unwrap();
    let mut work = init_obc_work(&rt);
    let mut y = vec![0.0; 13];
    y[0] = 1.0;
    y[7] = 6_878_137.0;
    y[11] = 7_600.0;
    let mut out = Vec::new();
    let mut prev = rt.initial_state;
    for k in 0..=((tf / DT).round() as usize) {
        let t = DT * k as f64;
        let (st, _, _) = step_obc(&y, t, EPOCH_JD, DT, &rt, &mut work);
        if st != prev {
            out.push((t, rt.mode_names[st].clone()));
            prev = st;
        }
    }
    out
}

fn expect(pairs: &[(f64, &str)]) -> Vec<(f64, String)> {
    pairs.iter().map(|&(t, n)| (t, n.to_string())).collect()
}

fn mode(name: &str, duration: Option<f64>, auto_target: Option<&str>) -> Mode {
    Mode::new(
        name.into(),
        vec![],
        None,
        duration,
        auto_target.map(str::to_string),
        ModeBindings::default(),
    )
    .unwrap()
}

/// Parent "n" with leaves x (initial) and y, plus "safe".
fn toggling_parent(duration: Option<f64>, auto_target: Option<&str>) -> Vec<Mode> {
    vec![
        Mode::new(
            "n".into(),
            vec![mode("x", None, None), mode("y", None, None)],
            Some("x".into()),
            duration,
            auto_target.map(str::to_string),
            ModeBindings::default(),
        )
        .unwrap(),
        mode("safe", None, None),
    ]
}

fn abc(a_duration: Option<f64>, a_auto: Option<&str>) -> Vec<Mode> {
    vec![mode("a", a_duration, a_auto), mode("b", None, None), mode("c", None, None)]
}

fn tr(source: &str, target: &str, trigger: Trigger, priority: i32) -> Transition {
    Transition::new(source.into(), target.into(), trigger, priority).unwrap()
}

fn after(seconds: f64) -> Trigger {
    Trigger::After(After::new(seconds).unwrap())
}

/// Always true / never true for the state above (at rest).
fn always() -> Trigger {
    Trigger::RateBelow(ThresholdTrigger::new(10.0, "RateBelow").unwrap())
}

fn never() -> Trigger {
    Trigger::MissionTimeAfter(MissionTimeAfter::new(1.0e9).unwrap())
}

fn both(a: Trigger, b: Trigger) -> Trigger {
    Trigger::And(And::new(vec![a, b]).unwrap())
}

fn telecommand(name: &str) -> Trigger {
    Trigger::Telecommand(Telecommand::new(name.into(), None, None, None).unwrap())
}

fn tc(t: f64, name: &str) -> TimelineEntry {
    (t, name.to_string(), None)
}

fn toggle(period: f64) -> Vec<Transition> {
    vec![tr("n.x", "n.y", after(period), 0), tr("n.y", "n.x", after(period), 0)]
}

fn join(mut a: Vec<Transition>, b: Vec<Transition>) -> Vec<Transition> {
    a.extend(b);
    a
}

#[test]
fn test_parent_after_runs_across_submode_switches() {
    // The leaves toggle at 1, 2, 3; the parent clock started at 0 and no leaf
    // switch is due at 3.5.
    let expected = expect(&[(1.0, "n.y"), (2.0, "n.x"), (3.0, "n.y"), (3.5, "safe")]);
    let parent = || vec![tr("n", "safe", after(3.5), 0)];
    assert_eq!(
        switches(toggling_parent(None, None), join(parent(), toggle(1.0)), 6.0, vec![]),
        expected
    );
    assert_eq!(
        switches(toggling_parent(None, None), join(toggle(1.0), parent()), 6.0, vec![]),
        expected
    );
    // Submodes switched by telecommand: the parent clock is not restarted.
    assert_eq!(
        switches(
            toggling_parent(None, None),
            vec![
                tr("n.x", "n.y", telecommand("Y"), 0),
                tr("n.y", "n.x", telecommand("X"), 0),
                tr("n", "safe", after(3.5), 0),
            ],
            8.0,
            vec![tc(1.0, "Y"), tc(2.0, "X"), tc(3.0, "Y")],
        ),
        expected
    );
}

#[test]
fn test_parent_after_restarts_when_the_parent_is_entered_again() {
    // n at 0 -> safe at 2 -> n (n.x) at 3 -> safe at 5. The leaves toggle every
    // 1.5 s inside n (1.5, 4.5).
    assert_eq!(
        switches(
            toggling_parent(None, None),
            join(
                toggle(1.5),
                vec![tr("n", "safe", after(2.0), 0), tr("safe", "n", after(1.0), 0)],
            ),
            5.0,
            vec![],
        ),
        expect(&[(1.5, "n.y"), (2.0, "safe"), (3.0, "n.x"), (4.5, "n.y"), (5.0, "safe")])
    );
}

#[test]
fn test_two_after_transitions_on_one_mode_keep_their_own_clocks() {
    // Both plain: the shorter one fires.
    assert_eq!(
        switches(
            abc(None, None),
            vec![tr("a", "b", after(2.0), 0), tr("a", "c", after(5.0), 0)],
            7.0,
            vec![],
        ),
        expect(&[(2.0, "b")])
    );
    // The shorter one is blocked by a guard: the longer one still fires at 5.
    assert_eq!(
        switches(
            abc(None, None),
            vec![tr("a", "b", both(after(2.0), never()), 0), tr("a", "c", after(5.0), 0)],
            7.0,
            vec![],
        ),
        expect(&[(5.0, "c")])
    );
    // After(2) and a condition first true at the 3.5 s tick: 3.5.
    let late = Trigger::MissionTimeAfter(MissionTimeAfter::new(3.2).unwrap());
    assert_eq!(
        switches(
            abc(None, None),
            vec![tr("a", "c", after(5.0), 0), tr("a", "b", both(after(2.0), late), 0)],
            7.0,
            vec![],
        ),
        expect(&[(3.5, "b")])
    );
}

#[test]
fn test_timed_transitions_due_together_follow_priority_then_declaration() {
    for (prio_b, prio_c, winner) in [(5, 0, "b"), (0, 5, "c"), (0, 0, "b")] {
        assert_eq!(
            switches(
                abc(None, None),
                vec![tr("a", "b", after(2.0), prio_b), tr("a", "c", after(2.0), prio_c)],
                4.0,
                vec![],
            ),
            expect(&[(2.0, winner)])
        );
    }
}

#[test]
fn test_after_completion_and_mode_duration_do_not_share_a_slot() {
    // After(2) -> c and Completion (duration 3) -> b: c at 2.
    assert_eq!(
        switches(
            abc(Some(3.0), None),
            vec![tr("a", "c", after(2.0), 0), tr("a", "b", Trigger::Completion(Completion), 0)],
            6.0,
            vec![],
        ),
        expect(&[(2.0, "c")])
    );
    // duration 3 with auto_target b, and After(5) -> c: b at 3.
    assert_eq!(
        switches(abc(Some(3.0), Some("b")), vec![tr("a", "c", after(5.0), 0)], 6.0, vec![]),
        expect(&[(3.0, "b")])
    );
    // A Completion on a mode replaces that mode's auto_target (same clock).
    assert_eq!(
        switches(
            abc(Some(3.0), Some("b")),
            vec![tr("a", "c", Trigger::Completion(Completion), 0)],
            6.0,
            vec![],
        ),
        expect(&[(3.0, "c")])
    );
}

#[test]
fn test_parent_duration() {
    // Leaves toggle at 1, 2, 3. At 4.0 the parent's duration and a leaf's
    // After(1) are both due: the parent's clock started first, so it fires.
    let expected = expect(&[(1.0, "n.y"), (2.0, "n.x"), (3.0, "n.y"), (4.0, "safe")]);
    assert_eq!(
        switches(toggling_parent(Some(4.0), Some("safe")), toggle(1.0), 6.0, vec![]),
        expected
    );
    // Completion from the parent uses the parent's duration.
    assert_eq!(
        switches(
            toggling_parent(Some(4.0), None),
            join(toggle(1.0), vec![tr("n", "safe", Trigger::Completion(Completion), 0)]),
            6.0,
            vec![],
        ),
        expected
    );
}

#[test]
fn test_leaf_after_restarts_on_each_entry() {
    assert_eq!(
        switches(
            vec![mode("a", None, None), mode("b", None, None)],
            vec![tr("a", "b", after(2.0), 0), tr("b", "a", after(1.0), 0)],
            8.0,
            vec![],
        ),
        expect(&[(2.0, "b"), (3.0, "a"), (5.0, "b"), (6.0, "a"), (8.0, "b")])
    );
}

#[test]
fn test_after_inside_a_parent_condition_uses_the_parent_clock() {
    // Leaves toggle at 1 and 2; After(2.5) on the parent is first true at 2.5,
    // which is not an entry tick.
    assert_eq!(
        switches(
            toggling_parent(None, None),
            join(toggle(1.0), vec![tr("n", "safe", both(after(2.5), always()), 0)]),
            5.0,
            vec![],
        ),
        expect(&[(1.0, "n.y"), (2.0, "n.x"), (2.5, "safe")])
    );
}

#[test]
fn test_a_fired_transition_restarts_its_own_timers() {
    // A parent-level timer whose target is one of the parent's own leaves: n.y
    // at 0.5 (telecommand), back to n.x at 2.0, n.y at 2.5 (telecommand), back
    // to n.x 2 s after the last firing, at 4.0.
    let triggers = [
        after(2.0),
        Trigger::HoldFor(HoldFor::new(always(), 2.0).unwrap()),
        both(after(2.0), always()),
    ];
    for trig in triggers {
        assert_eq!(
            switches(
                toggling_parent(None, None),
                vec![tr("n.x", "n.y", telecommand("Y"), 0), tr("n", "n.x", trig, 0)],
                5.5,
                vec![tc(0.5, "Y"), tc(2.5, "Y")],
            ),
            expect(&[(0.5, "n.y"), (2.0, "n.x"), (2.5, "n.y"), (4.0, "n.x")])
        );
    }
}

#[test]
fn test_completion_without_a_duration_names_the_mode() {
    for (source, leaf) in [("n", "n.y"), ("n.*", "n.y"), ("safe", "safe")] {
        let modes = vec![
            Mode::new(
                "n".into(),
                vec![mode("x", Some(1.0), None), mode("y", None, None)],
                None,
                None,
                None,
                ModeBindings::default(),
            )
            .unwrap(),
            mode("safe", None, None),
        ];
        let err = compile(
            modes,
            vec![tr(source, "safe", Trigger::Completion(Completion), 0)],
            vec![],
        )
        .expect_err("Completion without a duration must be rejected");
        assert!(err.contains(&format!("mode '{leaf}'")), "{err}");
        assert!(err.contains("has no duration"), "{err}");
        assert!(err.contains("After(seconds)"), "{err}");
        if leaf != source {
            assert!(err.contains(&format!("source '{source}'")), "{err}");
        }
    }
}
