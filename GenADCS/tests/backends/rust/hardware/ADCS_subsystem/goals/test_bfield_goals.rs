//! Native tests for BFieldGoal, AntiBFieldGoal and PerpBFieldGoal.
//!
//! Expected values are worked out by hand here: the pointing axis from the
//! field vector, body +X from the hand-projected along-track direction (roll
//! fixed), the shortest-arc attitude from the current one (roll free), and the
//! body rate from closed-form rotations of the reference frame.

use std::sync::Arc;

use crate::controllers::controller::NoController;
use crate::state_machine::{
    evaluate_goal, init_adcs_work, prepare_adcs_sm, step_adcs_sm, ADCSMode, ADCSStateMachine,
    ADCSTimelineTarget, GOAL_ANTI_BFIELD, GOAL_BFIELD,
};

use super::{
    bfield_reference, AntiBFieldGoal, BFieldGoal, Goal, GoalFieldModel, GoalReference,
    MagneticFieldGoalMode, PerpBFieldGoal, DEFAULT_MU,
};

const MU: f64 = DEFAULT_MU;
const JD: f64 = 2460000.5;
const Z: [f64; 3] = [0.0, 0.0, 1.0];

type V3 = [f64; 3];

fn make_state(r: V3, v: V3) -> [f64; 13] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, r[0], r[1], r[2], v[0], v[1], v[2],
    ]
}

/// r along +X, v along +Y (not circular: |v| = 7.5 km/s).
fn equatorial_state() -> [f64; 13] {
    make_state([7.0e6, 0.0, 0.0], [0.0, 7.5e3, 0.0])
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn unit(a: V3) -> V3 {
    scale(a, 1.0 / norm(a))
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Body +X expected from the along-track direction t projected normal to z.
fn projected(t: V3, z: V3) -> V3 {
    let s = dot(t, z);
    unit([t[0] - s * z[0], t[1] - s * z[1], t[2] - s * z[2]])
}

/// Rows are the body axes in inertial coordinates (Hamilton, scalar first).
fn body_axes(q: [f64; 4]) -> [V3; 3] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
}

fn assert_close(a: V3, b: V3, tol: f64) {
    for i in 0..3 {
        assert!((a[i] - b[i]).abs() <= tol, "{a:?} != {b:?} (tol {tol})");
    }
}

fn reference(state: &[f64], b: V3, b_dot: V3, mode: MagneticFieldGoalMode) -> GoalReference {
    bfield_reference(state, b, b_dot, mode, Z, MU, true).unwrap()
}

fn reference_free(
    state: &[f64],
    b: V3,
    b_dot: V3,
    mode: MagneticFieldGoalMode,
    boresight: V3,
) -> GoalReference {
    bfield_reference(state, b, b_dot, mode, boresight, MU, false).unwrap()
}

fn transpose_times(m: [V3; 3], v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

fn assert_quat_close(a: [f64; 4], b: [f64; 4], tol: f64) {
    for i in 0..4 {
        assert!((a[i] - b[i]).abs() <= tol, "{a:?} != {b:?} (tol {tol})");
    }
}

#[test]
fn test_roll_free() {
    let b = [0.0, 0.0, 2e-5];
    // Boresight already on B: the reference keeps the current attitude.
    for angle in [0.0_f64, 0.7, -2.4] {
        let q_cur = [(angle / 2.0).cos(), 0.0, 0.0, (angle / 2.0).sin()];
        let mut state = equatorial_state();
        state[..4].copy_from_slice(&q_cur);
        let r = reference_free(&state, b, [0.0; 3], MagneticFieldGoalMode::Along, Z);
        assert_quat_close(r.0.unwrap(), q_cur, 1e-15);
    }
    // Rate is z x dz/dt in body axes: B along +Z turning toward +X at omega
    // gives omega e_y. -B is antiparallel to body +Z: a half turn about +Y,
    // q = [0, 0, 1, 0], and (-e_z) x (-omega e_x) = omega e_y is unchanged.
    let omega = 2e-3;
    let b_dot = [2e-5 * omega, 0.0, 0.0];
    let state = equatorial_state();
    let r = reference_free(&state, b, b_dot, MagneticFieldGoalMode::Along, Z);
    assert_quat_close(r.0.unwrap(), [1.0, 0.0, 0.0, 0.0], 1e-15);
    assert_close(r.1.unwrap(), [0.0, omega, 0.0], 1e-18);
    let r = reference_free(&state, b, b_dot, MagneticFieldGoalMode::Against, Z);
    assert_quat_close(r.0.unwrap(), [0.0, 0.0, 1.0, 0.0], 1e-15);
    assert_close(r.1.unwrap(), [0.0, omega, 0.0], 1e-18);

    // From a general attitude the boresight lands on the roll-fixed +Z.
    let mut general = make_state([6.9e6, 1.2e6, -0.4e6], [-1.1e3, 6.8e3, 3.1e3]);
    let qn = (0.81_f64 + 0.04 + 0.09 + 0.0625).sqrt();
    general[..4].copy_from_slice(&[0.9 / qn, 0.2 / qn, -0.3 / qn, 0.25 / qn]);
    let bg = [1.3e-5, -2.1e-5, 2.4e-5];
    let bg_dot = [4e-8, 3e-8, -5e-8];
    for mode in [
        MagneticFieldGoalMode::Along,
        MagneticFieldGoalMode::Against,
        MagneticFieldGoalMode::Perpendicular,
    ] {
        let z = body_axes(reference(&general, bg, bg_dot, mode).0.unwrap())[2];
        for bs in [Z, unit([0.3, -0.5, 0.8])] {
            let r = reference_free(&general, bg, bg_dot, mode, bs);
            assert_close(transpose_times(body_axes(r.0.unwrap()), bs), z, 1e-14);
        }
    }
}

fn check_frame(r: GoalReference, z: V3, x: V3) {
    let q = r.0.unwrap();
    assert!(r.1.is_some());
    let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    assert!((qn - 1.0).abs() < 1e-15);
    let m = body_axes(q);
    assert_close(m[2], z, 1e-14);
    assert_close(m[0], x, 1e-14);
    assert_close(m[1], cross(z, x), 1e-14);
    // Right-handed: x cross y = z.
    assert_close(cross(m[0], m[1]), m[2], 1e-14);
}

#[test]
fn test_pointing_directions() {
    let state = equatorial_state();
    let t = [0.0, 1.0, 0.0];
    let v_hat = [0.0, 1.0, 0.0];
    for b in [
        [0.0, 0.0, 2e-5],
        [1e-5, 2e-5, -3e-5],
        [-4e-6, 1.5e-5, 2.2e-5],
    ] {
        let b_hat = unit(b);
        let zero = [0.0; 3];
        check_frame(
            reference(&state, b, zero, MagneticFieldGoalMode::Along),
            b_hat,
            projected(t, b_hat),
        );
        let anti = scale(b_hat, -1.0);
        check_frame(
            reference(&state, b, zero, MagneticFieldGoalMode::Against),
            anti,
            projected(t, anti),
        );
        let perp = unit(cross(b_hat, v_hat));
        let r = reference(&state, b, zero, MagneticFieldGoalMode::Perpendicular);
        assert!(dot(body_axes(r.0.unwrap())[2], b_hat).abs() < 1e-15);
        check_frame(r, perp, projected(t, perp));
    }
}

#[test]
fn test_degenerate_cases() {
    let zero = [0.0; 3];
    let state = equatorial_state();
    // B along the along-track direction: roll falls back to radial (+X).
    let b_t = [0.0, 3e-5, 0.0];
    check_frame(
        reference(&state, b_t, zero, MagneticFieldGoalMode::Along),
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    );
    check_frame(
        reference(&state, b_t, zero, MagneticFieldGoalMode::Against),
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
    );
    // B along v: PerpB falls back to B_hat x e_x = e_y x e_x = -e_z.
    check_frame(
        reference(&state, b_t, zero, MagneticFieldGoalMode::Perpendicular),
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    );
    // B along v along e_x: second fallback B_hat x e_y = e_z.
    let state_x = make_state([0.0, 7.0e6, 0.0], [-7.5e3, 0.0, 0.0]);
    check_frame(
        reference(
            &state_x,
            [2e-5, 0.0, 0.0],
            zero,
            MagneticFieldGoalMode::Perpendicular,
        ),
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
    );
    // The 1e-6 threshold of 0.2.2: |B_hat x v_hat| = 2e-6 keeps B_hat x v_hat,
    // 5e-7 falls back to B_hat x e_x.
    let r = reference(
        &state,
        scale([0.0, 1.0, 2e-6], 3e-5),
        zero,
        MagneticFieldGoalMode::Perpendicular,
    );
    assert_close(body_axes(r.0.unwrap())[2], [-1.0, 0.0, 0.0], 1e-12);
    let b = [0.0, 1.0, 5e-7];
    let expected = unit(cross(unit(b), [1.0, 0.0, 0.0]));
    assert!(expected[2] < -0.999);
    let r = reference(
        &state,
        scale(b, 3e-5),
        zero,
        MagneticFieldGoalMode::Perpendicular,
    );
    assert_close(body_axes(r.0.unwrap())[2], expected, 1e-12);

    // Errors: zero field, zero or non-finite boresight, missing field model.
    assert!(bfield_reference(
        &state,
        zero,
        zero,
        MagneticFieldGoalMode::Along,
        Z,
        MU,
        true
    )
    .is_err());
    assert!(BFieldGoal::with_boresight(Some([0.0, 0.0, 0.0])).is_err());
    assert!(PerpBFieldGoal::with_boresight(Some([f64::NAN, 0.0, 1.0])).is_err());
    let unbound = AntiBFieldGoal::with_boresight(None).unwrap();
    assert!(!unbound.has_field_model());
    let err = unbound.reference(&state, JD, MU).unwrap_err();
    assert!(err.contains("environment.magnetic_field"));
}

#[test]
fn test_reference_rates() {
    let state = equatorial_state();
    let r = [7.0e6, 0.0, 0.0];
    let v = [0.0, 7.5e3, 0.0];
    let n = norm(v) / norm(r);

    // B = r, dB/dt = v: the zenith frame (x along-track, y orbit normal),
    // turning at n about the orbit normal: body rate [0, n, 0].
    let w = reference(&state, r, v, MagneticFieldGoalMode::Along)
        .1
        .unwrap();
    assert_close(w, [0.0, n, 0.0], 1e-16);
    // -B: the nadir frame, y = -orbit normal: body rate [0, -n, 0].
    let w = reference(&state, r, v, MagneticFieldGoalMode::Against)
        .1
        .unwrap();
    assert_close(w, [0.0, -n, 0.0], 1e-16);

    // B turning in the orbit plane at omega about +Z: x stays in the plane,
    // y = +Z (along) or -Z (against), so the body rate is [0, +-omega, 0].
    let (phi, omega) = (0.3_f64, 2e-3);
    let b = scale([phi.cos(), phi.sin(), 0.0], 3e-5);
    let b_dot = scale([-phi.sin(), phi.cos(), 0.0], 3e-5 * omega);
    let w = reference(&state, b, b_dot, MagneticFieldGoalMode::Along)
        .1
        .unwrap();
    assert_close(w, [0.0, omega, 0.0], 1e-16);
    let w = reference(&state, b, b_dot, MagneticFieldGoalMode::Against)
        .1
        .unwrap();
    assert_close(w, [0.0, -omega, 0.0], 1e-16);

    // Fixed B along +Z: z fixed, x along-track turning at n: rate [0, 0, n].
    let w = reference(
        &state,
        [0.0, 0.0, 2e-5],
        [0.0; 3],
        MagneticFieldGoalMode::Along,
    )
    .1
    .unwrap();
    assert_close(w, [0.0, 0.0, n], 1e-16);

    // PerpB with fixed B along +Z: z = e_z x v_hat turns with v_hat at
    // nu = mu / (r^2 |v|) about +Z; y = -Z, so the body rate is [0, -nu, 0].
    let nu = MU / (dot(r, r) * norm(v));
    let w = reference(
        &state,
        [0.0, 0.0, 2e-5],
        [0.0; 3],
        MagneticFieldGoalMode::Perpendicular,
    )
    .1
    .unwrap();
    assert_close(w, [0.0, -nu, 0.0], 1e-16);
}

#[test]
fn test_custom_boresight() {
    let state = equatorial_state();
    let b = [1e-5, 2e-5, -3e-5];
    let b_hat = unit(b);
    let boresight = [0.0, 1.0, 0.0];
    // C(q)^T [0, 1, 0] = row 1 of the body-axes matrix.
    let r = bfield_reference(
        &state,
        b,
        [0.0; 3],
        MagneticFieldGoalMode::Along,
        boresight,
        MU,
        true,
    )
    .unwrap();
    assert_close(body_axes(r.0.unwrap())[1], b_hat, 1e-14);
    let r = bfield_reference(
        &state,
        b,
        [0.0; 3],
        MagneticFieldGoalMode::Against,
        boresight,
        MU,
        true,
    )
    .unwrap();
    assert_close(body_axes(r.0.unwrap())[1], scale(b_hat, -1.0), 1e-14);
}

/// B(r, jd) = B0 + G r + K (jd - jd0) 86400: dB/dt along the arc is G v + K.
struct LinearField {
    b0: V3,
    g: [V3; 3],
    k: V3,
}

impl LinearField {
    fn new() -> Self {
        Self {
            b0: [1.0e-5, -2.0e-5, 2.5e-5],
            g: [
                [1.1e-12, -0.4e-12, 0.2e-12],
                [0.3e-12, -0.9e-12, 0.5e-12],
                [-0.6e-12, 0.7e-12, 0.8e-12],
            ],
            k: [1e-12, -2e-12, 3e-12],
        }
    }

    fn g_times(&self, x: V3) -> V3 {
        [dot(self.g[0], x), dot(self.g[1], x), dot(self.g[2], x)]
    }
}

impl GoalFieldModel for LinearField {
    fn field_inertial_tesla(&self, position: V3, jd: f64) -> Result<V3, String> {
        let gr = self.g_times(position);
        let dt = (jd - JD) * 86400.0;
        Ok([
            self.b0[0] + gr[0] + self.k[0] * dt,
            self.b0[1] + gr[1] + self.k[1] * dt,
            self.b0[2] + gr[2] + self.k[2] * dt,
        ])
    }

    fn field_and_rate_inertial_tesla(
        &self,
        position: V3,
        velocity: V3,
        jd: f64,
    ) -> Result<(V3, V3), String> {
        let gv = self.g_times(velocity);
        Ok((
            self.field_inertial_tesla(position, jd)?,
            [gv[0] + self.k[0], gv[1] + self.k[1], gv[2] + self.k[2]],
        ))
    }
}

#[test]
fn test_field_model_rate() {
    let model = LinearField::new();
    let state = make_state([6.9e6, 1.2e6, -0.4e6], [-1.1e3, 6.8e3, 3.1e3]);
    let r = [state[7], state[8], state[9]];
    let v = [state[10], state[11], state[12]];
    let gr = model.g_times(r);
    let b_expected = [
        model.b0[0] + gr[0],
        model.b0[1] + gr[1],
        model.b0[2] + gr[2],
    ];
    // The goals take the model's analytic rate along the velocity.
    let gv = model.g_times(v);
    let b_dot_expected = [gv[0] + model.k[0], gv[1] + model.k[1], gv[2] + model.k[2]];
    let (b, b_dot) = model.field_and_rate_inertial_tesla(r, v, JD).unwrap();
    assert_close(b, b_expected, 1e-20);
    assert_close(b_dot, b_dot_expected, 1e-19);

    let field: Arc<dyn GoalFieldModel> = Arc::new(LinearField::new());
    let goals: [(Box<dyn Goal>, MagneticFieldGoalMode); 3] = [
        (
            Box::new(BFieldGoal::with_field(field.clone(), None).unwrap()),
            MagneticFieldGoalMode::Along,
        ),
        (
            Box::new(AntiBFieldGoal::with_field(field.clone(), None).unwrap()),
            MagneticFieldGoalMode::Against,
        ),
        (
            Box::new(PerpBFieldGoal::with_field(field.clone(), None).unwrap()),
            MagneticFieldGoalMode::Perpendicular,
        ),
    ];
    for (goal, mode) in goals.iter() {
        assert!(goal.requires_magnetic_field());
        // The default leaves roll free.
        let got = goal.reference(&state, JD, MU).unwrap();
        let want = reference_free(&state, b_expected, b_dot_expected, *mode, Z);
        let (qg, qw) = (got.0.unwrap(), want.0.unwrap());
        let qdot = qg[0] * qw[0] + qg[1] * qw[1] + qg[2] * qw[2] + qg[3] * qw[3];
        assert!((qdot.abs() - 1.0).abs() < 1e-14);
        assert_close(got.1.unwrap(), want.1.unwrap(), 1e-15);
    }
    let fixed = PerpBFieldGoal::with_options(None, true).unwrap();
    assert!(fixed.constrain_roll());
    assert!(!PerpBFieldGoal::with_boresight(None)
        .unwrap()
        .constrain_roll());
    fixed.bind_magnetic_field(&field);
    let got = fixed.reference(&state, JD, MU).unwrap();
    let want = reference(
        &state,
        b_expected,
        b_dot_expected,
        MagneticFieldGoalMode::Perpendicular,
    );
    let (qg, qw) = (got.0.unwrap(), want.0.unwrap());
    let qdot = qg[0] * qw[0] + qg[1] * qw[1] + qg[2] * qw[2] + qg[3] * qw[3];
    assert!((qdot.abs() - 1.0).abs() < 1e-14);
    assert_close(got.1.unwrap(), want.1.unwrap(), 1e-15);
    // The default boresight is +Z.
    assert_eq!(BFieldGoal::with_boresight(None).unwrap().boresight(), Z);
    assert_eq!(
        BFieldGoal::with_boresight(Some([0.0, 2.0, 0.0]))
            .unwrap()
            .boresight(),
        [0.0, 1.0, 0.0]
    );
}

#[test]
fn test_state_machine_binding() {
    let b_goal: Arc<dyn Goal + Send + Sync> = Arc::new(BFieldGoal::with_boresight(None).unwrap());
    let anti: Arc<dyn Goal + Send + Sync> =
        Arc::new(AntiBFieldGoal::with_boresight(Some([0.0, 1.0, 0.0])).unwrap());
    let mode = ADCSMode::new(
        "point".into(),
        Some(b_goal),
        GOAL_BFIELD,
        [0.0; 4],
        "BFieldGoal".into(),
        Some(Arc::new(NoController)),
        Default::default(),
        Default::default(),
    )
    .unwrap();
    let sm = ADCSStateMachine::new(
        "point".into(),
        vec![mode],
        vec![(
            10.0,
            ADCSTimelineTarget::GoalSpec {
                goal: anti,
                kind: GOAL_ANTI_BFIELD,
                params: [0.0; 4],
                label: "AntiBFieldGoal".into(),
            },
        )],
    )
    .unwrap();
    let rt = prepare_adcs_sm(Some(&sm), None, None, &[], &[], &[], &[]).unwrap();
    assert_eq!(rt.goal_kinds[rt.mode_default_goal[0]], GOAL_BFIELD);
    let mut work = init_adcs_work(&rt);
    let (m, g) = step_adcs_sm(10.0, &rt, &mut work, -1, -1);
    assert_eq!(m, 0);
    assert_eq!(rt.goal_kinds[g], GOAL_ANTI_BFIELD);

    // Unbound: evaluate_goal is an error, not a NaN goal (the propagator also
    // refuses to start).
    let state = equatorial_state();
    assert!(evaluate_goal(g, &rt, &state, JD, MU).is_err());

    // Bound through the trait, as build_control_loop_context does.
    let field: Arc<dyn GoalFieldModel> = Arc::new(LinearField::new());
    for goal in &rt.goal_objects {
        goal.bind_magnetic_field(&field);
    }
    let (q, w) = evaluate_goal(g, &rt, &state, JD, MU).unwrap();
    let b = field
        .field_inertial_tesla([state[7], state[8], state[9]], JD)
        .unwrap();
    assert_close(body_axes(q)[1], scale(unit(b), -1.0), 1e-14);
    assert!(w.iter().all(|v| v.is_finite()));
}
