//! The filters' discrete transitions against Richardson-extrapolated central
//! differences of the RK4 step they take (issue #882, part 4).
//!
//! `error_transition` (MEKF, augmented MEKF): `Phi` in the left error, the
//! command columns and the parameter columns, of `propagate` with the
//! parameters substituted. `attitude_ekf::dynamics_transition`: `F` and
//! `Gamma` in the raw seven-state of `propagate(q / |q|, w)` with the substep
//! count of the prior rate. `attitude_ekf::constant_rate_transition`, and
//! the standalone augmented prediction's `rk4_transition_state` against
//! `predict_augmented`. Steps of 0.1 to 2 s and 1 to 23 substeps; drag and
//! SRP only on the slow cases, with the panels 0.1 from grazing at both ends
//! of the step.
//!
//! The reference differences with steps h, h/2, h/4 and removes the h^2 and
//! h^4 terms. Tolerance: 1e-9 of the largest entry of each block plus 1e-11,
//! the reference's rounding: about 2e-15 of the propagated state over steps
//! down to 1e-4, times about 3 from the extrapolation. The steps are large
//! where the map is nearly linear (commands, dipole, torque: 0.1 of the
//! entry) to keep that floor low.
//!
//! The unscented filters (issue #926) add held command noise through the
//! same command columns: the covariance a prediction gains from control
//! noise is checked against `Gamma diag(sigma^2) Gamma^T` with the
//! differenced `Gamma`.

use super::attitude_ekf::{constant_rate_transition, dynamics_transition};
use super::augmented_attitude_mekf::{
    predict_augmented, rk4_transition_state, AugmentedMeta, AugmentedRuntimeState,
};
use super::augmented_process::AugmentedProcess;
use super::base::{Mat3, Mat6};
use super::process_model::{
    propagate_steps, substeps, ProcessInputs, ProcessModel, DRAG, ENVIRONMENT_SIZE,
    GRAVITY_GRADIENT, RESIDUAL_DIPOLE, SRP, THRUSTER,
};
use super::{attitude_sequential_srukf, attitude_sequential_ukf};
use math_native::{
    qconj, qmul, qnormalize_unchecked, quat_to_mat3, quat_to_rotvec, rotvec_to_quat,
};

const TOLERANCE: f64 = 1e-9;
const ROUNDING: f64 = 1e-11;
const MU: f64 = 3.986004418e14;
/// Two biases, inertia, dipole and external torque.
const META: AugmentedMeta = AugmentedMeta {
    n_bias: 2,
    estimate_inertia: true,
    idx_inertia: 2,
    estimate_residual_dipole: true,
    idx_dipole: 8,
    estimate_external_torque: true,
    idx_torque: 11,
    n_aug: 14,
};
/// (dt, |w| dt, drag and SRP on).
const CONFIGS: [(f64, f64, bool); 4] = [
    (0.1, 0.005, true),
    (1.0, 0.05, true),
    (2.0, 0.35, false),
    (1.0, 2.25, false),
];

/// Deterministic draws (xorshift64* and Box-Muller).
struct Random(u64);

impl Random {
    fn new(seed: u64) -> Self {
        Self(0x9E37_79B9_7F4A_7C15 ^ (seed.wrapping_add(1)).wrapping_mul(0xBF58_476D_1CE4_E5B9))
    }
    fn uniform01(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.uniform01()
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform01(), self.uniform01());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    }
    fn vector(&mut self, scale: f64) -> [f64; 3] {
        [
            self.normal() * scale,
            self.normal() * scale,
            self.normal() * scale,
        ]
    }
    fn unit(&mut self) -> [f64; 3] {
        let v = self.vector(1.0);
        let n = norm(v);
        v.map(|x| x / n)
    }
    fn quaternion(&mut self) -> [f64; 4] {
        qnormalize_unchecked([self.normal(), self.normal(), self.normal(), self.normal()])
    }
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Richardson-extrapolated central difference of `f` along one direction.
fn richardson(f: impl Fn(f64) -> Vec<f64>, h: f64) -> Vec<f64> {
    let central = |s: f64| -> Vec<f64> {
        let (p, m) = (f(s), f(-s));
        p.iter().zip(&m).map(|(a, b)| (a - b) / (2.0 * s)).collect()
    };
    let (d1, d2, d3) = (central(h), central(h / 2.0), central(h / 4.0));
    (0..d1.len())
        .map(|i| {
            let r1 = (4.0 * d2[i] - d1[i]) / 3.0;
            let r2 = (4.0 * d3[i] - d2[i]) / 3.0;
            (16.0 * r2 - r1) / 15.0
        })
        .collect()
}

/// Left error `[Log(q reference^-1), w]` about `reference`.
fn error(q: [f64; 4], w: [f64; 3], reference: [f64; 4]) -> Vec<f64> {
    let e = quat_to_rotvec(qmul(q, qconj(reference)));
    vec![e[0], e[1], e[2], w[0], w[1], w[2]]
}

fn left(q: [f64; 4], j: usize, s: f64) -> [f64; 4] {
    let mut e = [0.0; 3];
    e[j] = s;
    qmul(rotvec_to_quat(e), q)
}

/// Row-major `rows x cols` from columns.
fn from_columns(columns: &[Vec<f64>], rows: usize) -> Vec<f64> {
    let cols = columns.len();
    let mut result = vec![0.0; rows * cols];
    for (c, column) in columns.iter().enumerate() {
        for i in 0..rows {
            result[i * cols + c] = column[i];
        }
    }
    result
}

/// Each column block `(first, width)` on its own scale.
fn check_blocks(actual: &[f64], expected: &[f64], rows: usize, blocks: &[(usize, usize)]) {
    assert_eq!(actual.len(), expected.len());
    let cols = expected.len() / rows;
    for &(first, width) in blocks {
        let (mut diff, mut scale) = (0.0_f64, 0.0_f64);
        for i in 0..rows {
            for c in first..first + width {
                diff = diff.max((actual[i * cols + c] - expected[i * cols + c]).abs());
                scale = scale.max(expected[i * cols + c].abs());
            }
        }
        assert!(
            diff < TOLERANCE * scale + ROUNDING,
            "block {first}+{width}: difference {diff:e}, scale {scale:e}"
        );
    }
}

struct Case {
    model: ProcessModel,
    inputs: ProcessInputs,
    q: [f64; 4],
    w: [f64; 3],
    state: Vec<f64>,
}

impl Case {
    /// `propagate` with the commands `u` and the parameters `s` substituted.
    fn propagate_with(
        &self,
        q: [f64; 4],
        w: [f64; 3],
        u: &[f64],
        s: &[f64],
        dt: f64,
        steps: usize,
    ) -> ([f64; 4], [f64; 3]) {
        let mut inputs = self.inputs.clone();
        inputs.commands = u.to_vec();
        let mut process = AugmentedProcess::new(&self.model, inputs, META);
        let steps = if steps == 0 { substeps(w, dt) } else { steps };
        process.propagate_with(q, w, s, dt, steps).unwrap()
    }
    fn clear(&self, q: [f64; 4]) -> bool {
        let rot = quat_to_mat3(q);
        let flow: [f64; 3] = std::array::from_fn(|i| self.inputs.start[3 + i]);
        let sun: [f64; 3] = std::array::from_fn(|i| self.inputs.end[9 + i] - self.inputs.start[i]);
        [flow, sun].iter().all(|v| {
            let d: [f64; 3] = std::array::from_fn(|i| dot(rot[i], *v) / norm(*v));
            self.model.normals.iter().all(|n| dot(*n, d).abs() >= 0.1)
        })
    }
}

fn make_case(seed: u64, dt: f64, angle: f64, panels: bool) -> Case {
    let mut rng = Random::new(seed);
    let mut inertia: Mat3 = [[0.0; 3]; 3];
    for (i, row) in inertia.iter_mut().enumerate() {
        row[i] = rng.uniform(0.05, 0.2);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let v = rng.uniform(-0.005, 0.005);
        inertia[i][j] = v;
        inertia[j][i] = v;
    }
    let wheel_axes: Vec<[f64; 3]> = (0..3).map(|_| rng.unit()).collect();
    let wheel_inertias: Vec<f64> = (0..3).map(|_| rng.uniform(1e-5, 1e-4)).collect();
    let mtq_axes = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let normals: Vec<[f64; 3]> = (0..6).map(|_| rng.unit()).collect();
    let arms: Vec<[f64; 3]> = (0..6).map(|_| rng.vector(0.1)).collect();
    let areas: Vec<f64> = (0..6).map(|_| rng.uniform(0.01, 0.1)).collect();
    let drag: Vec<f64> = (0..6).map(|_| rng.uniform(1.8, 2.6)).collect();
    let optical: Vec<[f64; 3]> = (0..6)
        .map(|_| {
            let o = [rng.uniform01(), rng.uniform01(), rng.uniform01()];
            let total = o[0] + o[1] + o[2];
            o.map(|x| x / total)
        })
        .collect();
    let dipole = rng.vector(0.02);
    let flags = GRAVITY_GRADIENT | RESIDUAL_DIPOLE | THRUSTER | if panels { DRAG | SRP } else { 0 };
    let model = ProcessModel::new(
        flags,
        inertia,
        wheel_axes,
        wheel_inertias,
        mtq_axes,
        &[0.0; 6],
        normals,
        arms,
        areas,
        drag,
        optical,
        dipole,
        MU,
    )
    .unwrap();
    let mut commands: Vec<f64> = (0..3).map(|_| 1e-4 * rng.normal()).collect();
    commands.extend((0..3).map(|_| 0.2 * rng.normal()));
    let momentum: Vec<f64> = (0..3).map(|_| 1e-2 * rng.normal()).collect();
    let (mut start, mut end) = ([0.0; ENVIRONMENT_SIZE], [0.0; ENVIRONMENT_SIZE]);
    let position = rng.unit().map(|x| 7.0e6 * x);
    let shift = rng.unit();
    let flow = rng.unit();
    let field = rng.vector(3e-5);
    let field_change = rng.vector(1e-7);
    let sun = rng.unit();
    let torque = rng.vector(1e-5);
    for i in 0..3 {
        start[i] = position[i];
        end[i] = position[i] + 7.5e3 * shift[i];
        start[3 + i] = 7.6e3 * flow[i];
        end[3 + i] = start[3 + i];
        start[6 + i] = field[i];
        end[6 + i] = field[i] + field_change[i];
        end[9 + i] = 1.496e11 * sun[i];
        end[14 + i] = torque[i];
    }
    end[12] = 1e-11;
    end[13] = 1.0;
    let mut state: Vec<f64> = (0..14).map(|_| 0.01 * rng.normal()).collect();
    let scale = rng.uniform(0.9, 1.1);
    let j6 = [
        inertia[0][0],
        inertia[1][1],
        inertia[2][2],
        inertia[0][1],
        inertia[0][2],
        inertia[1][2],
    ];
    for (k, value) in j6.iter().enumerate() {
        state[2 + k] = scale * value;
    }
    let extra = rng.vector(1e-5);
    state[11..14].copy_from_slice(&extra);
    let mut case = Case {
        model,
        inputs: ProcessInputs {
            commands,
            momentum,
            start,
            end,
        },
        q: [1.0, 0.0, 0.0, 0.0],
        w: [0.0; 3],
        state,
    };
    for _ in 0..10_000 {
        case.q = rng.quaternion();
        case.w = rng.unit().map(|x| x * angle / dt);
        if !panels {
            return case;
        }
        let u = case.inputs.commands.clone();
        let end = case
            .propagate_with(case.q, case.w, &u, &case.state, dt, 0)
            .0;
        if case.clear(case.q) && case.clear(end) {
            return case;
        }
    }
    panic!("no attitude away from grazing incidence");
}

#[test]
fn error_transition_matches_the_rk4_step() {
    for (dt, angle, panels) in CONFIGS {
        for seed in 0..3 {
            let c = make_case(seed, dt, angle, panels);
            let u0 = c.inputs.commands.clone();
            let mut process = AugmentedProcess::new(&c.model, c.inputs.clone(), META);
            let t = process.transition(c.q, c.w, &c.state, dt).unwrap();
            let mean = c.propagate_with(c.q, c.w, &u0, &c.state, dt, 0);
            assert_eq!((t.quaternion, t.rate), mean);
            let f = |q: [f64; 4], w: [f64; 3], u: &[f64], s: &[f64]| -> Vec<f64> {
                let (qn, wn) = c.propagate_with(q, w, u, s, dt, 0);
                error(qn, wn, mean.0)
            };
            let mut columns: Vec<Vec<f64>> = Vec::new();
            for j in 0..3 {
                columns.push(richardson(|h| f(left(c.q, j, h), c.w, &u0, &c.state), 1e-3));
            }
            for j in 0..3 {
                columns.push(richardson(
                    |h| {
                        let mut w = c.w;
                        w[j] += h;
                        f(c.q, w, &u0, &c.state)
                    },
                    1e-4,
                ));
            }
            for j in 0..6 {
                columns.push(richardson(
                    |h| {
                        let mut u = u0.clone();
                        u[j] += h;
                        f(c.q, c.w, &u, &c.state)
                    },
                    0.1 * u0[j].abs().max(1e-3),
                ));
            }
            for j in 0..14 {
                let step = if (2..8).contains(&j) { 1e-2 } else { 0.1 };
                columns.push(richardson(
                    |h| {
                        let mut s = c.state.clone();
                        s[j] += h;
                        f(c.q, c.w, &u0, &s)
                    },
                    step * c.state[j].abs().max(0.01),
                ));
            }
            let expected = from_columns(&columns, 6);
            let mut actual = Vec::with_capacity(6 * 26);
            for i in 0..6 {
                actual.extend_from_slice(&t.phi[i]);
                actual.extend_from_slice(&t.gamma[i * 6..(i + 1) * 6]);
                actual.extend_from_slice(&t.parameters[i * 14..(i + 1) * 14]);
            }
            for i in 0..6 {
                assert_eq!(&actual[i * 26 + 12..i * 26 + 14], &[0.0, 0.0]);
            }
            let blocks = [(0, 3), (3, 3), (6, 3), (9, 3), (14, 6), (20, 3), (23, 3)];
            check_blocks(&actual, &expected, 6, &blocks);
        }
    }
}

#[test]
fn ekf_dynamics_transition_matches_the_rk4_step() {
    for (dt, angle, panels) in CONFIGS {
        for seed in 0..3 {
            let c = make_case(seed, dt, angle, panels);
            let raw = c.q.map(|x| 1.3 * x);
            let (q_next, _, f_matrix, gamma) =
                dynamics_transition(raw, c.w, &c.model, &c.inputs, dt).unwrap();
            let steps = substeps(c.w, dt);
            let mean = propagate_steps(c.q, c.w, &c.model, &c.inputs, dt, steps)
                .unwrap()
                .0;
            let sign = if (0..4).map(|i| mean[i] * c.q[i]).sum::<f64>() < 0.0 {
                -1.0
            } else {
                1.0
            };
            assert!((0..4).map(|i| q_next[i] * c.q[i]).sum::<f64>() >= 0.0);
            let f = |x: [f64; 7], u: &[f64]| -> Vec<f64> {
                let mut inputs = c.inputs.clone();
                inputs.commands = u.to_vec();
                let q = qnormalize_unchecked([x[0], x[1], x[2], x[3]]);
                let (qn, wn) =
                    propagate_steps(q, [x[4], x[5], x[6]], &c.model, &inputs, dt, steps).unwrap();
                vec![
                    sign * qn[0],
                    sign * qn[1],
                    sign * qn[2],
                    sign * qn[3],
                    wn[0],
                    wn[1],
                    wn[2],
                ]
            };
            let x0 = [raw[0], raw[1], raw[2], raw[3], c.w[0], c.w[1], c.w[2]];
            let u0 = c.inputs.commands.clone();
            let mut columns: Vec<Vec<f64>> = Vec::new();
            for j in 0..7 {
                columns.push(richardson(
                    |h| {
                        let mut x = x0;
                        x[j] += h;
                        f(x, &u0)
                    },
                    1e-4,
                ));
            }
            for j in 0..6 {
                columns.push(richardson(
                    |h| {
                        let mut u = u0.clone();
                        u[j] += h;
                        f(x0, &u)
                    },
                    0.1 * u0[j].abs().max(1e-3),
                ));
            }
            let expected = from_columns(&columns, 7);
            let mut actual = Vec::with_capacity(7 * 13);
            for i in 0..7 {
                actual.extend_from_slice(&f_matrix[i]);
                actual.extend_from_slice(&gamma[i * 6..(i + 1) * 6]);
            }
            check_blocks(&actual, &expected, 7, &[(0, 4), (4, 3), (7, 3), (10, 3)]);
        }
    }
}

#[test]
fn ekf_constant_rate_transition_matches_its_step() {
    let mut rng = Random::new(5);
    for (dt, angle, _) in CONFIGS {
        for _ in 0..4 {
            let scale = rng.uniform(0.5, 2.0);
            let q = rng.quaternion().map(|x| scale * x);
            let w = rng.unit().map(|x| x * angle / dt);
            let (q_next, f_matrix) = constant_rate_transition(q, w, dt);
            let x0 = [q[0], q[1], q[2], q[3], w[0], w[1], w[2]];
            let columns: Vec<Vec<f64>> = (0..7)
                .map(|j| {
                    richardson(
                        |h| {
                            let mut x = x0;
                            x[j] += h;
                            let (qn, _) = constant_rate_transition(
                                [x[0], x[1], x[2], x[3]],
                                [x[4], x[5], x[6]],
                                dt,
                            );
                            let sign = if (0..4).map(|i| qn[i] * q_next[i]).sum::<f64>() < 0.0 {
                                -1.0
                            } else {
                                1.0
                            };
                            vec![
                                sign * qn[0],
                                sign * qn[1],
                                sign * qn[2],
                                sign * qn[3],
                                x[4],
                                x[5],
                                x[6],
                            ]
                        },
                        1e-4,
                    )
                })
                .collect();
            let expected = from_columns(&columns, 7);
            let actual: Vec<f64> = f_matrix.iter().flatten().copied().collect();
            check_blocks(&actual, &expected, 7, &[(0, 4), (4, 3)]);
        }
    }
}

#[test]
fn standalone_transition_matches_the_prediction() {
    for dt in [0.1, 1.0, 5.0] {
        for seed in 0..3 {
            let mut rng = Random::new(100 + seed);
            let mut nominal: Mat3 = [[0.0; 3]; 3];
            for (i, row) in nominal.iter_mut().enumerate() {
                row[i] = rng.uniform(0.05, 0.2);
            }
            nominal[0][1] = 0.004;
            nominal[1][0] = 0.004;
            let mut state: Vec<f64> = (0..14).map(|_| 0.01 * rng.normal()).collect();
            let scale = rng.uniform(0.9, 1.1);
            let j6 = [
                nominal[0][0],
                nominal[1][1],
                nominal[2][2],
                nominal[0][1],
                nominal[0][2],
                nominal[1][2],
            ];
            for (k, value) in j6.iter().enumerate() {
                state[2 + k] = scale * value;
            }
            let extra = rng.vector(1e-5);
            state[11..14].copy_from_slice(&extra);
            let q = rng.quaternion();
            let w = rng.vector(0.01);
            let (torque, momentum, field) = (rng.vector(1e-5), rng.vector(1e-3), rng.vector(3e-5));
            let identity: Vec<f64> = (0..400)
                .map(|k| if k % 21 == 0 { 1e-4 } else { 0.0 })
                .collect();
            let mean = |x: [f64; 4], v: [f64; 3], s: &[f64]| -> ([f64; 4], [f64; 3]) {
                let (qn, wn, _, _) = predict_augmented(
                    x,
                    v,
                    s,
                    &identity,
                    20,
                    [[0.0; 3]; 3],
                    &[0.0; 14],
                    &META,
                    nominal,
                    torque,
                    momentum,
                    field,
                    dt,
                )
                .unwrap();
                (qn, wn)
            };
            let (q_next, w_next, rows) =
                rk4_transition_state(q, w, &state, &META, nominal, torque, momentum, field, dt)
                    .unwrap();
            let centre = mean(q, w, &state);
            assert_eq!((q_next, w_next), centre);
            let f = |x: [f64; 4], v: [f64; 3], s: &[f64]| -> Vec<f64> {
                let (qn, wn) = mean(x, v, s);
                error(qn, wn, centre.0)
            };
            let mut columns: Vec<Vec<f64>> = Vec::new();
            for k in 0..3 {
                columns.push(richardson(|h| f(left(q, k, h), w, &state), 1e-3));
            }
            for k in 0..3 {
                columns.push(richardson(
                    |h| {
                        let mut v = w;
                        v[k] += h;
                        f(q, v, &state)
                    },
                    1e-4,
                ));
            }
            for k in 0..14 {
                let step = if (2..8).contains(&k) { 1e-2 } else { 0.1 };
                columns.push(richardson(
                    |h| {
                        let mut s = state.clone();
                        s[k] += h;
                        f(q, w, &s)
                    },
                    step * state[k].abs().max(0.01),
                ));
            }
            let expected = from_columns(&columns, 6);
            for i in 0..6 {
                assert_eq!(&rows[i * 20 + 6..i * 20 + 8], &[0.0, 0.0]);
            }
            check_blocks(
                &rows,
                &expected,
                6,
                &[(0, 3), (3, 3), (8, 6), (14, 3), (17, 3)],
            );
        }
    }
}

/// The unscented filters' held command noise (issue #926): the covariance a
/// prediction gains from control noise, `P+(sigma) - P+(0)`, is
/// `Gamma diag(sigma^2) Gamma^T` with `Gamma = d x+ / d commands` of the step
/// the prior mean takes, differenced here from `propagate`. The plain filters
/// predict the model as configured, the augmented ones with their parameters
/// substituted (the batched UKF predicts with the sequential UKF's
/// prediction). Each column of the reference is good to `TOLERANCE` of its
/// largest entry plus `ROUNDING`; the bound carries that through the product
/// and adds the rounding of the predicted covariance. The noise is large
/// against the prior so that the difference keeps its digits.
#[test]
fn unscented_filters_add_the_exact_command_noise() {
    /// `(q+, w+)` of a step with the commands `u`.
    type Step<'a> = &'a dyn Fn(&[f64]) -> ([f64; 4], [f64; 3]);
    const N: usize = 20;
    let psd: Mat3 = [[2e-9, 0.0, 0.0], [0.0, 3e-9, 0.0], [0.0, 0.0, 4e-9]];
    for (dt, angle, panels) in CONFIGS {
        for seed in 0..2 {
            let c = make_case(seed, dt, angle, panels);
            let u0 = c.inputs.commands.clone();
            let mut rng = Random::new(50 + seed);
            let sigma: Vec<f64> = (0..6)
                .map(|k| if k < 3 { 1e-4 } else { 0.5 } * rng.uniform(0.5, 1.5))
                .collect();
            let variance: Vec<f64> = sigma.iter().map(|s| s * s).collect();
            let model = |noisy: bool| -> ProcessModel {
                let mut model = c.model.clone();
                if noisy {
                    model.control_variance.clone_from(&variance);
                }
                model
            };
            // Gamma (6 x 6, row-major) of a step: `step(u) -> (q+, w+)`.
            let gamma = |step: Step| -> Vec<f64> {
                let reference = step(&u0).0;
                let columns: Vec<Vec<f64>> = (0..6)
                    .map(|j| {
                        richardson(
                            |h| {
                                let mut u = u0.clone();
                                u[j] += h;
                                let (qn, wn) = step(&u);
                                error(qn, wn, reference)
                            },
                            0.1 * u0[j].abs().max(1e-3),
                        )
                    })
                    .collect();
                from_columns(&columns, 6)
            };
            // `quiet`, `noisy`: P+ (n x n, row-major) without and with the noise.
            let check = |columns: &[f64], n: usize, quiet: &[f64], noisy: &[f64]| {
                let b: Vec<f64> = (0..6)
                    .map(|k| {
                        let scale = (0..6).map(|i| columns[i * 6 + k].abs()).fold(0.0, f64::max);
                        TOLERANCE * scale + ROUNDING
                    })
                    .collect();
                let reach: Vec<f64> = (0..n)
                    .map(|i| {
                        if i < 6 {
                            (0..6)
                                .map(|k| columns[i * 6 + k].abs() * variance[k] * b[k])
                                .sum()
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let floor: f64 = (0..6).map(|k| variance[k] * b[k] * b[k]).sum();
                for i in 0..n {
                    for j in 0..n {
                        let expected: f64 = if i < 6 && j < 6 {
                            (0..6)
                                .map(|k| columns[i * 6 + k] * variance[k] * columns[j * 6 + k])
                                .sum()
                        } else {
                            0.0
                        };
                        let spread = (noisy[i * n + i] * noisy[j * n + j]).sqrt();
                        let bound = reach[i]
                            + reach[j]
                            + if i < 6 && j < 6 { floor } else { 0.0 }
                            + 256.0 * f64::EPSILON * spread;
                        let held = noisy[i * n + j] - quiet[i * n + j];
                        assert!(
                            (held - expected).abs() < bound,
                            "({i}, {j}): {held:e} against {expected:e}, bound {bound:e}"
                        );
                        if i == j && i < 6 {
                            assert!(expected > 0.0);
                        }
                    }
                }
            };
            let agree = |a: &[f64], b: &[f64]| {
                let scale = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let diff = a
                    .iter()
                    .zip(b)
                    .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
                assert!(diff < 1e-12 * scale, "difference {diff:e}, scale {scale:e}");
            };

            // Plain filters: the model as configured.
            let plain = gamma(&|u| {
                let mut inputs = c.inputs.clone();
                inputs.commands = u.to_vec();
                propagate_steps(c.q, c.w, &c.model, &inputs, dt, substeps(c.w, dt)).unwrap()
            });
            let mut prior: Mat6 = [[0.0; 6]; 6];
            for (i, row) in prior.iter_mut().enumerate() {
                row[i] = 1e-10;
            }
            let flat = |p: Mat6| -> Vec<f64> { p.iter().flatten().copied().collect() };
            let ukf = |noisy: bool| {
                let (_, _, p) = attitude_sequential_ukf::predict_dynamics(
                    c.q,
                    c.w,
                    prior,
                    psd,
                    dt,
                    1.0,
                    2.0,
                    0.0,
                    &model(noisy),
                    &c.inputs,
                )
                .unwrap();
                flat(p)
            };
            let srukf = |noisy: bool| {
                let (_, _, p) = attitude_sequential_srukf::predict_dynamics(
                    c.q,
                    c.w,
                    prior,
                    psd,
                    dt,
                    1.0,
                    2.0,
                    0.0,
                    &model(noisy),
                    &c.inputs,
                )
                .unwrap();
                flat(p)
            };
            let (full, root) = (ukf(true), srukf(true));
            check(&plain, 6, &ukf(false), &full);
            check(&plain, 6, &srukf(false), &root);
            // The square-root form folds the same noise into its QR.
            agree(&root, &full);

            // Augmented filters: the parameters at their mean.
            let augmented = gamma(&|u| c.propagate_with(c.q, c.w, u, &c.state, dt, 0));
            let predict = |noisy: bool, square_root: bool| -> Vec<f64> {
                let mut covariance = vec![0.0; N * N];
                for i in 0..N {
                    covariance[i * N + i] = 1e-10;
                }
                let mut runtime = AugmentedRuntimeState {
                    quaternion: c.q,
                    rate: c.w,
                    aug_state: c.state.clone(),
                    covariance,
                    n_total: N,
                    acceleration_psd: psd,
                    aug_psd: vec![0.0; 14],
                    aug_meta: META,
                    sensor_bias_map: Vec::new(),
                    nominal_inertia: c.model.inertia,
                };
                let model = model(noisy);
                AugmentedProcess::new(&model, c.inputs.clone(), META)
                    .predict_ukf(&mut runtime, dt, [1.0, 2.0, 3.0 - N as f64], square_root)
                    .unwrap();
                runtime.covariance
            };
            let (full, root) = (predict(true, false), predict(true, true));
            check(&augmented, N, &predict(false, false), &full);
            check(&augmented, N, &predict(false, true), &root);
            agree(&root, &full);
        }
    }
}
