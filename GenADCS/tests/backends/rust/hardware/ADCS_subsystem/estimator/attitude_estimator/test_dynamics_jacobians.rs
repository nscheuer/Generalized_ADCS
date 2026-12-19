//! Analytic dynamics Jacobians of the attitude filters (issue #882, S4, S6,
//! S8) against Richardson-extrapolated central differences.
//!
//! S4: the process model's `d(wdot)/d(dtheta)` in the left error
//! `q_true = Exp(dtheta) q` for every modelled torque (magnetorquer,
//! residual dipole, gravity gradient, drag, SRP in and out of eclipse, mixed
//! with wheels and thruster), with `d(wdot)/dw`. S6: `AugmentedProcess`
//! parameter columns (biases, inertia with and without gravity gradient,
//! dipole, external torque). S8: the standalone augmented prediction.
//!
//! The reference differences the native acceleration with steps h, h/2,
//! h/4 and removes the h^2 and h^4 error terms (h = 1e-2 rad for attitude,
//! 1e-3 for rates, 1e-3 of the entry and at least 1e-4 for parameters):
//! about 11 correct digits here. Tolerance: 1e-9 of the largest entry of
//! each block. Random attitudes keep every drag and SRP panel 0.05 from
//! grazing incidence; the switch itself is checked separately.

use super::augmented_attitude_mekf::{omega_dot, omega_dot_jacobian, AugmentedMeta};
use super::augmented_process::AugmentedProcess;
use super::base::Mat3;
use super::process_model::{
    ProcessInputs, ProcessModel, DRAG, ENVIRONMENT_SIZE, GRAVITY_GRADIENT, RESIDUAL_DIPOLE, SRP,
    THRUSTER,
};
use math_native::{matmul3, qmul, qnormalize_unchecked, quat_to_mat3, rotvec_to_quat, skew3};

const TOLERANCE: f64 = 1e-9;
const MU: f64 = 3.986004418e14;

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

fn apply(m: Mat3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| dot(m[i], v))
}

/// Richardson-extrapolated central difference of `f` along one direction.
fn richardson(f: impl Fn(f64) -> [f64; 3], h: f64) -> [f64; 3] {
    let central = |s: f64| -> [f64; 3] {
        let (p, m) = (f(s), f(-s));
        std::array::from_fn(|i| (p[i] - m[i]) / (2.0 * s))
    };
    let (d1, d2, d3) = (central(h), central(h / 2.0), central(h / 4.0));
    std::array::from_fn(|i| {
        let r1 = (4.0 * d2[i] - d1[i]) / 3.0;
        let r2 = (4.0 * d3[i] - d2[i]) / 3.0;
        (16.0 * r2 - r1) / 15.0
    })
}

/// Angular acceleration as a function of attitude, rate and augmented state.
type RateFn<'a> = &'a dyn Fn([f64; 4], [f64; 3], &[f64]) -> [f64; 3];

/// Numerical `[d/d dtheta, d/d w, d/d state]` (3 rows, row-major) of `rate`.
fn numerical(rate: RateFn<'_>, q: [f64; 4], w: [f64; 3], state: &[f64]) -> Vec<f64> {
    let cols = 6 + state.len();
    let mut result = vec![0.0; 3 * cols];
    let mut put = |c: usize, column: [f64; 3]| {
        for i in 0..3 {
            result[i * cols + c] = column[i];
        }
    };
    for j in 0..3 {
        put(
            j,
            richardson(
                |s| {
                    let mut e = [0.0; 3];
                    e[j] = s;
                    rate(qmul(rotvec_to_quat(e), q), w, state)
                },
                1e-2,
            ),
        );
        put(
            3 + j,
            richardson(
                |s| {
                    let mut v = w;
                    v[j] += s;
                    rate(q, v, state)
                },
                1e-3,
            ),
        );
    }
    for j in 0..state.len() {
        put(
            6 + j,
            richardson(
                |s| {
                    let mut x = state.to_vec();
                    x[j] += s;
                    rate(q, w, &x)
                },
                1e-3 * state[j].abs().max(0.1),
            ),
        );
    }
    result
}

/// Largest difference over the largest reference entry in `columns`.
fn block_error(actual: &[f64], expected: &[f64], cols: usize, first: usize, width: usize) -> f64 {
    let (mut error, mut scale) = (0.0_f64, 0.0_f64);
    for i in 0..3 {
        for c in first..first + width {
            error = error.max((actual[i * cols + c] - expected[i * cols + c]).abs());
            scale = scale.max(expected[i * cols + c].abs());
        }
    }
    if scale > 0.0 {
        error / scale
    } else {
        error
    }
}

fn check_blocks(actual: &[f64], expected: &[f64], meta: &AugmentedMeta) {
    let cols = 6 + meta.n_aug;
    let mut blocks = vec![("attitude", 0, 3), ("rate", 3, 3)];
    if meta.n_bias > 0 {
        blocks.push(("bias", 6, meta.n_bias));
    }
    if meta.estimate_inertia {
        blocks.push(("inertia", 6 + meta.idx_inertia, 6));
    }
    if meta.estimate_residual_dipole {
        blocks.push(("dipole", 6 + meta.idx_dipole, 3));
    }
    if meta.estimate_external_torque {
        blocks.push(("torque", 6 + meta.idx_torque, 3));
    }
    for (name, first, width) in blocks {
        let error = block_error(actual, expected, cols, first, width);
        assert!(error < TOLERANCE, "{name} block: relative error {error:e}");
    }
}

fn layout(n_bias: usize, inertia: bool, dipole: bool, torque: bool) -> AugmentedMeta {
    let mut index = n_bias;
    let mut take = |on: bool, width: usize| {
        let start = index;
        if on {
            index += width;
        }
        if on {
            start
        } else {
            0
        }
    };
    let idx_inertia = take(inertia, 6);
    let idx_dipole = take(dipole, 3);
    let idx_torque = take(torque, 3);
    AugmentedMeta {
        n_bias,
        estimate_inertia: inertia,
        idx_inertia,
        estimate_residual_dipole: dipole,
        idx_dipole,
        estimate_external_torque: torque,
        idx_torque,
        n_aug: index,
    }
}

struct Disturbance {
    name: &'static str,
    flags: u32,
    magnetorquers: bool,
    wheels: bool,
    illumination: f64,
}

const DISTURBANCES: [Disturbance; 9] = [
    Disturbance {
        name: "magnetorquer",
        flags: 0,
        magnetorquers: true,
        wheels: false,
        illumination: 1.0,
    },
    Disturbance {
        name: "residual_dipole",
        flags: RESIDUAL_DIPOLE,
        magnetorquers: false,
        wheels: false,
        illumination: 1.0,
    },
    Disturbance {
        name: "gravity_gradient",
        flags: GRAVITY_GRADIENT,
        magnetorquers: false,
        wheels: false,
        illumination: 1.0,
    },
    Disturbance {
        name: "drag",
        flags: DRAG,
        magnetorquers: false,
        wheels: false,
        illumination: 1.0,
    },
    Disturbance {
        name: "srp",
        flags: SRP,
        magnetorquers: false,
        wheels: false,
        illumination: 1.0,
    },
    Disturbance {
        name: "srp_eclipse",
        flags: SRP,
        magnetorquers: false,
        wheels: false,
        illumination: 0.35,
    },
    Disturbance {
        name: "wheels",
        flags: 0,
        magnetorquers: false,
        wheels: true,
        illumination: 1.0,
    },
    Disturbance {
        name: "thruster",
        flags: THRUSTER,
        magnetorquers: false,
        wheels: false,
        illumination: 1.0,
    },
    Disturbance {
        name: "mixed",
        flags: GRAVITY_GRADIENT | RESIDUAL_DIPOLE | DRAG | SRP | THRUSTER,
        magnetorquers: true,
        wheels: true,
        illumination: 1.0,
    },
];

fn disturbance(name: &str) -> &'static Disturbance {
    DISTURBANCES.iter().find(|d| d.name == name).unwrap()
}

struct Case {
    model: ProcessModel,
    inputs: ProcessInputs,
    meta: AugmentedMeta,
    q: [f64; 4],
    w: [f64; 3],
    state: Vec<f64>,
    inertia: Mat3,
}

impl Case {
    fn process(&self) -> AugmentedProcess<'_> {
        AugmentedProcess::new(&self.model, self.inputs.clone(), self.meta)
    }
    fn rate(&self, q: [f64; 4], w: [f64; 3], state: &[f64]) -> [f64; 3] {
        self.process().acceleration(q, w, state).unwrap()
    }
    fn analytic(&self) -> Vec<f64> {
        let mut process = self.process();
        let columns = process
            .parameter_jacobian(self.q, self.w, &self.state)
            .unwrap();
        let (f, _) = process.error_jacobians(self.q, self.w).unwrap();
        let n = self.state.len();
        (0..3)
            .flat_map(|i| {
                let mut row = f[i + 3].to_vec();
                row.extend_from_slice(&columns[i * n..(i + 1) * n]);
                row
            })
            .collect()
    }
    fn reference(&self) -> Vec<f64> {
        numerical(&|q, w, s| self.rate(q, w, s), self.q, self.w, &self.state)
    }
    fn grazing(&self, q: [f64; 4]) -> bool {
        let rot = quat_to_mat3(q);
        let mut directions = vec![];
        if self.model.flags & DRAG != 0 {
            let v = [
                self.inputs.start[3],
                self.inputs.start[4],
                self.inputs.start[5],
            ];
            directions.push(apply(rot, v.map(|x| x / norm(v))));
        }
        if self.model.flags & SRP != 0 {
            let s: [f64; 3] =
                std::array::from_fn(|i| self.inputs.end[9 + i] - self.inputs.start[i]);
            directions.push(apply(rot, s.map(|x| x / norm(s))));
        }
        directions
            .iter()
            .any(|d| self.model.normals.iter().any(|n| dot(*n, *d).abs() < 0.05))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_model(
    flags: u32,
    inertia: Mat3,
    wheel_axes: Vec<[f64; 3]>,
    wheel_inertias: Vec<f64>,
    mtq_axes: Vec<[f64; 3]>,
    normals: Vec<[f64; 3]>,
    arms: Vec<[f64; 3]>,
    areas: Vec<f64>,
    drag: Vec<f64>,
    optical: Vec<[f64; 3]>,
    dipole: [f64; 3],
) -> ProcessModel {
    let noise = vec![0.0; wheel_axes.len() + mtq_axes.len()];
    ProcessModel::new(
        flags,
        inertia,
        wheel_axes,
        wheel_inertias,
        mtq_axes,
        &noise,
        normals,
        arms,
        areas,
        drag,
        optical,
        dipole,
        MU,
    )
    .unwrap()
}

fn make_case(d: &Disturbance, seed: u64, meta: AugmentedMeta) -> Case {
    let mut rng = Random::new(seed);
    let mut inertia = [[0.0; 3]; 3];
    for (i, row) in inertia.iter_mut().enumerate() {
        row[i] = rng.uniform(0.05, 0.2);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let v = rng.uniform(-0.005, 0.005);
        inertia[i][j] = v;
        inertia[j][i] = v;
    }
    let n_w = if d.wheels { 3 } else { 0 };
    let wheel_axes: Vec<[f64; 3]> = (0..n_w).map(|_| rng.unit()).collect();
    let wheel_inertias: Vec<f64> = (0..n_w).map(|_| rng.uniform(1e-5, 1e-4)).collect();
    let mtq_axes: Vec<[f64; 3]> = if d.magnetorquers {
        vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    } else {
        vec![]
    };
    let panels = 6;
    let normals: Vec<[f64; 3]> = (0..panels).map(|_| rng.unit()).collect();
    let arms: Vec<[f64; 3]> = (0..panels).map(|_| rng.vector(0.1)).collect();
    let areas: Vec<f64> = (0..panels).map(|_| rng.uniform(0.01, 0.1)).collect();
    let drag: Vec<f64> = (0..panels).map(|_| rng.uniform(1.8, 2.6)).collect();
    let optical: Vec<[f64; 3]> = (0..panels)
        .map(|_| {
            let o = [rng.uniform01(), rng.uniform01(), rng.uniform01()];
            let total = o[0] + o[1] + o[2];
            o.map(|x| x / total)
        })
        .collect();
    let dipole = rng.vector(0.02);
    let mut commands: Vec<f64> = (0..n_w).map(|_| 1e-4 * rng.normal()).collect();
    commands.extend((0..mtq_axes.len()).map(|_| 0.2 * rng.normal()));
    let momentum: Vec<f64> = (0..n_w).map(|_| 1e-2 * rng.normal()).collect();
    let (mut start, mut end) = ([0.0; ENVIRONMENT_SIZE], [0.0; ENVIRONMENT_SIZE]);
    let position = rng.unit().map(|x| 7.0e6 * x);
    let shift = rng.unit();
    let flow = rng.unit();
    let field = rng.vector(3e-5);
    let field_change = rng.vector(1e-7);
    let sun = rng.unit();
    for i in 0..3 {
        start[i] = position[i];
        end[i] = position[i] + 7.5e3 * shift[i];
        start[3 + i] = 7.6e3 * flow[i];
        end[3 + i] = start[3 + i];
        start[6 + i] = field[i];
        end[6 + i] = field[i] + field_change[i];
        end[9 + i] = 1.496e11 * sun[i];
    }
    end[12] = 1e-11;
    end[13] = d.illumination;
    let thrust = rng.vector(1e-5);
    end[14..17].copy_from_slice(&thrust);
    let mut state: Vec<f64> = (0..meta.n_aug).map(|_| 0.01 * rng.normal()).collect();
    if meta.estimate_inertia {
        let s = rng.uniform(0.9, 1.1);
        let j = inertia;
        let values = [j[0][0], j[1][1], j[2][2], j[0][1], j[0][2], j[1][2]];
        for (k, v) in values.iter().enumerate() {
            state[meta.idx_inertia + k] = s * v;
        }
    }
    if meta.estimate_external_torque {
        let t = rng.vector(1e-5);
        state[meta.idx_torque..meta.idx_torque + 3].copy_from_slice(&t);
    }
    let w = rng.vector(0.01);
    let model = build_model(
        d.flags,
        inertia,
        wheel_axes,
        wheel_inertias,
        mtq_axes,
        normals,
        arms,
        areas,
        drag,
        optical,
        dipole,
    );
    let mut case = Case {
        model,
        inputs: ProcessInputs {
            commands,
            momentum,
            start,
            end,
        },
        meta,
        q: [1.0, 0.0, 0.0, 0.0],
        w,
        state,
        inertia,
    };
    loop {
        let q = rng.quaternion();
        if !case.grazing(q) {
            case.q = q;
            return case;
        }
    }
}

#[test]
fn torque_attitude_and_rate_blocks() {
    for d in &DISTURBANCES {
        for seed in 0..8 {
            let case = make_case(d, seed, layout(0, false, false, false));
            let analytic = case.analytic();
            let attitude = (0..3)
                .flat_map(|i| analytic[i * 6..i * 6 + 3].to_vec())
                .fold(0.0_f64, |a, x| a.max(x.abs()));
            if d.name == "wheels" || d.name == "thruster" {
                assert_eq!(attitude, 0.0, "{}", d.name);
            } else {
                assert!(attitude > 0.0, "{}", d.name);
            }
            check_blocks(&analytic, &case.reference(), &case.meta);
        }
    }
}

#[test]
fn parameter_columns() {
    let configs = [
        (layout(3, false, false, false), "mixed"),
        (layout(0, true, false, false), "wheels"),
        (layout(0, true, false, false), "gravity_gradient"),
        (layout(0, false, true, false), "magnetorquer"),
        (layout(0, false, false, true), "thruster"),
        (layout(2, true, true, true), "mixed"),
    ];
    for (meta, name) in configs {
        for seed in 0..8 {
            let case = make_case(disturbance(name), seed, meta);
            let analytic = case.analytic();
            let cols = 6 + meta.n_aug;
            for i in 0..3 {
                for c in 6..6 + meta.n_bias {
                    assert_eq!(analytic[i * cols + c], 0.0);
                }
            }
            check_blocks(&analytic, &case.reference(), &case.meta);
        }
    }
}

/// One panel with normal +x at `n . u = incidence` and the identity attitude.
// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn switching_case(drag: bool, incidence: f64) -> Case {
    let mut case = make_case(
        disturbance(if drag { "drag" } else { "srp" }),
        3,
        layout(0, false, false, false),
    );
    let m = &case.model;
    case.model = build_model(
        m.flags,
        case.inertia,
        vec![],
        vec![],
        vec![],
        vec![[1.0, 0.0, 0.0]],
        vec![m.arms[0]],
        vec![m.areas[0]],
        vec![m.drag_coefficients[0]],
        vec![m.optical_coefficients[0]],
        m.dipole,
    );
    case.q = [1.0, 0.0, 0.0, 0.0];
    let side = (1.0 - incidence * incidence).sqrt();
    let direction = [incidence, 0.6 * side, 0.8 * side];
    for i in 0..3 {
        if drag {
            case.inputs.start[3 + i] = 7.6e3 * direction[i];
            case.inputs.end[3 + i] = 7.6e3 * direction[i];
        } else {
            case.inputs.end[9 + i] = case.inputs.start[i] + 1.496e11 * direction[i];
        }
    }
    case
}

fn attitude_block(analytic: &[f64]) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| analytic[i * 6 + j]))
}

fn max_abs(m: Mat3) -> f64 {
    m.iter().flatten().fold(0.0_f64, |a, x| a.max(x.abs()))
}

/// At grazing incidence the panel is off; just on the other side the
/// derivative has the panel's term with the cosine terms gone: drag
/// `-c u n^T`, SRP `-P A ((a + d) s n^T + (2 d / 3) n n^T)`. The torque is
/// continuous. Away from the switch each side matches its smooth branch.
#[test]
fn panel_switching() {
    for drag in [true, false] {
        let eps = 1e-9;
        let surface = switching_case(drag, 0.0);
        let off = switching_case(drag, -eps);
        let on = switching_case(drag, eps);
        let m = &surface.model;
        let normal = [1.0, 0.0, 0.0];
        let (u, d_force): ([f64; 3], Mat3) = if drag {
            let u = [
                surface.inputs.start[3],
                surface.inputs.start[4],
                surface.inputs.start[5],
            ];
            let c = 0.5 * surface.inputs.end[12] * m.areas[0] * m.drag_coefficients[0];
            (
                u,
                std::array::from_fn(|i| std::array::from_fn(|k| -c * u[i] * normal[k])),
            )
        } else {
            let delta: [f64; 3] =
                std::array::from_fn(|i| surface.inputs.end[9 + i] - surface.inputs.start[i]);
            let u = delta.map(|x| x / norm(delta));
            let ratio = 149_597_870_700.0 / norm(delta);
            let pressure = 1361.0 / 299_792_458.0 * ratio * ratio * surface.inputs.end[13];
            let [_, diffuse, absorbed] = m.optical_coefficients[0];
            let d_force = std::array::from_fn(|i| {
                std::array::from_fn(|k| {
                    -pressure
                        * m.areas[0]
                        * ((absorbed + diffuse) * u[i] * normal[k]
                            + 2.0 / 3.0 * diffuse * normal[i] * normal[k])
                })
            });
            (u, d_force)
        };
        let torque = matmul3(matmul3(skew3(m.arms[0]), d_force), skew3(u));
        let inverse = super::process_model::inverse3(surface.inertia).unwrap();
        let jump = matmul3(inverse, torque).map(|row| row.map(|x| -x));
        assert!(max_abs(jump) > 0.0);
        let (rate_on, rate_off) = (
            on.rate(on.q, on.w, &on.state),
            off.rate(off.q, off.w, &off.state),
        );
        let scale = rate_on.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
        for i in 0..3 {
            assert!((rate_on[i] - rate_off[i]).abs() < 1e-6 * scale);
        }
        let at_surface = attitude_block(&surface.analytic());
        let off_side = attitude_block(&off.analytic());
        let on_side = attitude_block(&on.analytic());
        let surface_gap: Mat3 =
            std::array::from_fn(|i| std::array::from_fn(|j| at_surface[i][j] - off_side[i][j]));
        assert!(max_abs(surface_gap) < 1e-6 * max_abs(jump));
        let error: Mat3 = std::array::from_fn(|i| {
            std::array::from_fn(|j| on_side[i][j] - off_side[i][j] - jump[i][j])
        });
        assert!(max_abs(error) < 1e-6 * max_abs(jump), "drag {drag}");
        for incidence in [-0.2, 0.2] {
            let case = switching_case(drag, incidence);
            check_blocks(&case.analytic(), &case.reference(), &case.meta);
        }
    }
}

#[test]
fn standalone_augmented_jacobian() {
    let configs = [
        (layout(3, false, false, true), true),
        (layout(0, true, false, false), true),
        (layout(0, false, true, false), true),
        (layout(0, false, true, false), false),
        (layout(2, true, true, true), true),
    ];
    for (meta, defined) in configs {
        for seed in 0..8 {
            let mut rng = Random::new(100 + seed);
            let mut state: Vec<f64> = (0..meta.n_aug).map(|_| 0.01 * rng.normal()).collect();
            let mut nominal = [[0.0; 3]; 3];
            for (i, row) in nominal.iter_mut().enumerate() {
                row[i] = rng.uniform(0.05, 0.2);
            }
            nominal[0][1] = 0.004;
            nominal[1][0] = 0.004;
            if meta.estimate_inertia {
                let s = rng.uniform(0.9, 1.1);
                let n = nominal;
                let values = [n[0][0], n[1][1], n[2][2], n[0][1], n[0][2], n[1][2]];
                for (k, v) in values.iter().enumerate() {
                    state[meta.idx_inertia + k] = s * v;
                }
            }
            if meta.estimate_external_torque {
                let t = rng.vector(1e-5);
                state[meta.idx_torque..meta.idx_torque + 3].copy_from_slice(&t);
            }
            let q = rng.quaternion();
            let (w, torque, h) = (rng.vector(0.01), rng.vector(1e-5), rng.vector(1e-2));
            let field = if defined {
                rng.vector(3e-5)
            } else {
                [f64::NAN; 3]
            };
            let analytic =
                omega_dot_jacobian(q, w, &state, &meta, nominal, torque, h, field).unwrap();
            let expected = numerical(
                &|x, v, s| omega_dot(x, v, s, &meta, nominal, torque, h, field).unwrap(),
                q,
                w,
                &state,
            );
            let cols = 6 + meta.n_aug;
            for i in 0..3 {
                for c in 6..6 + meta.n_bias {
                    assert_eq!(analytic[i * cols + c], 0.0);
                }
                if !defined {
                    for c in 0..3 {
                        assert_eq!(analytic[i * cols + c], 0.0);
                    }
                }
            }
            check_blocks(&analytic, &expected, &meta);
        }
    }
}
