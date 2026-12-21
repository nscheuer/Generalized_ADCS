//! Estimator-side rigid-body process model for the plain attitude filters.
//!
//! The plain filters (EKF, MEKF, sequential/batched UKF, SRUKF) propagate
//! their mean by default using nominal inertia, the commanded wheel
//! torques and magnetorquer dipoles held over the step, wheel momentum from
//! the selected telemetry source, and the configured disturbance torques.
//! The linearised filters (EKF, MEKF, augmented MEKF) propagate covariance
//! with the exact derivative of the RK4 step the mean takes
//! ([`propagate_sensitivity`]): the transition, the held-command columns and
//! the augmented-parameter columns. The angular-acceleration noise is the Van
//! Loan discretization of the continuous left-error Jacobian at the prior
//! mean (analytic in every block, including the attitude derivative of the
//! disturbance torques); the held actuator noise enters through the exact
//! command columns. The UKFs propagate sigma points over the state and add
//! the same two terms ([`discrete_noise`]): the Van Loan noise and the held
//! actuator noise through the exact command columns of the prior mean's step
//! (Markley and Crassidis 2014, doi:10.1007/978-1-4939-0802-8; Van Loan 1978,
//! doi:10.1109/TAC.1978.1101743).
//!
//! Environment layout (`ENVIRONMENT_SIZE`, inertial frame): `[0..3]`
//! position [m], `[3..6]` velocity relative to the atmosphere [m/s], `[6..9]`
//! magnetic field [T] (NaN without a field model), `[9..12]` Sun position [m],
//! `[12]` density [kg/m^3], `[13]` illumination, `[14..17]` thruster torque in
//! body axes [N m]. Position, relative velocity and field are interpolated
//! linearly over the step; the rest is held at the end value.

use super::augmented_attitude_mekf::{build_inertia, AugmentedMeta};
use super::base::{Mat3, Mat6};
use crate::runtime_codes::{
    SATURATION_AS_REPORTED, SATURATION_CENSORED, SATURATION_DISCARD, SATURATION_INFLATE,
};
use math_native::matrix_exponential::van_loan_discretize;
use math_native::{
    cross3, dot3, matmul3, quaternion_derivative_native as quaternion_derivative, skew3 as skew,
};
use math_native::{mv3 as mul3v, qnormalize_unchecked as normalize};
use nalgebra::Matrix3;

pub const ENVIRONMENT_SIZE: usize = 17;
pub const DISTURBANCE_TORQUES: [&str; 5] =
    ["gravity_gradient", "residual_dipole", "drag", "srp", "thruster"];
pub const GRAVITY_GRADIENT: u32 = 1;
pub const RESIDUAL_DIPOLE: u32 = 2;
pub const DRAG: u32 = 4;
pub const SRP: u32 = 8;
pub const THRUSTER: u32 = 16;
/// Rotation [rad] per RK4 substep in [`propagate`].
pub const MAX_SUBSTEP_ANGLE: f64 = 0.1;
pub const MAX_SUBSTEPS: usize = 1000;
const SOLAR_FLUX: f64 = 1361.0;
const SPEED_OF_LIGHT: f64 = 299_792_458.0;
const ASTRONOMICAL_UNIT: f64 = 149_597_870_700.0;

fn positive_definite(j: Mat3) -> bool {
    let matrix = Matrix3::from_fn(|i, k| j[i][k]);
    if !matrix.iter().all(|x| x.is_finite()) {
        return false;
    }
    // A singular pivot can round upward. Use the covariance roundoff scale.
    let tol = 64.0 * 3.0 * f64::EPSILON;
    matrix.cholesky().is_some_and(|factor| {
        let l = factor.l();
        (0..3).all(|i| l[(i, i)].powi(2) > tol * j[i][i])
    })
}

/// Use the handoff relative Frobenius tolerance, then test the tensor we store.
fn validated_inertia(mut j: Mat3) -> Result<Mat3, &'static str> {
    const ERROR: &str = "inertia must be a finite symmetric positive definite 3x3 matrix";
    let matrix = Matrix3::from_fn(|i, k| j[i][k]);
    let scale = matrix.amax();
    if !matrix.iter().all(|x| x.is_finite()) || scale == 0.0 {
        return Err(ERROR);
    }
    let scaled = matrix / scale;
    if (scaled - scaled.transpose()).norm() > 1e-8 * scaled.norm() {
        return Err(ERROR);
    }
    for i in 0..3 {
        for k in 0..i {
            let mean = 0.5 * j[i][k] + 0.5 * j[k][i];
            j[i][k] = mean;
            j[k][i] = mean;
        }
    }
    if !positive_definite(j) {
        return Err(ERROR);
    }
    Ok(j)
}

/// How the plain filters propagate their mean between sensor ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Propagation {
    /// Rigid-body dynamics of the estimator model (default).
    #[default]
    Dynamics,
    /// Constant body rate with white angular acceleration.
    ConstantRate,
}

impl Propagation {
    pub fn parse(name: &str) -> Result<Self, &'static str> {
        match name {
            "dynamics" => Ok(Self::Dynamics),
            "constant_rate" => Ok(Self::ConstantRate),
            _ => Err("propagation must be 'dynamics' or 'constant_rate'"),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Dynamics => "dynamics",
            Self::ConstantRate => "constant_rate",
        }
    }
}

/// Gyroscope and magnetometer measurements share one policy per estimator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaturationSettings {
    pub name: &'static str,
    pub code: u8,
    pub inflation: Option<f64>,
}

impl Default for SaturationSettings {
    fn default() -> Self {
        Self {
            name: "discard",
            code: SATURATION_DISCARD,
            inflation: None,
        }
    }
}

impl SaturationSettings {
    pub fn new(policy: &str, inflation: Option<f64>) -> Result<Self, &'static str> {
        let (name, code) = match policy {
            "as_reported" => ("as_reported", SATURATION_AS_REPORTED),
            "discard" => ("discard", SATURATION_DISCARD),
            "censored" => ("censored", SATURATION_CENSORED),
            "inflate" => ("inflate", SATURATION_INFLATE),
            _ => {
                return Err(
                    "saturation_policy must be one of ('as_reported', 'discard', 'censored', 'inflate')",
                )
            }
        };
        if policy == "inflate" {
            if !inflation.is_some_and(|v| v.is_finite() && v > 1.) {
                return Err("saturation_inflation must be finite and greater than 1 for inflate");
            }
        } else if inflation.is_some() {
            return Err("saturation_inflation requires saturation_policy='inflate'");
        }
        Ok(Self {
            name,
            code,
            inflation,
        })
    }
}

/// User options shared by the plain filters.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PropagationOptions {
    pub saturation: SaturationSettings,
    pub propagation: Propagation,
    /// Estimator inertia including wheel rotors; `None` uses the satellite's.
    pub inertia: Option<Mat3>,
    pub disturbance_torques: Vec<String>,
    /// One-sigma command noise, wheels then magnetorquers; `None` uses each
    /// actuator's `noise`.
    pub control_noise: Option<Vec<f64>>,
}

impl PropagationOptions {
    pub fn new(
        propagation: &str,
        inertia: Option<Mat3>,
        disturbance_torques: Vec<String>,
        control_noise: Option<Vec<f64>>,
    ) -> Result<Self, &'static str> {
        let propagation = Propagation::parse(propagation)?;
        let inertia = inertia.map(validated_inertia).transpose()?;
        for (k, name) in disturbance_torques.iter().enumerate() {
            if !DISTURBANCE_TORQUES.contains(&name.as_str())
                || disturbance_torques[..k].contains(name)
            {
                return Err(
                    "disturbance_torques must be distinct names from gravity_gradient, residual_dipole, drag, srp, thruster",
                );
            }
        }
        if let Some(noise) = &control_noise {
            if noise.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err("control_noise must be a finite nonnegative 1-D array");
            }
        }
        Ok(Self {
            saturation: SaturationSettings::default(),
            propagation,
            inertia,
            disturbance_torques,
            control_noise,
        })
    }

    pub fn flags(&self) -> u32 {
        self.disturbance_torques
            .iter()
            .filter_map(|name| DISTURBANCE_TORQUES.iter().position(|d| *d == name.as_str()))
            .fold(0, |acc, k| acc | (1 << k))
    }
}

/// Numeric estimator dynamics model for one simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessModel {
    pub flags: u32,
    pub inertia: Mat3,
    pub inverse_bus: Mat3,
    pub wheel_axes: Vec<[f64; 3]>,
    pub wheel_inertias: Vec<f64>,
    pub mtq_axes: Vec<[f64; 3]>,
    pub control_variance: Vec<f64>,
    pub normals: Vec<[f64; 3]>,
    pub arms: Vec<[f64; 3]>,
    pub areas: Vec<f64>,
    pub drag_coefficients: Vec<f64>,
    pub optical_coefficients: Vec<[f64; 3]>,
    pub dipole: [f64; 3],
    pub mu: f64,
    memory: Option<([f64; ENVIRONMENT_SIZE], Vec<f64>)>,
}

/// Inputs of one prediction interval.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessInputs {
    /// Wheel torques [N m] then magnetorquer dipoles [A m^2], held over the step.
    pub commands: Vec<f64>,
    /// Wheel momentum at the start of the step [N m s].
    pub momentum: Vec<f64>,
    pub start: [f64; ENVIRONMENT_SIZE],
    pub end: [f64; ENVIRONMENT_SIZE],
}

impl ProcessModel {
    pub fn new(
        flags: u32,
        inertia: Mat3,
        wheel_axes: Vec<[f64; 3]>,
        wheel_inertias: Vec<f64>,
        mtq_axes: Vec<[f64; 3]>,
        control_noise: &[f64],
        normals: Vec<[f64; 3]>,
        arms: Vec<[f64; 3]>,
        areas: Vec<f64>,
        drag_coefficients: Vec<f64>,
        optical_coefficients: Vec<[f64; 3]>,
        dipole: [f64; 3],
        mu: f64,
    ) -> Result<Self, &'static str> {
        if wheel_axes.len() != wheel_inertias.len() {
            return Err("wheel axes and inertias must have matching lengths");
        }
        if control_noise.len() != wheel_axes.len() + mtq_axes.len() {
            return Err("control_noise needs one entry per reaction wheel then per magnetorquer");
        }
        let inertia = validated_inertia(inertia)?;
        let mut bus = inertia;
        for (axis, &j) in wheel_axes.iter().zip(&wheel_inertias) {
            for r in 0..3 {
                for c in 0..3 {
                    bus[r][c] -= j * axis[r] * axis[c];
                }
            }
        }
        if !positive_definite(bus) {
            return Err("estimator inertia excluding wheel rotors must be positive definite");
        }
        Ok(Self {
            flags,
            inertia,
            inverse_bus: inverse3(bus).ok_or("estimator bus inertia is singular")?,
            wheel_axes,
            wheel_inertias,
            mtq_axes,
            control_variance: control_noise.iter().map(|x| x * x).collect(),
            normals,
            arms,
            areas,
            drag_coefficients,
            optical_coefficients,
            dipole,
            mu,
            memory: None,
        })
    }

    /// Return the inputs of the step ending now and remember its end values.
    ///
    /// The first call uses the current values at both ends, which is exact for
    /// the zero-length first prediction.
    pub fn advance(
        &mut self,
        environment: [f64; ENVIRONMENT_SIZE],
        commands: Vec<f64>,
        momentum: Vec<f64>,
    ) -> ProcessInputs {
        let (start, start_momentum) = match self.memory.take() {
            Some((env, h)) => (env, h),
            None => (environment, momentum.clone()),
        };
        self.memory = Some((environment, momentum));
        ProcessInputs {
            commands,
            momentum: start_momentum,
            start,
            end: environment,
        }
    }

    /// Start the next step from the wheel momentum predicted at the end of
    /// this one: `h_i - u_i dt - J_r,i a_i . (w_end - w_start)`. Use it where
    /// a step ends without a new wheel reading.
    pub fn carry_momentum(&mut self, inputs: &ProcessInputs, dt: f64, rate_change: [f64; 3]) {
        if let Some((_, momentum)) = self.memory.as_mut() {
            for (i, h) in momentum.iter_mut().enumerate() {
                let a = self.wheel_axes[i];
                let reaction =
                    a[0] * rate_change[0] + a[1] * rate_change[1] + a[2] * rate_change[2];
                *h = inputs.momentum[i]
                    - inputs.commands[i] * dt
                    - self.wheel_inertias[i] * reaction;
            }
        }
    }
}

/// Environment entries `[k..k + 3]` at `t0 + s dt`, linear between the ends.
pub(crate) fn interp(
    start: &[f64; ENVIRONMENT_SIZE],
    end: &[f64; ENVIRONMENT_SIZE],
    k: usize,
    s: f64,
) -> [f64; 3] {
    std::array::from_fn(|i| (1.0 - s) * start[k + i] + s * end[k + i])
}

/// Actuator plus modelled disturbance torque [N m] at `t0 + fraction dt`.
///
/// Gravity gradient requires a nonzero radius at the sampled fraction.
pub fn body_torque(
    q: [f64; 4],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    fraction: f64,
) -> Result<[f64; 3], &'static str> {
    let n_w = model.wheel_axes.len();
    let rot = dcm(q);
    let mut torque = [0.0; 3];
    for (axis, &u) in model.wheel_axes.iter().zip(&inputs.commands) {
        torque = add3(torque, scale3(*axis, u));
    }
    if !model.mtq_axes.is_empty() || model.flags & RESIDUAL_DIPOLE != 0 {
        let field = interp(&inputs.start, &inputs.end, 6, fraction);
        if field.iter().all(|x| x.is_finite()) {
            let field_b = mul3v(rot, field);
            if !model.mtq_axes.is_empty() {
                let mut dipole = [0.0; 3];
                for (j, axis) in model.mtq_axes.iter().enumerate() {
                    dipole = add3(dipole, scale3(*axis, inputs.commands[n_w + j]));
                }
                torque = add3(torque, cross3(dipole, field_b));
            }
            if model.flags & RESIDUAL_DIPOLE != 0 {
                torque = add3(torque, cross3(model.dipole, field_b));
            }
        }
    }
    if model.flags & GRAVITY_GRADIENT != 0 {
        let position = interp(&inputs.start, &inputs.end, 0, fraction);
        let r = norm3(position);
        if r == 0.0 {
            return Err("gravity gradient is undefined at the body's centre");
        }
        if r > 0.0 {
            let radial = mul3v(rot, scale3(position, 1.0 / r));
            torque = add3(
                torque,
                scale3(cross3(radial, mul3v(model.inertia, radial)), 3.0 * model.mu / r.powi(3)),
            );
        }
    }
    if model.flags & DRAG != 0 {
        let density = inputs.end[12];
        let v = mul3v(rot, interp(&inputs.start, &inputs.end, 3, fraction));
        let speed = norm3(v);
        if speed > 0.0 && density > 0.0 {
            for i in 0..model.areas.len() {
                let incidence = dot3(model.normals[i], v) / speed;
                if incidence > 0.0 {
                    let panel = scale3(
                        v,
                        -0.5 * density * speed * model.areas[i] * model.drag_coefficients[i] * incidence,
                    );
                    torque = add3(torque, cross3(model.arms[i], panel));
                }
            }
        }
    }
    if model.flags & SRP != 0 {
        let position = interp(&inputs.start, &inputs.end, 0, fraction);
        let sun = [inputs.end[9], inputs.end[10], inputs.end[11]];
        let delta = sub3(sun, position);
        let distance = norm3(delta);
        if distance > 0.0 {
            let direction = mul3v(rot, scale3(delta, 1.0 / distance));
            let pressure = (SOLAR_FLUX / SPEED_OF_LIGHT)
                * (ASTRONOMICAL_UNIT / distance).powi(2)
                * inputs.end[13];
            for i in 0..model.areas.len() {
                let normal = model.normals[i];
                let cosine = dot3(normal, direction);
                if cosine > 0.0 {
                    let [spec, diff, abs] = model.optical_coefficients[i];
                    let panel = scale3(
                        add3(
                            scale3(direction, abs + diff),
                            scale3(normal, 2.0 * spec * cosine + 2.0 * diff / 3.0),
                        ),
                        -pressure * model.areas[i] * cosine,
                    );
                    torque = add3(torque, cross3(model.arms[i], panel));
                }
            }
        }
    }
    if model.flags & THRUSTER != 0 {
        torque = add3(torque, [inputs.end[14], inputs.end[15], inputs.end[16]]);
    }
    Ok(torque)
}

/// `d body_torque / d dtheta` (3x3) in the left error `q_true = Exp(dtheta) q`,
/// from `d(R(q) v)/d dtheta = -[R(q) v]x`: magnetic `-[m]x [B_b]x`; gravity
/// gradient `k ([r_b]x J - [J r_b]x)(-[r_b]x)`; per drag panel with
/// `n . v_b > 0`, `d f / d v_b = -c (v_b n^T + (n . v_b) I)`; per SRP panel with
/// `n . s_b > 0`, `d f / d s_b = -P A ((a + d)(s_b n^T + cos I) + (4 s cos + 2 d / 3) n n^T)`;
/// each panel torque `arm x f`. A panel exactly at zero incidence is off, as
/// in [`body_torque`].
pub fn body_torque_attitude_jacobian(
    q: [f64; 4],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    fraction: f64,
) -> Result<Mat3, &'static str> {
    let n_w = model.wheel_axes.len();
    let rot = dcm(q);
    let mut g = [[0.0; 3]; 3];
    let subtract = |g: &mut Mat3, product: Mat3| {
        for i in 0..3 {
            for j in 0..3 {
                g[i][j] -= product[i][j];
            }
        }
    };
    if !model.mtq_axes.is_empty() || model.flags & RESIDUAL_DIPOLE != 0 {
        let field = interp(&inputs.start, &inputs.end, 6, fraction);
        if field.iter().all(|x| x.is_finite()) {
            let mut moment = [0.0; 3];
            for (j, axis) in model.mtq_axes.iter().enumerate() {
                moment = add3(moment, scale3(*axis, inputs.commands[n_w + j]));
            }
            if model.flags & RESIDUAL_DIPOLE != 0 {
                moment = add3(moment, model.dipole);
            }
            subtract(&mut g, matmul3(skew(moment), skew(mul3v(rot, field))));
        }
    }
    if model.flags & GRAVITY_GRADIENT != 0 {
        let position = interp(&inputs.start, &inputs.end, 0, fraction);
        let r = norm3(position);
        if r == 0.0 {
            return Err("gravity gradient is undefined at the body's centre");
        }
        let radial = mul3v(rot, scale3(position, 1.0 / r));
        let scale = 3.0 * model.mu / r.powi(3);
        let left = matmul3(skew(radial), model.inertia);
        let right = skew(mul3v(model.inertia, radial));
        let difference: Mat3 =
            std::array::from_fn(|i| std::array::from_fn(|j| scale * (left[i][j] - right[i][j])));
        subtract(&mut g, matmul3(difference, skew(radial)));
    }
    if model.flags & DRAG != 0 {
        let density = inputs.end[12];
        let v = mul3v(rot, interp(&inputs.start, &inputs.end, 3, fraction));
        let speed = norm3(v);
        if speed > 0.0 && density > 0.0 {
            let rotated = skew(v);
            for i in 0..model.areas.len() {
                let normal = model.normals[i];
                let along = dot3(normal, v);
                if along / speed > 0.0 {
                    let c = 0.5 * density * model.areas[i] * model.drag_coefficients[i];
                    let d_force: Mat3 = std::array::from_fn(|r| {
                        std::array::from_fn(|k| {
                            -c * (v[r] * normal[k] + if r == k { along } else { 0.0 })
                        })
                    });
                    subtract(
                        &mut g,
                        matmul3(matmul3(skew(model.arms[i]), d_force), rotated),
                    );
                }
            }
        }
    }
    if model.flags & SRP != 0 {
        let position = interp(&inputs.start, &inputs.end, 0, fraction);
        let sun = [inputs.end[9], inputs.end[10], inputs.end[11]];
        let delta = sub3(sun, position);
        let distance = norm3(delta);
        if distance > 0.0 {
            let direction = mul3v(rot, scale3(delta, 1.0 / distance));
            let pressure = (SOLAR_FLUX / SPEED_OF_LIGHT)
                * (ASTRONOMICAL_UNIT / distance).powi(2)
                * inputs.end[13];
            let rotated = skew(direction);
            for i in 0..model.areas.len() {
                let normal = model.normals[i];
                let cosine = dot3(normal, direction);
                if cosine > 0.0 {
                    let [spec, diff, abs] = model.optical_coefficients[i];
                    let along = 4.0 * spec * cosine + 2.0 * diff / 3.0;
                    let d_force: Mat3 = std::array::from_fn(|r| {
                        std::array::from_fn(|k| {
                            -pressure
                                * model.areas[i]
                                * ((abs + diff)
                                    * (direction[r] * normal[k]
                                        + if r == k { cosine } else { 0.0 })
                                    + along * normal[r] * normal[k])
                        })
                    });
                    subtract(
                        &mut g,
                        matmul3(matmul3(skew(model.arms[i]), d_force), rotated),
                    );
                }
            }
        }
    }
    Ok(g)
}

/// `(wdot, hdot)`: `wdot = J_bus^-1 (tau - w x (J w + sum a_i h_i))`,
/// `hdot_i = -u_i - J_r,i a_i . wdot`, as the truth dynamics.
pub fn rates(
    q: [f64; 4],
    w: [f64; 3],
    h: &[f64],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    fraction: f64,
) -> Result<([f64; 3], Vec<f64>), &'static str> {
    let mut momentum = mul3v(model.inertia, w);
    for (axis, &hi) in model.wheel_axes.iter().zip(h) {
        momentum = add3(momentum, scale3(*axis, hi));
    }
    let torque = body_torque(q, model, inputs, fraction)?;
    let wdot = mul3v(model.inverse_bus, sub3(torque, cross3(w, momentum)));
    let hdot = model
        .wheel_axes
        .iter()
        .enumerate()
        .map(|(i, axis)| -inputs.commands[i] - model.wheel_inertias[i] * dot3(*axis, wdot))
        .collect();
    Ok((wdot, hdot))
}

/// Quaternion, body rate and wheel momentum `(q, w, h)` after a step.
pub type ProcessState = ([f64; 4], [f64; 3], Vec<f64>);

/// Normalized component RK4 of `(q, w, h)` over `dt`.
pub fn rk4_step(
    q: [f64; 4],
    w: [f64; 3],
    h: &[f64],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
) -> Result<ProcessState, &'static str> {
    rk4_span(q, w, h, model, inputs, dt, 0.0, 1.0)
}

/// One RK4 step over the interval fractions `[f0, f1]` of the inputs.
fn rk4_span(
    q: [f64; 4],
    w: [f64; 3],
    h: &[f64],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
    f0: f64,
    f1: f64,
) -> Result<ProcessState, &'static str> {
    let fm = 0.5 * (f0 + f1);
    let stage = |q: [f64; 4], w: [f64; 3], h: &[f64], s: f64| -> Result<_, &'static str> {
        let (wd, hd) = rates(q, w, h, model, inputs, s)?;
        Ok((quaternion_derivative(q, w), wd, hd))
    };
    let lin4 = |a: [f64; 4], b: [f64; 4], c: f64| -> [f64; 4] { std::array::from_fn(|i| a[i] + c * b[i]) };
    let lin3 = |a: [f64; 3], b: [f64; 3], c: f64| -> [f64; 3] { std::array::from_fn(|i| a[i] + c * b[i]) };
    let linv = |a: &[f64], b: &[f64], c: f64| -> Vec<f64> { a.iter().zip(b).map(|(x, y)| x + c * y).collect() };
    let (k1q, k1w, k1h) = stage(q, w, h, f0)?;
    let (k2q, k2w, k2h) = stage(
        normalize(lin4(q, k1q, 0.5 * dt)),
        lin3(w, k1w, 0.5 * dt),
        &linv(h, &k1h, 0.5 * dt),
        fm,
    )?;
    let (k3q, k3w, k3h) = stage(
        normalize(lin4(q, k2q, 0.5 * dt)),
        lin3(w, k2w, 0.5 * dt),
        &linv(h, &k2h, 0.5 * dt),
        fm,
    )?;
    let (k4q, k4w, k4h) = stage(
        normalize(lin4(q, k3q, dt)),
        lin3(w, k3w, dt),
        &linv(h, &k3h, dt),
        f1,
    )?;
    let c = dt / 6.0;
    let q_next = normalize(std::array::from_fn(|i| {
        q[i] + c * (k1q[i] + 2.0 * k2q[i] + 2.0 * k3q[i] + k4q[i])
    }));
    let w_next = std::array::from_fn(|i| w[i] + c * (k1w[i] + 2.0 * k2w[i] + 2.0 * k3w[i] + k4w[i]));
    let h_next = (0..h.len())
        .map(|i| h[i] + c * (k1h[i] + 2.0 * k2h[i] + 2.0 * k3h[i] + k4h[i]))
        .collect();
    Ok((q_next, w_next, h_next))
}

/// RK4 substeps so that each turns the body by at most `MAX_SUBSTEP_ANGLE`.
pub fn substeps(w: [f64; 3], dt: f64) -> usize {
    let angle = norm3(w) * dt;
    if !angle.is_finite() {
        return 1;
    }
    (angle / MAX_SUBSTEP_ANGLE).ceil().clamp(1.0, MAX_SUBSTEPS as f64) as usize
}

/// Mean propagation of `(q, w)` from the start-of-step wheel momentum, in
/// equal RK4 substeps of at most `MAX_SUBSTEP_ANGLE` rad of rotation.
pub fn propagate(
    q: [f64; 4],
    w: [f64; 3],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
) -> Result<([f64; 4], [f64; 3]), &'static str> {
    propagate_steps(q, w, model, inputs, dt, substeps(w, dt))
}

/// [`propagate`] with a fixed number of substeps.
pub fn propagate_steps(
    q: [f64; 4],
    w: [f64; 3],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
    steps: usize,
) -> Result<([f64; 4], [f64; 3]), &'static str> {
    let n = steps.max(1);
    let mut state = (q, w, inputs.momentum.clone());
    for k in 0..n {
        state = rk4_span(
            state.0,
            state.1,
            &state.2,
            model,
            inputs,
            dt / n as f64,
            k as f64 / n as f64,
            (k + 1) as f64 / n as f64,
        )?;
    }
    Ok((state.0, state.1))
}

// Diffusion only needs F. Building B also rotates the magnetic field and
// allocates six rows for every configured actuator.
fn error_dynamics(
    q: [f64; 4],
    w: [f64; 3],
    model: &ProcessModel,
    inputs: &ProcessInputs,
) -> Result<Mat6, &'static str> {
    let mut f = [[0.0; 6]; 6];
    let sw = skew(w);
    for i in 0..3 {
        for j in 0..3 {
            f[i][j] = -sw[i][j];
        }
        f[i][i + 3] = -1.0;
    }
    let mut momentum = mul3v(model.inertia, w);
    for (axis, &hi) in model.wheel_axes.iter().zip(&inputs.momentum) {
        momentum = add3(momentum, scale3(*axis, hi));
    }
    let sh = skew(momentum);
    let swj = matmul3(sw, model.inertia);
    let mut gyro = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            gyro[i][j] = sh[i][j] - swj[i][j];
        }
    }
    let gyro = matmul3(model.inverse_bus, gyro);
    for i in 0..3 {
        for j in 0..3 {
            f[i + 3][j + 3] = gyro[i][j];
        }
    }
    // With only body-fixed wheel torques, the attitude derivative is zero.
    if model.flags != 0 || !model.mtq_axes.is_empty() {
        let block = matmul3(
            model.inverse_bus,
            body_torque_attitude_jacobian(q, model, inputs, 0.0)?,
        );
        for i in 0..3 {
            for j in 0..3 {
                f[i + 3][j] = block[i][j];
            }
        }
    }
    Ok(f)
}

/// Continuous left-error Jacobians `F` (6x6) and `B` (6 x m, row-major) at
/// the start of the step, as the Python reference `error_jacobians`.
pub fn error_jacobians(
    q: [f64; 4],
    w: [f64; 3],
    model: &ProcessModel,
    inputs: &ProcessInputs,
) -> Result<(Mat6, Vec<f64>), &'static str> {
    let n_w = model.wheel_axes.len();
    let m = n_w + model.mtq_axes.len();
    let f = error_dynamics(q, w, model, inputs)?;
    let mut b = vec![0.0; 6 * m];
    for (k, axis) in model.wheel_axes.iter().enumerate() {
        let column = mul3v(model.inverse_bus, *axis);
        for i in 0..3 {
            b[(i + 3) * m + k] = column[i];
        }
    }
    if !model.mtq_axes.is_empty() {
        let field = [inputs.start[6], inputs.start[7], inputs.start[8]];
        if field.iter().all(|x| x.is_finite()) {
            let field_b = mul3v(dcm(q), field);
            for (k, axis) in model.mtq_axes.iter().enumerate() {
                let column = mul3v(model.inverse_bus, cross3(*axis, field_b));
                for i in 0..3 {
                    b[(i + 3) * m + n_w + k] = column[i];
                }
            }
        }
    }
    Ok((f, b))
}

fn continuous_noise(acceleration_psd: Mat3) -> Vec<f64> {
    let mut qc = vec![0.0; 36];
    for i in 0..3 {
        for j in 0..3 {
            qc[(i + 3) * 6 + j + 3] = acceleration_psd[i][j];
        }
    }
    qc
}

fn mat6(flat: &[f64]) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| flat[i * 6 + j]))
}

/// Van Loan `Qd` (6x6) of `Qc = blkdiag(0, acceleration_psd)` over `dt`, with
/// the continuous left-error Jacobian at the prior mean.
pub fn acceleration_noise(
    q: [f64; 4],
    w: [f64; 3],
    acceleration_psd: Mat3,
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
) -> Result<Mat6, &'static str> {
    let f = error_dynamics(q, w, model, inputs)?;
    if dt >= 0.0
        && dt.is_finite()
        && acceleration_psd == [[0.0; 3]; 3]
        && f.iter().flatten().all(|x| x.is_finite())
    {
        return Ok([[0.0; 6]; 6]);
    }
    let flat_f: Vec<f64> = f.iter().flatten().copied().collect();
    let (_, qd) = van_loan_discretize(&flat_f, &continuous_noise(acceleration_psd), 6, dt)?;
    Ok(mat6(&qd))
}

/// `Qd` (6x6) of the sigma-point filters, whose points cover the state only:
/// [`acceleration_noise`] plus the held actuator-noise term
/// `Gamma Q_u Gamma^T` ([`held_command_noise`]). `Gamma` is the exact
/// derivative of the RK4 step with respect to the held commands, at the prior
/// mean and with its substep count ([`error_transition`]), as in the EKF and
/// the MEKFs; the central sigma point takes that step. Without actuator noise
/// the chain is not evaluated.
pub fn discrete_noise(
    q: [f64; 4],
    w: [f64; 3],
    acceleration_psd: Mat3,
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
) -> Result<Mat6, &'static str> {
    let mut qd = acceleration_noise(q, w, acceleration_psd, model, inputs, dt)?;
    if model
        .control_variance
        .iter()
        .any(|&variance| variance > 0.0)
    {
        let gamma = error_transition(q, w, model, inputs, dt, None, 0)?.gamma;
        let held = held_command_noise(&gamma, 6, model);
        for i in 0..6 {
            for j in 0..6 {
                qd[i][j] += held[i * 6 + j];
            }
        }
    }
    Ok(qd)
}

/// `Gamma diag(control variance) Gamma^T` (rows x rows, row-major): command
/// noise held over the step. `gamma` (rows x m, row-major) holds the
/// derivative of the propagated state with respect to each command (wheels,
/// then magnetorquers).
pub fn held_command_noise(gamma: &[f64], rows: usize, model: &ProcessModel) -> Vec<f64> {
    let m = model.control_variance.len();
    let mut noise = vec![0.0; rows * rows];
    for (k, variance) in model.control_variance.iter().enumerate() {
        for i in 0..rows {
            for j in 0..rows {
                noise[i * rows + j] += variance * gamma[i * m + k] * gamma[j * m + k];
            }
        }
    }
    let mut symmetric = noise.clone();
    for i in 0..rows {
        for j in 0..rows {
            symmetric[i * rows + j] = 0.5 * (noise[i * rows + j] + noise[j * rows + i]);
        }
    }
    symmetric
}

/// `G(q)` (4x3) with `Exp(dtheta) q = q + G(q) dtheta` to first order,
/// `G = 0.5 [-q_v^T; q_0 I - [q_v]x]`. For a unit `q`, `4 G^T G = I` and
/// `dtheta = 4 G(q)^T dq` for a change `dq` tangent to the unit sphere.
pub fn quaternion_error_basis(q: [f64; 4]) -> [[f64; 3]; 4] {
    let sk = skew([q[1], q[2], q[3]]);
    std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            if r == 0 {
                -0.5 * q[c + 1]
            } else {
                0.5 * ((if r - 1 == c { q[0] } else { 0.0 }) - sk[r - 1][c])
            }
        })
    })
}

/// `d wdot / d p` (3 x `count`, row-major) at `t0 + fraction dt`, for a model
/// and inputs that already hold the parameters (`AugmentedProcess`) and the
/// acceleration `wdot` there. With `wdot = M (tau - w x (J w + sum a_i h_i))`,
/// `M` the inverse of the bus inertia `J - sum J_i a_i a_i^T` (rebuilt from the
/// estimated `J`, so `dM^-1/dp_k = E_k`), `E_k = dJ/dp_k`: inertia
/// `M (-E_k wdot - w x E_k w + k r_b x E_k r_b)`, the last term only with
/// gravity gradient (`k = 3 mu / r^3`); residual dipole `-M [B_b]x` when the
/// field is defined; external torque `M`; sensor biases zero.
// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
pub fn parameter_rate_jacobian(
    q: [f64; 4],
    w: [f64; 3],
    wdot: [f64; 3],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    fraction: f64,
    meta: &AugmentedMeta,
    count: usize,
) -> Result<Vec<f64>, &'static str> {
    let inverse = model.inverse_bus;
    let rot = dcm(q);
    let mut columns = vec![0.; 3 * count];
    let mut set = |column: usize, value: [f64; 3]| {
        for i in 0..3 {
            columns[i * count + column] = value[i];
        }
    };
    if meta.estimate_inertia {
        let gravity = model.flags & GRAVITY_GRADIENT != 0;
        let (mut radial, mut scale) = ([0.; 3], 0.);
        if gravity {
            let position = interp(&inputs.start, &inputs.end, 0, fraction);
            let r = norm3(position);
            if r == 0. {
                return Err("gravity gradient is undefined at the body's centre");
            }
            radial = mul3v(rot, scale3(position, 1. / r));
            scale = 3. * model.mu / r.powi(3);
        }
        for k in 0..6 {
            let mut unit = [0.; 6];
            unit[k] = 1.;
            let basis = build_inertia(&unit);
            let ew = mul3v(basis, wdot);
            let gyro = cross3(w, mul3v(basis, w));
            let mut term: [f64; 3] = std::array::from_fn(|i| -ew[i] - gyro[i]);
            if gravity {
                let gg = cross3(radial, mul3v(basis, radial));
                for i in 0..3 {
                    term[i] += scale * gg[i];
                }
            }
            set(meta.idx_inertia + k, mul3v(inverse, term));
        }
    }
    if meta.estimate_residual_dipole {
        let field = interp(&inputs.start, &inputs.end, 6, fraction);
        if field.iter().all(|x| x.is_finite()) {
            let block = skew(mul3v(rot, field));
            for j in 0..3 {
                let column = mul3v(inverse, [block[0][j], block[1][j], block[2][j]]);
                set(meta.idx_dipole + j, column.map(|x| -x));
            }
        }
    }
    if meta.estimate_external_torque {
        for j in 0..3 {
            set(
                meta.idx_torque + j,
                [inverse[0][j], inverse[1][j], inverse[2][j]],
            );
        }
    }
    Ok(columns)
}

/// `d quaternion_derivative(q, w) / dq` (4x4), linear in `w`.
fn quaternion_derivative_jacobian(w: [f64; 3]) -> [[f64; 4]; 4] {
    [
        [0.0, 0.5 * w[0], 0.5 * w[1], 0.5 * w[2]],
        [-0.5 * w[0], 0.0, 0.5 * w[2], -0.5 * w[1]],
        [-0.5 * w[1], -0.5 * w[2], 0.0, 0.5 * w[0]],
        [-0.5 * w[2], 0.5 * w[1], -0.5 * w[0], 0.0],
    ]
}

/// `d quaternion_derivative(q, w) / dw` (4x3).
fn quaternion_rate_matrix(q: [f64; 4]) -> [[f64; 3]; 4] {
    [
        [0.5 * q[1], 0.5 * q[2], 0.5 * q[3]],
        [-0.5 * q[0], -0.5 * q[3], 0.5 * q[2]],
        [0.5 * q[3], -0.5 * q[0], -0.5 * q[1]],
        [-0.5 * q[2], 0.5 * q[1], -0.5 * q[0]],
    ]
}

/// `d (v / |v|) / dv` (4x4).
pub(crate) fn normalization_jacobian(v: [f64; 4]) -> [[f64; 4]; 4] {
    let m = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
    let m3 = m * m * m;
    std::array::from_fn(|i| {
        std::array::from_fn(|j| (if i == j { 1.0 / m } else { 0.0 }) - v[i] * v[j] / m3)
    })
}

/// Row-major `rows x cols` matrix of the forward sensitivities.
#[derive(Clone, Debug)]
struct Tangent {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Tangent {
    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }
    fn at(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }
    /// `self + c * other`.
    fn plus(&self, c: f64, other: &Tangent) -> Tangent {
        Tangent {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a + c * b)
                .collect(),
        }
    }
    /// Replace the quaternion rows by `n * rows`.
    // Index loops follow the matrix formulas of the other backends.
    #[allow(clippy::needless_range_loop)]
    fn normalize_rows(&mut self, n: [[f64; 4]; 4]) {
        for c in 0..self.cols {
            let column: [f64; 4] = std::array::from_fn(|r| self.at(r, c));
            for r in 0..4 {
                self.data[r * self.cols + c] = (0..4).map(|k| n[r][k] * column[k]).sum();
            }
        }
    }
}

/// `d_i = A t + B` of the rates `[qdot, wdot, hdot]` at one RK4 stage. `A`
/// is `d rates / d [q, w, h]` in the raw components, with the attitude
/// columns `J_bus^-1 d(tau)/d(dtheta) 4 G(q)^T`, exact along the unit sphere
/// where every stage quaternion moves; `B` holds the explicit derivatives with
/// respect to the columns `[n_seed directions, commands, parameters]`. The
/// wheel-momentum rows follow from `hdot_i = -u_i - J_r,i a_i . wdot`.
// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn stage_derivative(
    q: [f64; 4],
    w: [f64; 3],
    h: &[f64],
    wdot: [f64; 3],
    t: &Tangent,
    model: &ProcessModel,
    inputs: &ProcessInputs,
    fraction: f64,
    meta: Option<&AugmentedMeta>,
    n_seed: usize,
    count: usize,
) -> Result<Tangent, &'static str> {
    let n_w = model.wheel_axes.len();
    let n_m = model.mtq_axes.len();
    let inverse = model.inverse_bus;
    let cols = t.cols;
    let mut d = Tangent::zeros(t.rows, cols);
    let omega = quaternion_derivative_jacobian(w);
    let rate = quaternion_rate_matrix(q);
    let mut momentum = mul3v(model.inertia, w);
    for (axis, &hi) in model.wheel_axes.iter().zip(h) {
        momentum = add3(momentum, scale3(*axis, hi));
    }
    let sh = skew(momentum);
    let swj = matmul3(skew(w), model.inertia);
    let gyro = matmul3(
        inverse,
        std::array::from_fn(|i| std::array::from_fn(|j| sh[i][j] - swj[i][j])),
    );
    let coupling: Vec<[f64; 3]> = model
        .wheel_axes
        .iter()
        .map(|axis| mul3v(inverse, cross3(w, *axis)).map(|x| -x))
        .collect();
    // With only body-fixed wheel torques, the attitude derivative is zero.
    let attitude = if model.flags != 0 || n_m > 0 {
        let block = matmul3(
            inverse,
            body_torque_attitude_jacobian(q, model, inputs, fraction)?,
        );
        let basis = quaternion_error_basis(q);
        Some(std::array::from_fn::<[f64; 4], 3, _>(|i| {
            std::array::from_fn(|j| 4.0 * (0..3).map(|k| block[i][k] * basis[j][k]).sum::<f64>())
        }))
    } else {
        None
    };
    for c in 0..cols {
        let tq: [f64; 4] = std::array::from_fn(|r| t.at(r, c));
        let tw: [f64; 3] = std::array::from_fn(|r| t.at(4 + r, c));
        for r in 0..4 {
            d.data[r * cols + c] = (0..4).map(|k| omega[r][k] * tq[k]).sum::<f64>()
                + (0..3).map(|k| rate[r][k] * tw[k]).sum::<f64>();
        }
        let mut dw = mul3v(gyro, tw);
        if let Some(att) = &attitude {
            for r in 0..3 {
                dw[r] += (0..4).map(|k| att[r][k] * tq[k]).sum::<f64>();
            }
        }
        for (i, column) in coupling.iter().enumerate() {
            let th = t.at(7 + i, c);
            for r in 0..3 {
                dw[r] += column[r] * th;
            }
        }
        for r in 0..3 {
            d.data[(4 + r) * cols + c] = dw[r];
        }
    }
    // Explicit columns: commands, then parameters.
    for (i, axis) in model.wheel_axes.iter().enumerate() {
        let column = mul3v(inverse, *axis);
        for r in 0..3 {
            d.data[(4 + r) * cols + n_seed + i] += column[r];
        }
    }
    if n_m > 0 {
        let field = interp(&inputs.start, &inputs.end, 6, fraction);
        if field.iter().all(|x| x.is_finite()) {
            let field_b = mul3v(dcm(q), field);
            for (j, axis) in model.mtq_axes.iter().enumerate() {
                let column = mul3v(inverse, cross3(*axis, field_b));
                for r in 0..3 {
                    d.data[(4 + r) * cols + n_seed + n_w + j] += column[r];
                }
            }
        }
    }
    if let (Some(meta), true) = (meta, count > 0) {
        let columns = parameter_rate_jacobian(q, w, wdot, model, inputs, fraction, meta, count)?;
        for r in 0..3 {
            for k in 0..count {
                d.data[(4 + r) * cols + n_seed + n_w + n_m + k] += columns[r * count + k];
            }
        }
    }
    for (i, axis) in model.wheel_axes.iter().enumerate() {
        let rotor = model.wheel_inertias[i];
        for c in 0..cols {
            let dw: [f64; 3] = std::array::from_fn(|r| d.at(4 + r, c));
            d.data[(7 + i) * cols + c] = -rotor * dot3(*axis, dw);
        }
        d.data[(7 + i) * cols + n_seed + i] -= 1.0;
    }
    Ok(d)
}

/// [`rk4_span`] and the forward sensitivity `t` of `[q, w, h]`: the stage
/// rates' derivatives, `t + c dt d_i` for the next stage, and the
/// normalisation Jacobian on the quaternion rows wherever the quaternion is
/// renormalised. The mean uses the same arithmetic as [`rk4_span`].
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn rk4_span_sensitivity(
    q: [f64; 4],
    w: [f64; 3],
    h: &[f64],
    t: &Tangent,
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
    f0: f64,
    f1: f64,
    meta: Option<&AugmentedMeta>,
    n_seed: usize,
    count: usize,
) -> Result<([f64; 4], [f64; 3], Vec<f64>, Tangent), &'static str> {
    let fm = 0.5 * (f0 + f1);
    let lin4 =
        |a: [f64; 4], b: [f64; 4], c: f64| -> [f64; 4] { std::array::from_fn(|i| a[i] + c * b[i]) };
    let lin3 =
        |a: [f64; 3], b: [f64; 3], c: f64| -> [f64; 3] { std::array::from_fn(|i| a[i] + c * b[i]) };
    let linv = |a: &[f64], b: &[f64], c: f64| -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| x + c * y).collect()
    };
    let stage =
        |q: [f64; 4], w: [f64; 3], h: &[f64], t: &Tangent, s: f64| -> Result<_, &'static str> {
            let (wd, hd) = rates(q, w, h, model, inputs, s)?;
            let d = stage_derivative(q, w, h, wd, t, model, inputs, s, meta, n_seed, count)?;
            Ok((quaternion_derivative(q, w), wd, hd, d))
        };
    let (k1q, k1w, k1h, d1) = stage(q, w, h, t, f0)?;
    let v2 = lin4(q, k1q, 0.5 * dt);
    let mut t2 = t.plus(0.5 * dt, &d1);
    t2.normalize_rows(normalization_jacobian(v2));
    let (k2q, k2w, k2h, d2) = stage(
        normalize(v2),
        lin3(w, k1w, 0.5 * dt),
        &linv(h, &k1h, 0.5 * dt),
        &t2,
        fm,
    )?;
    let v3 = lin4(q, k2q, 0.5 * dt);
    let mut t3 = t.plus(0.5 * dt, &d2);
    t3.normalize_rows(normalization_jacobian(v3));
    let (k3q, k3w, k3h, d3) = stage(
        normalize(v3),
        lin3(w, k2w, 0.5 * dt),
        &linv(h, &k2h, 0.5 * dt),
        &t3,
        fm,
    )?;
    let v4 = lin4(q, k3q, dt);
    let mut t4 = t.plus(dt, &d3);
    t4.normalize_rows(normalization_jacobian(v4));
    let (k4q, k4w, k4h, d4) = stage(normalize(v4), lin3(w, k3w, dt), &linv(h, &k3h, dt), &t4, f1)?;
    let c = dt / 6.0;
    let v_next: [f64; 4] =
        std::array::from_fn(|i| q[i] + c * (k1q[i] + 2.0 * k2q[i] + 2.0 * k3q[i] + k4q[i]));
    let w_next =
        std::array::from_fn(|i| w[i] + c * (k1w[i] + 2.0 * k2w[i] + 2.0 * k3w[i] + k4w[i]));
    let h_next = (0..h.len())
        .map(|i| h[i] + c * (k1h[i] + 2.0 * k2h[i] + 2.0 * k3h[i] + k4h[i]))
        .collect();
    let mut t_next = Tangent {
        rows: t.rows,
        cols: t.cols,
        data: (0..t.data.len())
            .map(|k| {
                t.data[k] + c * (d1.data[k] + 2.0 * d2.data[k] + 2.0 * d3.data[k] + d4.data[k])
            })
            .collect(),
    };
    t_next.normalize_rows(normalization_jacobian(v_next));
    Ok((normalize(v_next), w_next, h_next, t_next))
}

/// [`propagate`] and the exact derivative of its result.
#[derive(Clone, Debug, PartialEq)]
pub struct Sensitivity {
    pub quaternion: [f64; 4],
    pub rate: [f64; 3],
    /// `d[q+, w+] / d[seed directions, commands, parameters]`, 7 x `columns`,
    /// row-major.
    pub jacobian: Vec<f64>,
    pub columns: usize,
}

/// The columns are the `seed` directions of the raw `[q, w]` (7 x `n_seed`,
/// row-major), then the held commands (wheels, then magnetorquers), then the
/// `count` parameters of `meta`. The derivative follows every RK4 stage of
/// every substep (the count chosen from `w` unless `steps` is positive), with
/// the stage fractions of the interpolated inputs, the renormalisation of
/// each stage quaternion and the internal wheel momentum `h`, which is not a
/// filter state but feeds `wdot`. The mean is bit-for-bit [`propagate_steps`].
pub fn propagate_sensitivity(
    q: [f64; 4],
    w: [f64; 3],
    seed: &[f64],
    n_seed: usize,
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
    steps: usize,
    meta: Option<&AugmentedMeta>,
    count: usize,
) -> Result<Sensitivity, &'static str> {
    if seed.len() != 7 * n_seed {
        return Err("seed must have seven rows (q, w)");
    }
    let n = if steps > 0 { steps } else { substeps(w, dt) };
    let n_w = model.wheel_axes.len();
    let n_u = n_w + model.mtq_axes.len();
    let cols = n_seed + n_u + count;
    let mut t = Tangent::zeros(7 + n_w, cols);
    for r in 0..7 {
        t.data[r * cols..r * cols + n_seed].copy_from_slice(&seed[r * n_seed..(r + 1) * n_seed]);
    }
    let mut state = (q, w, inputs.momentum.clone());
    for k in 0..n {
        let (qn, wn, hn, tn) = rk4_span_sensitivity(
            state.0,
            state.1,
            &state.2,
            &t,
            model,
            inputs,
            dt / n as f64,
            k as f64 / n as f64,
            (k + 1) as f64 / n as f64,
            meta,
            n_seed,
            count,
        )?;
        state = (qn, wn, hn);
        t = tn;
    }
    t.data.truncate(7 * cols);
    Ok(Sensitivity {
        quaternion: state.0,
        rate: state.1,
        jacobian: t.data,
        columns: cols,
    })
}

/// [`propagate`] and its exact derivative in the left error `[dtheta, dw]`,
/// `q_true = Exp(dtheta) q`: `dq = G(q) dtheta` at the start,
/// `dtheta+ = 4 G(q+)^T dq+` at the end.
#[derive(Clone, Debug, PartialEq)]
pub struct ErrorTransition {
    pub quaternion: [f64; 4],
    pub rate: [f64; 3],
    pub phi: Mat6,
    /// `d x+ / d commands`, 6 x m, row-major.
    pub gamma: Vec<f64>,
    /// `d x+ / d parameters`, 6 x `count`, row-major; zero for sensor biases.
    pub parameters: Vec<f64>,
}

pub fn error_transition(
    q: [f64; 4],
    w: [f64; 3],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
    meta: Option<&AugmentedMeta>,
    count: usize,
) -> Result<ErrorTransition, &'static str> {
    let basis = quaternion_error_basis(q);
    let mut seed = vec![0.0; 42];
    for r in 0..4 {
        for c in 0..3 {
            seed[r * 6 + c] = basis[r][c];
        }
    }
    for i in 0..3 {
        seed[(4 + i) * 6 + 3 + i] = 1.0;
    }
    let s = propagate_sensitivity(q, w, &seed, 6, model, inputs, dt, 0, meta, count)?;
    let cols = s.columns;
    let end = quaternion_error_basis(s.quaternion);
    let mut full = vec![0.0; 6 * cols];
    for c in 0..cols {
        for r in 0..3 {
            full[r * cols + c] = 4.0
                * (0..4)
                    .map(|k| end[k][r] * s.jacobian[k * cols + c])
                    .sum::<f64>();
            full[(3 + r) * cols + c] = s.jacobian[(4 + r) * cols + c];
        }
    }
    let n_u = model.wheel_axes.len() + model.mtq_axes.len();
    let block = |first: usize, width: usize| -> Vec<f64> {
        (0..6)
            .flat_map(|r| full[r * cols + first..r * cols + first + width].to_vec())
            .collect()
    };
    Ok(ErrorTransition {
        quaternion: s.quaternion,
        rate: s.rate,
        phi: std::array::from_fn(|i| std::array::from_fn(|j| full[i * cols + j])),
        gamma: block(6, n_u),
        parameters: block(6 + n_u, count),
    })
}

/// Body-from-inertial rotation of the scalar-first quaternion `q`.
pub(crate) fn dcm(q: [f64; 4]) -> Mat3 {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}
pub(super) fn inverse3(a: Mat3) -> Option<Mat3> {
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = a[1][2] * a[2][0] - a[1][0] * a[2][2];
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    Some([
        [c00 / det, (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det, (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det],
        [c01 / det, (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det, (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det],
        [c02 / det, (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det, (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det],
    ])
}

/// Optional dynamics model and inputs for one prediction; `None` keeps the
/// constant-rate prediction.
pub type Process<'a> = Option<(&'a ProcessModel, &'a ProcessInputs)>;
