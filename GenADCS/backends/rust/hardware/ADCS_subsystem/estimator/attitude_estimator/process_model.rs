//! Estimator-side rigid-body process model for the plain attitude filters.
//!
//! The plain filters (EKF, MEKF, sequential/batched UKF, SRUKF) propagate
//! their mean by default using nominal inertia, the commanded wheel
//! torques and magnetorquer dipoles held over the step, the simulated (true)
//! wheel momentum as the augmented filters use (there is no wheel-speed
//! sensor model yet), and the disturbance torques the estimator is configured with.
//! Covariance uses the continuous left-error Jacobian (analytic in every
//! block, including the attitude derivative of the disturbance torques), Van
//! Loan discretization
//! of the angular-acceleration PSD and the held actuator-noise term
//! (Markley and Crassidis 2014, doi:10.1007/978-1-4939-0802-8;
//! Van Loan 1978, doi:10.1109/TAC.1978.1101743).
//!
//! Environment layout (`ENVIRONMENT_SIZE`, inertial frame): `[0..3]`
//! position [m], `[3..6]` velocity relative to the atmosphere [m/s], `[6..9]`
//! magnetic field [T] (NaN without a field model), `[9..12]` Sun position [m],
//! `[12]` density [kg/m^3], `[13]` illumination, `[14..17]` thruster torque in
//! body axes [N m]. Position, relative velocity and field are interpolated
//! linearly over the step; the rest is held at the end value.

use super::base::{Mat3, Mat6};
use crate::runtime_codes::{
    SATURATION_AS_REPORTED, SATURATION_CENSORED, SATURATION_DISCARD, SATURATION_INFLATE,
};
use math_native::matrix_exponential::{van_loan_discretize, zero_order_hold_noise};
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
    #[allow(clippy::too_many_arguments)]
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

/// Normalized component RK4 of `(q, w, h)` over `dt`.
pub fn rk4_step(
    q: [f64; 4],
    w: [f64; 3],
    h: &[f64],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
) -> Result<([f64; 4], [f64; 3], Vec<f64>), &'static str> {
    rk4_span(q, w, h, model, inputs, dt, 0.0, 1.0)
}

/// One RK4 step over the interval fractions `[f0, f1]` of the inputs.
#[allow(clippy::too_many_arguments)]
fn rk4_span(
    q: [f64; 4],
    w: [f64; 3],
    h: &[f64],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
    f0: f64,
    f1: f64,
) -> Result<([f64; 4], [f64; 3], Vec<f64>), &'static str> {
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

/// `(Phi, Qd)` for the 6-state left error: Van Loan of
/// `Qc = blkdiag(0, acceleration_psd)` plus the held actuator-noise term.
pub fn discrete_noise(
    q: [f64; 4],
    w: [f64; 3],
    acceleration_psd: Mat3,
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
) -> Result<(Mat6, Mat6), &'static str> {
    let (f, b) = error_jacobians(q, w, model, inputs)?;
    let flat_f: Vec<f64> = f.iter().flatten().copied().collect();
    let mut qc = vec![0.0; 36];
    for i in 0..3 {
        for j in 0..3 {
            qc[(i + 3) * 6 + j + 3] = acceleration_psd[i][j];
        }
    }
    let (phi, mut qd) = van_loan_discretize(&flat_f, &qc, 6, dt)?;
    let m = model.control_variance.len();
    if m > 0 {
        let mut qu = vec![0.0; m * m];
        for k in 0..m {
            qu[k * m + k] = model.control_variance[k];
        }
        let held = zero_order_hold_noise(&flat_f, &b, &qu, 6, m, dt)?;
        for k in 0..36 {
            qd[k] += held[k];
        }
    }
    Ok((
        std::array::from_fn(|i| std::array::from_fn(|j| phi[i * 6 + j])),
        std::array::from_fn(|i| std::array::from_fn(|j| qd[i * 6 + j])),
    ))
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
