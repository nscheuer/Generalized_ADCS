//! Six-state multiplicative EKF prediction and measurement corrections.

use crate::runtime_codes::{
    sensor_width, SENSOR_AUTONOMOUS_STAR_TRACKER, SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GYROSCOPE, SENSOR_MAGNETOMETER,
};
use std::cell::Cell;
use std::fmt::Display;

use super::base::{AttitudeEstimator, Mat3, Mat6};
use super::direction_correction::correct_direction;
use super::innovation::{innovation_gain, innovation_nis};
use super::process_model::{self, Process, ProcessInputs, ProcessModel};
use math_native::{mv3 as mul3v, qmul as mul, qnormalize_unchecked as normalize};
use math_native::{
    qconj as conjugate, quat_to_mat3 as dcm, quat_to_rotvec as quaternion_to_rotation_vector,
    rotvec_to_quat as rotation_to_q, skew3 as skew, so3_left_jacobian,
};

use super::saturation::{mask_diagnostics, Saturation};

#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeMEKF {
    pub base: AttitudeEstimator,
}

#[derive(Clone, Debug, Default)]
pub struct SensorConfig {
    pub code: Vec<i64>,
    pub orientation: Vec<[f64; 4]>,
    pub misalignment: Vec<[f64; 4]>,
    pub bias: Vec<[f64; 6]>,
    pub noise_cholesky: Vec<[[f64; 6]; 6]>,
    pub normal: Vec<[f64; 3]>,
    pub fov: Vec<[f64; 2]>,
    pub scalars: Vec<[f64; 3]>,
    pub enabled: Vec<bool>,
    pub offsets: Vec<usize>,
    pub reference: Vec<[f64; 3]>,
    /// Skipped updates of each sensor: counted by a simulation, or by the
    /// Python binding of a direct filter call, which then warns.
    pub skipped: Vec<Cell<f64>>,
}

impl SensorConfig {
    /// Count a finite reading that a filter could not use. The update and the
    /// reason only document the call site: every backend reports the same text.
    pub(crate) fn report_skipped(&self, sensor: usize, _update: impl Display, _reason: &str) {
        if let Some(count) = self.skipped.get(sensor) {
            count.set(count.get() + 1.0);
        }
    }
}

impl AttitudeMEKF {
    pub fn new(base: AttitudeEstimator) -> Self {
        Self { base }
    }
}

pub fn predict(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    if !dt.is_finite() || dt < 0.0 {
        return Err("dt must be finite and nonnegative");
    }
    // A fixed GCRF vector moves opposite the body rate in body coordinates.
    let rotation = w.map(|x| -x * dt);
    let increment = rotation_to_q(rotation);
    let q_next = normalize(mul(increment, q));
    let mut phi = identity6();
    let rot = dcm(increment);
    for i in 0..3 {
        for j in 0..3 {
            phi[i][j] = rot[i][j];
        }
    }
    let jl = so3_left_jacobian(rotation);
    for i in 0..3 {
        for j in 0..3 {
            phi[i][j + 3] = -jl[i][j] * dt;
        }
    }
    let mut noise = [[0.; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            noise[i][j] = acceleration_psd[i][j] * dt.powi(3) / 3.0;
            noise[i][j + 3] = -acceleration_psd[i][j] * dt.powi(2) / 2.0;
            noise[i + 3][j] = noise[i][j + 3];
            noise[i + 3][j + 3] = acceleration_psd[i][j] * dt;
        }
    }
    let result = add6(matmul6(matmul6(phi, p), transpose6(phi)), noise);
    Ok((q_next, w, sym6(result)))
}

/// Propagate with the rigid-body process model.
///
/// The mean follows normalized RK4 of the estimator dynamics. `Phi` is the
/// exact derivative of that RK4 step in the left error
/// ([`process_model::error_transition`]); `Qd` is the Van Loan acceleration
/// noise at the prior mean plus the held actuator noise through the exact
/// command columns `Gamma = d x+ / d u`.
pub fn predict_dynamics(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    model: &ProcessModel,
    inputs: &ProcessInputs,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    if !dt.is_finite() || dt < 0.0 {
        return Err("dt must be finite and nonnegative");
    }
    let t = process_model::error_transition(q, w, model, inputs, dt, None, 0)?;
    let held = process_model::held_command_noise(&t.gamma, 6, model);
    let mut noise = process_model::acceleration_noise(q, w, acceleration_psd, model, inputs, dt)?;
    for i in 0..6 {
        for j in 0..6 {
            noise[i][j] += held[i * 6 + j];
        }
    }
    let result = add6(matmul6(matmul6(t.phi, p), transpose6(t.phi)), noise);
    Ok((t.quaternion, t.rate, sym6(result)))
}

/// Dynamics prediction when a process model is given, constant rate otherwise.
pub fn predict_with(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    process: Process,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    match process {
        Some((model, inputs)) => predict_dynamics(q, w, p, acceleration_psd, dt, model, inputs),
        None => predict(q, w, p, acceleration_psd, dt),
    }
}

pub fn correct(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    residual: [f64; 3],
    h: [[f64; 6]; 3],
    r: Mat3,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    let pht = matmul6x3x6(p, h);
    let s = add3m(matmul3x6x6x3(h, pht), r);
    let (k, _) = innovation_gain(s, pht, residual).ok_or("innovation covariance is singular")?;
    let delta = mul6x3v(k, residual);
    Ok(apply_correction(q, w, p, h, r, k, delta))
}

fn apply_correction(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    h: [[f64; 6]; 3],
    r: Mat3,
    k: [[f64; 3]; 6],
    delta: [f64; 6],
) -> ([f64; 4], [f64; 3], Mat6) {
    let dq = rotation_to_q([delta[0], delta[1], delta[2]]);
    let q_next = normalize(mul(dq, q));
    let w_next = [w[0] + delta[3], w[1] + delta[4], w[2] + delta[5]];
    let kh = matmul6x3x3x6(k, h);
    let mut remainder = identity6();
    for i in 0..6 {
        for j in 0..6 {
            remainder[i][j] -= kh[i][j];
        }
    }
    let joseph = add6(
        matmul6(matmul6(remainder, p), transpose6(remainder)),
        matmul6x3x3x6_cov(k, r),
    );
    let mut reset = identity6();
    let skew = skew([delta[0], delta[1], delta[2]]);
    for i in 0..3 {
        for j in 0..3 {
            reset[i][j] += 0.5 * skew[i][j];
        }
    }
    let updated = sym6(matmul6(matmul6(reset, joseph), transpose6(reset)));
    (q_next, w_next, updated)
}

pub fn correct_gyro(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    measured_rate: [f64; 3],
    mounting: Mat3,
    covariance: Mat3,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    let predicted = mul3v(mounting, w);
    let residual = [
        measured_rate[0] - predicted[0],
        measured_rate[1] - predicted[1],
        measured_rate[2] - predicted[2],
    ];
    let mut h = [[0.; 6]; 3];
    for i in 0..3 {
        for j in 0..3 {
            h[i][j + 3] = mounting[i][j];
        }
    }
    correct(q, w, p, residual, h, covariance)
}

/// Star-tracker residual `Log(z (M q)*)`, a rotation vector in the sensor frame.
pub fn tracker_residual(q: [f64; 4], measured: [f64; 4], mounting_q: [f64; 4]) -> [f64; 3] {
    quaternion_to_rotation_vector(mul(measured, conjugate(mul(mounting_q, q))))
}

/// `H = -d residual / d e` of [`tracker_residual`] in the left attitude error.
///
/// With `q_true = Exp(e) q` the residual `r = Log(z (M q)*)` becomes
/// `Log(Exp(r) Exp(-R(M) e))`, so `-dr/de = J_r(r)^-1 R(M) = J_l(-r)^-1 R(M)`:
/// the mounting `R(M)` at `r = 0`, corrected for a residual of finite size.
pub fn tracker_jacobian(residual: [f64; 3], mounting_q: [f64; 4]) -> Mat3 {
    math_native::matmul3(
        math_native::so3_left_jacobian_inverse(residual.map(|x| -x)),
        dcm(mounting_q),
    )
}

pub fn correct_star_tracker(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    measured: [f64; 4],
    mounting_q: [f64; 4],
    covariance: Mat3,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    let residual = tracker_residual(q, measured, mounting_q);
    let jacobian = tracker_jacobian(residual, mounting_q);
    let mut h = [[0.; 6]; 3];
    for i in 0..3 {
        h[i][..3].copy_from_slice(&jacobian[i]);
    }
    correct(q, w, p, residual, h, covariance)
}

/// Predict and process valid attitude sensor readings from prepared sensor rows.
pub fn step(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    step_process(q, w, p, acceleration_psd, dt, readings, config, None)
}

/// [`step`] with an optional dynamics process model for the prediction.
#[allow(clippy::too_many_arguments)]
pub fn step_process(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    process: Process,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    let (mut q, mut w, mut p) = predict_with(q, w, p, acceleration_psd, dt, process)?;
    for i in 0..config.code.len() {
        let kind = config.code[i];
        if !config.enabled[i] || !(SENSOR_GYROSCOPE..=SENSOR_FINE_EARTH_SENSOR).contains(&kind) {
            continue;
        }
        let offset = config.offsets[i];
        let width = sensor_width(kind);
        let Some(value) = readings.get(offset..offset + width) else {
            continue;
        };
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER && value == [0.0; 4] {
            continue;
        }
        if value.iter().any(|x| !x.is_finite()) {
            continue;
        }
        if matches!(
            kind,
            SENSOR_MAGNETOMETER
                | SENSOR_COARSE_SUN_SENSOR
                | SENSOR_FINE_SUN_SENSOR
                | SENSOR_FINE_EARTH_SENSOR
        ) {
            match correct_direction::<6>(q, w, p, config, i, value) {
                Ok(Some(corr)) => {
                    q = corr.quaternion;
                    w = corr.rate;
                    p = corr.covariance;
                }
                Ok(None) => {}
                Err(msg) => config.report_skipped(i, "MEKF direction", msg),
            }
            continue;
        }
        let mounting_q = normalize(mul(config.misalignment[i], config.orientation[i]));
        let mut covariance = [[0.; 3]; 3];
        for row in 0..3 {
            for col in 0..3 {
                for k in 0..3 {
                    covariance[row][col] +=
                        config.noise_cholesky[i][row][k] * config.noise_cholesky[i][col][k];
                }
            }
        }
        let res = if kind == SENSOR_GYROSCOPE {
            let mount = dcm(mounting_q);
            let predicted = mul3v(mount, w);
            let mut h = [[0.0; 6]; 3];
            let mut residual = [0.0; 3];
            for a in 0..3 {
                h[a][3..].copy_from_slice(&mount[a]);
                residual[a] = value[a] - config.bias[i][a] - predicted[a];
            }
            let mut saturation = Saturation::new(config, i, value);
            if !saturation.linear(
                p.as_flattened(),
                h.as_flattened_mut(),
                &mut residual,
                covariance.as_flattened_mut(),
            ) {
                continue;
            }
            correct(q, w, p, residual, h, covariance)
        } else {
            correct_star_tracker(
                q,
                w,
                p,
                [value[0], value[1], value[2], value[3]],
                mounting_q,
                covariance,
            )
        };
        match res {
            Ok((qn, wn, pn)) => {
                q = qn;
                w = wn;
                p = pn;
            }
            Err(msg) => config.report_skipped(i, "MEKF measurement", msg),
        }
    }
    Ok((q, w, p))
}

fn identity6() -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1. } else { 0. }))
}
fn matmul6(a: Mat6, b: Mat6) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..6).map(|k| a[i][k] * b[k][j]).sum()))
}
fn transpose6(a: Mat6) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}
fn add6(a: Mat6, b: Mat6) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}
fn sym6(a: Mat6) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (a[i][j] + a[j][i])))
}
fn matmul6x3x6(a: Mat6, b: [[f64; 6]; 3]) -> [[f64; 3]; 6] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..6).map(|k| a[i][k] * b[j][k]).sum()))
}
fn matmul3x6x6x3(a: [[f64; 6]; 3], b: [[f64; 3]; 6]) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..6).map(|k| a[i][k] * b[k][j]).sum()))
}
fn add3m(a: Mat3, b: Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}
fn matmul6x3(a: [[f64; 3]; 6], b: Mat3) -> [[f64; 3]; 6] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn mul6x3v(a: [[f64; 3]; 6], v: [f64; 3]) -> [f64; 6] {
    std::array::from_fn(|i| (0..3).map(|j| a[i][j] * v[j]).sum())
}
fn matmul6x3x3x6(a: [[f64; 3]; 6], b: [[f64; 6]; 3]) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn matmul6x3x3x6_cov(k: [[f64; 3]; 6], r: Mat3) -> Mat6 {
    matmul6x3x3x6(matmul6x3(k, r), transpose6x3(k))
}
fn transpose6x3(a: [[f64; 3]; 6]) -> [[f64; 6]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

/// One subsystem tick, including the diagnostics of the last valid correction.
/// Diagnostic layout matches the shared simulation result fields.
pub fn step_diagnostics(
    state: &mut AttitudeEstimator,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    truth: &[f64],
    nees: bool,
) -> Result<[f64; 96], &'static str> {
    step_diagnostics_process(state, dt, readings, config, truth, nees, None)
}

/// [`step_diagnostics`] with an optional dynamics process model.
pub fn step_diagnostics_process(
    state: &mut AttitudeEstimator,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    truth: &[f64],
    nees: bool,
    process: Process,
) -> Result<[f64; 96], &'static str> {
    let (mut q, mut w, mut p) = predict_with(
        state.quaternion,
        state.rate,
        state.covariance,
        state.acceleration_psd,
        dt,
        process,
    )?;
    let mut out = [f64::NAN; 96];
    for i in 0..config.code.len() {
        let kind = config.code[i];
        if !config.enabled[i] || !(SENSOR_GYROSCOPE..=SENSOR_FINE_EARTH_SENSOR).contains(&kind) {
            continue;
        }
        let offset = config.offsets[i];
        let width = sensor_width(kind);
        let value = readings
            .get(offset..offset + width)
            .ok_or("invalid sensor offset")?;
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER && value == [0.0; 4] {
            continue;
        }
        if value.iter().any(|x| !x.is_finite()) {
            continue;
        }
        if matches!(
            kind,
            SENSOR_MAGNETOMETER
                | SENSOR_COARSE_SUN_SENSOR
                | SENSOR_FINE_SUN_SENSOR
                | SENSOR_FINE_EARTH_SENSOR
        ) {
            let corr = match correct_direction::<6>(q, w, p, config, i, value) {
                Ok(Some(corr)) => corr,
                Ok(None) => continue,
                Err(msg) => {
                    config.report_skipped(i, "MEKF direction", msg);
                    continue;
                }
            };
            let m = corr.width;
            for a in 0..3 {
                out[43 + a] = if a < m { corr.innovation[a] } else { f64::NAN };
                out[57 + a] = if a < m { corr.residual[a] } else { f64::NAN };
                for b in 0..3 {
                    out[46 + a * 3 + b] = if a < m && b < m {
                        corr.innovation_covariance[a][b]
                    } else {
                        f64::NAN
                    };
                }
            }
            out[55] = corr
                .magnetic_nis
                .or_else(|| innovation_nis(corr.innovation_covariance, m, corr.innovation))
                .unwrap_or(f64::NAN);
            for a in 0..6 {
                for b in 0..3 {
                    out[60 + a * 3 + b] = if b < m { corr.gain[a][b] } else { f64::NAN };
                }
            }
            mask_diagnostics(&mut out, 43, corr.discarded);
            q = corr.quaternion;
            w = corr.rate;
            p = corr.covariance;
            continue;
        }
        let mount = normalize(mul(config.misalignment[i], config.orientation[i]));
        let rotation = dcm(mount);
        let mut residual = if kind == SENSOR_GYROSCOPE {
            let predicted = mul3v(rotation, w);
            std::array::from_fn(|j| value[j] - config.bias[i][j] - predicted[j])
        } else {
            tracker_residual(q, [value[0], value[1], value[2], value[3]], mount)
        };
        let block = if kind == SENSOR_GYROSCOPE {
            rotation
        } else {
            tracker_jacobian(residual, mount)
        };
        let mut h = [[0.; 6]; 3];
        let mut r = [[0.; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                h[a][b + if kind == SENSOR_GYROSCOPE { 3 } else { 0 }] = block[a][b];
                r[a][b] = (0..3)
                    .map(|k| config.noise_cholesky[i][a][k] * config.noise_cholesky[i][b][k])
                    .sum();
            }
        }
        let mut saturation = Saturation::new(config, i, value);
        if !saturation.linear(
            p.as_flattened(),
            h.as_flattened_mut(),
            &mut residual,
            r.as_flattened_mut(),
        ) {
            continue;
        }
        let pht = matmul6x3x6(p, h);
        let s = add3m(matmul3x6x6x3(h, pht), r);
        let Some((gain, nis)) = innovation_gain(s, pht, residual) else {
            config.report_skipped(i, "MEKF measurement", "innovation covariance is singular");
            continue;
        };
        let delta = mul6x3v(gain, residual);
        let (qn, wn, pn) = apply_correction(q, w, p, h, r, gain, delta);
        out[43..46].copy_from_slice(&residual);
        for a in 0..3 {
            for b in 0..3 {
                out[46 + a * 3 + b] = s[a][b];
            }
        }
        out[55] = nis;
        for a in 0..3 {
            out[57 + a] = residual[a] - (0..6).map(|b| h[a][b] * delta[b]).sum::<f64>();
        }
        for a in 0..6 {
            for b in 0..3 {
                out[60 + a * 3 + b] = gain[a][b];
            }
        }
        mask_diagnostics(&mut out, 43, saturation.discarded());
        q = qn;
        w = wn;
        p = pn;
    }
    out[..4].copy_from_slice(&q);
    out[4..7].copy_from_slice(&w);
    for a in 0..6 {
        for b in 0..6 {
            out[7 + a * 6 + b] = p[a][b];
        }
    }
    for a in 0..3 {
        for b in 0..3 {
            out[78 + a * 3 + b] = p[a][b];
            out[87 + a * 3 + b] = p[a + 3][b + 3];
        }
    }
    if nees {
        let rotation = quaternion_to_rotation_vector(mul(
            [truth[0], truth[1], truth[2], truth[3]],
            conjugate(q),
        ));
        let error = [
            rotation[0],
            rotation[1],
            rotation[2],
            truth[4] - w[0],
            truth[5] - w[1],
            truth[6] - w[2],
        ];
        out[56] = super::innovation::attitude_nees(&p, &error);
    }
    state.quaternion = q;
    state.rate = w;
    state.covariance = p;
    Ok(out)
}
