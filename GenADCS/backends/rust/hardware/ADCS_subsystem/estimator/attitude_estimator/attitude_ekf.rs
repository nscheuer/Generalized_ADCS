//! Seven-state quaternion EKF prediction and measurement corrections.

use super::attitude_mekf::SensorConfig;
use super::base::{is_psd, Mat3, Mat6, DIAGNOSTIC_FIELDS};
use super::direction_correction::correct_direction;
use super::innovation::{innovation_gain, innovation_nis};
use super::process_model::{self, ProcessInputs, ProcessModel, PropagationOptions};
use math_native::{mv3 as mul3v, qmul as mul, qnormalize_unchecked as normalize};
use math_native::{
    qconj as conjugate, quat_to_mat3 as dcm, quat_to_rotvec as quaternion_to_rotation_vector,
    rotvec_to_quat as rotation_to_q, skew3 as skew,
};

use crate::runtime_codes::{
    sensor_width, SENSOR_AUTONOMOUS_STAR_TRACKER, SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GYROSCOPE, SENSOR_MAGNETOMETER,
};

use super::saturation::{mask_diagnostics, Saturation};

pub type Mat7 = [[f64; 7]; 7];

#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeEKF {
    pub quaternion: [f64; 4],
    pub rate: [f64; 3],
    pub covariance: Mat7,
    pub acceleration_psd: Mat3,
    pub record: Vec<String>,
    /// Mean propagation (default: rigid-body dynamics).
    pub options: PropagationOptions,
}

impl AttitudeEKF {
    pub fn new(
        quaternion: [f64; 4],
        rate: [f64; 3],
        covariance: Mat7,
        acceleration_psd: Mat3,
        record: Vec<String>,
    ) -> Result<Self, &'static str> {
        if !quaternion.iter().all(|x| x.is_finite()) {
            return Err("quaternion must be a finite nonzero Hamilton 4-vector");
        }
        let qnorm = quaternion.iter().map(|x| x * x).sum::<f64>().sqrt();
        if qnorm == 0.0 {
            return Err("quaternion must be a finite nonzero Hamilton 4-vector");
        }
        if !rate.iter().all(|x| x.is_finite()) {
            return Err("rate must be a finite 3-vector");
        }
        if !is_psd(&covariance) {
            return Err("covariance must be finite, symmetric and positive semidefinite");
        }
        if !is_psd(&acceleration_psd) {
            return Err("acceleration_psd must be finite, symmetric and positive semidefinite");
        }
        if record
            .iter()
            .any(|name| !DIAGNOSTIC_FIELDS.contains(&name.as_str()))
        {
            return Err("unknown estimator diagnostic field");
        }
        Ok(Self {
            quaternion: quaternion.map(|x| x / qnorm),
            rate,
            covariance,
            acceleration_psd,
            record,
            options: PropagationOptions::default(),
        })
    }

    /// Set the propagation options.
    pub fn with_options(mut self, options: PropagationOptions) -> Self {
        self.options = options;
        self
    }

    pub fn prepare(&self) -> ([f64; 4], [f64; 3], Mat7, Mat3) {
        (
            self.quaternion,
            self.rate,
            self.covariance,
            self.acceleration_psd,
        )
    }
}

pub fn predict(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat7,
    acceleration_psd: Mat3,
    dt: f64,
) -> Result<([f64; 4], [f64; 3], Mat7), &'static str> {
    if !dt.is_finite() || dt < 0.0 {
        return Err("dt must be finite and nonnegative");
    }
    let mut q6 = [[0.0; 6]; 6];
    let dt2 = dt * dt;
    let dt3 = dt2 * dt;
    for i in 0..3 {
        for j in 0..3 {
            q6[i][j] = acceleration_psd[i][j] * (dt3 / 3.0);
            q6[i][j + 3] = -acceleration_psd[i][j] * (dt2 / 2.0);
            q6[i + 3][j] = q6[i][j + 3];
            q6[i + 3][j + 3] = acceleration_psd[i][j] * dt;
        }
    }
    let (q_next, f) = constant_rate_transition(q, w, dt);
    Ok(predict_general(p, q_next, w, f, q6, None))
}

/// `(q+, F)` of `q+ = normalize(Exp(-w dt) q)`, `w+ = w` in the raw seven-state.
///
/// `q` maps inertial to body, so a body rate `w` turns it by `-w dt`. With
/// `p = Exp(-w dt) q`: `d q+ / d q = N(p) L(Exp(-w dt))` (`N` the
/// normalisation Jacobian, `L` the left-product matrix); a rate change `dw`
/// turns `q+` by the left error `-J_l(-w dt) dt dw`, so
/// `d q+ / d w = -G(q+) J_l(-w dt) dt`; `d w+ / d w = I`. `q+` is put in the
/// hemisphere of `q`, with `F`'s quaternion rows.
pub fn constant_rate_transition(q: [f64; 4], w: [f64; 3], dt: f64) -> ([f64; 4], Mat7) {
    let rotation = w.map(|x| -x * dt);
    let increment = rotation_to_q(rotation);
    let product = mul(increment, q);
    let mut q_next = normalize(product);
    let d = increment;
    let left = [
        [d[0], -d[1], -d[2], -d[3]],
        [d[1], d[0], -d[3], d[2]],
        [d[2], d[3], d[0], -d[1]],
        [d[3], -d[2], d[1], d[0]],
    ];
    let n = process_model::normalization_jacobian(product);
    let basis = process_model::quaternion_error_basis(q_next);
    let jl = math_native::so3_left_jacobian(rotation);
    let mut f = identity7();
    for i in 0..4 {
        for j in 0..4 {
            f[i][j] = (0..4).map(|k| n[i][k] * left[k][j]).sum();
        }
        for j in 0..3 {
            f[i][4 + j] = -dt * (0..3).map(|k| basis[i][k] * jl[k][j]).sum::<f64>();
        }
    }
    if dot4(q_next, q) < 0.0 {
        q_next = q_next.map(|x| -x);
        for row in f.iter_mut().take(4) {
            for x in row.iter_mut() {
                *x = -*x;
            }
        }
    }
    (q_next, f)
}

/// `(q+, w+, F, Gamma)`: the RK4 step and its exact raw seven-state derivative.
///
/// The mean is [`process_model::propagate_steps`] of `(q / |q|, w)` with the
/// substep count of the prior rate. `F = S blkdiag(N(q), I)` and
/// `Gamma = d[q+, w+] / du` (7 x m, row-major), `S` the derivative of the
/// RK4 step ([`process_model::propagate_sensitivity`]), `N` the normalisation
/// Jacobian. `q+` is put in the hemisphere of `q`.
#[allow(clippy::type_complexity)]
pub fn dynamics_transition(
    q: [f64; 4],
    w: [f64; 3],
    model: &ProcessModel,
    inputs: &ProcessInputs,
    dt: f64,
) -> Result<([f64; 4], [f64; 3], Mat7, Vec<f64>), &'static str> {
    let n = process_model::normalization_jacobian(q);
    let mut seed = vec![0.0; 49];
    for i in 0..4 {
        for j in 0..4 {
            seed[i * 7 + j] = n[i][j];
        }
    }
    for i in 4..7 {
        seed[i * 7 + i] = 1.0;
    }
    let s = process_model::propagate_sensitivity(
        normalize(q),
        w,
        &seed,
        7,
        model,
        inputs,
        dt,
        process_model::substeps(w, dt),
        None,
        0,
    )?;
    let cols = s.columns;
    let m = cols - 7;
    let mut f: Mat7 = std::array::from_fn(|i| std::array::from_fn(|j| s.jacobian[i * cols + j]));
    let mut gamma: Vec<f64> = (0..7)
        .flat_map(|i| s.jacobian[i * cols + 7..(i + 1) * cols].to_vec())
        .collect();
    let mut q_next = s.quaternion;
    if dot4(q_next, q) < 0.0 {
        q_next = q_next.map(|x| -x);
        for i in 0..4 {
            for x in f[i].iter_mut() {
                *x = -*x;
            }
            for x in gamma[i * m..(i + 1) * m].iter_mut() {
                *x = -*x;
            }
        }
    }
    Ok((q_next, s.rate, f, gamma))
}

/// Propagate with the rigid-body process model.
///
/// The transition is the exact derivative of the RK4 step in the full
/// seven-state ([`dynamics_transition`]); the noise is the Van Loan
/// error-state acceleration `Qd`, lifted to the quaternion tangent space, plus
/// the held actuator noise through the exact command columns.
pub fn predict_dynamics(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat7,
    acceleration_psd: Mat3,
    dt: f64,
    model: &ProcessModel,
    inputs: &ProcessInputs,
) -> Result<([f64; 4], [f64; 3], Mat7), &'static str> {
    if !dt.is_finite() || dt < 0.0 {
        return Err("dt must be finite and nonnegative");
    }
    let q6 =
        process_model::acceleration_noise(normalize(q), w, acceleration_psd, model, inputs, dt)?;
    let (q_next, w_next, f, gamma) = dynamics_transition(q, w, model, inputs, dt)?;
    let held = process_model::held_command_noise(&gamma, 7, model);
    let held: Mat7 = std::array::from_fn(|i| std::array::from_fn(|j| held[i * 7 + j]));
    Ok(predict_general(p, q_next, w_next, f, q6, Some(held)))
}

/// Dynamics prediction when a process model is given, constant rate otherwise.
pub fn predict_with(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat7,
    acceleration_psd: Mat3,
    dt: f64,
    process: process_model::Process,
) -> Result<([f64; 4], [f64; 3], Mat7), &'static str> {
    match process {
        Some((model, inputs)) => predict_dynamics(q, w, p, acceleration_psd, dt, model, inputs),
        None => predict(q, w, p, acceleration_psd, dt),
    }
}

/// Shared seven-state prediction: `F P F^T`, the lifted error-state noise
/// `q6` and the raw-state noise `held`, projected on the tangent space.
fn predict_general(
    p: Mat7,
    q_next: [f64; 4],
    w_next: [f64; 3],
    f: Mat7,
    q6: Mat6,
    held: Option<Mat7>,
) -> ([f64; 4], [f64; 3], Mat7) {
    let mut lift = [[0.0; 6]; 7];
    for j in 0..3 {
        lift[0][j] = -0.5 * q_next[j + 1];
    }
    let sk = skew([q_next[1], q_next[2], q_next[3]]);
    for i in 0..3 {
        for j in 0..3 {
            lift[i + 1][j] = 0.5 * ((if i == j { q_next[0] } else { 0.0 }) - sk[i][j]);
        }
    }
    for i in 0..3 {
        lift[i + 4][i + 3] = 1.0;
    }

    // F * P * F^T + lift * q6 * lift^T
    let fpf = matmul7(matmul7(f, p), transpose7(f));
    let mut lq = [[0.0; 6]; 7];
    for i in 0..7 {
        for j in 0..6 {
            lq[i][j] = (0..6).map(|k| lift[i][k] * q6[k][j]).sum();
        }
    }
    let mut lql = [[0.0; 7]; 7];
    for i in 0..7 {
        for j in 0..7 {
            lql[i][j] = (0..6).map(|k| lq[i][k] * lift[j][k]).sum();
        }
    }
    let mut combined = add7(fpf, lql);
    if let Some(held) = held {
        combined = add7(combined, held);
    }
    let p_next = tangent_covariance(q_next, combined);
    (q_next, w_next, p_next)
}

struct EkfCorrection {
    q: [f64; 4],
    w: [f64; 3],
    p: Mat7,
    s: Mat3,
    nis: f64,
    gain: [[f64; 3]; 7],
    post_residual: [f64; 3],
}

fn correct_detailed(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat7,
    residual: [f64; 3],
    h: [[f64; 7]; 3],
    r: Mat3,
) -> Result<EkfCorrection, &'static str> {
    // P * H^T (7 x 3)
    let mut pht = [[0.0; 3]; 7];
    for i in 0..7 {
        for j in 0..3 {
            pht[i][j] = (0..7).map(|k| p[i][k] * h[j][k]).sum();
        }
    }
    // S = H * P * H^T + R (3 x 3)
    let mut s = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            s[i][j] = (0..7).map(|k| h[i][k] * pht[k][j]).sum::<f64>() + r[i][j];
        }
    }
    let (gain, nis) =
        innovation_gain(s, pht, residual).ok_or("innovation covariance is singular")?;
    let mut delta = [0.0; 7];
    for i in 0..7 {
        delta[i] = (0..3).map(|j| gain[i][j] * residual[j]).sum();
    }
    let mut q_next = [
        q[0] + delta[0],
        q[1] + delta[1],
        q[2] + delta[2],
        q[3] + delta[3],
    ];
    let qnorm = q_next.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !q_next.iter().all(|x| x.is_finite()) || qnorm == 0.0 {
        return Err("EKF quaternion correction is invalid");
    }
    q_next = q_next.map(|x| x / qnorm);
    let w_next = [w[0] + delta[4], w[1] + delta[5], w[2] + delta[6]];

    let mut remainder = identity7();
    for i in 0..7 {
        for j in 0..7 {
            remainder[i][j] -= (0..3).map(|k| gain[i][k] * h[k][j]).sum::<f64>();
        }
    }
    let joseph_left = matmul7(matmul7(remainder, p), transpose7(remainder));
    let mut kr = [[0.0; 3]; 7];
    for i in 0..7 {
        for j in 0..3 {
            kr[i][j] = (0..3).map(|k| gain[i][k] * r[k][j]).sum();
        }
    }
    let mut krk = [[0.0; 7]; 7];
    for i in 0..7 {
        for j in 0..7 {
            krk[i][j] = (0..3).map(|k| kr[i][k] * gain[j][k]).sum();
        }
    }
    let p_next = tangent_covariance(q_next, add7(joseph_left, krk));

    let post_residual = std::array::from_fn(|i| {
        residual[i] - (0..7).map(|j| h[i][j] * delta[j]).sum::<f64>()
    });

    Ok(EkfCorrection {
        q: q_next,
        w: w_next,
        p: p_next,
        s,
        nis,
        gain,
        post_residual,
    })
}

pub fn correct(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat7,
    residual: [f64; 3],
    h: [[f64; 7]; 3],
    r: Mat3,
) -> Result<([f64; 4], [f64; 3], Mat7), &'static str> {
    let c = correct_detailed(q, w, p, residual, h, r)?;
    Ok((c.q, c.w, c.p))
}

pub fn correct_gyro(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat7,
    measured_rate: [f64; 3],
    mounting: Mat3,
    covariance: Mat3,
) -> Result<([f64; 4], [f64; 3], Mat7), &'static str> {
    let predicted = mul3v(mounting, w);
    let residual = [
        measured_rate[0] - predicted[0],
        measured_rate[1] - predicted[1],
        measured_rate[2] - predicted[2],
    ];
    let mut h = [[0.0; 7]; 3];
    for i in 0..3 {
        for j in 0..3 {
            h[i][j + 4] = mounting[i][j];
        }
    }
    correct(q, w, p, residual, h, covariance)
}

pub fn correct_star_tracker(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat7,
    measured: [f64; 4],
    mounting_q: [f64; 4],
    covariance: Mat3,
) -> Result<([f64; 4], [f64; 3], Mat7), &'static str> {
    let mount = normalize(mounting_q);
    let residual = tracker_residual(q, measured, mount);
    let mut h = [[0.0; 7]; 3];
    let jacobian = tracker_jacobian(q, residual, mount);
    for row in 0..3 {
        h[row][..4].copy_from_slice(&jacobian[row]);
    }
    correct(q, w, p, residual, h, covariance)
}

/// Predict and process valid attitude sensor readings from prepared sensor rows.
pub fn step(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat7,
    acceleration_psd: Mat3,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
) -> Result<([f64; 4], [f64; 3], Mat7), &'static str> {
    step_process(q, w, p, acceleration_psd, dt, readings, config, None)
}

/// [`step`] with an optional dynamics process model for the prediction.
#[allow(clippy::too_many_arguments)]
pub fn step_process(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat7,
    acceleration_psd: Mat3,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    process: process_model::Process,
) -> Result<([f64; 4], [f64; 3], Mat7), &'static str> {
    let (mut q, mut w, mut p) = predict_with(q, w, p, acceleration_psd, dt, process)?;
    for i in 0..config.code.len() {
        let kind = config.code[i];
        if !config.enabled[i] || !(SENSOR_GYROSCOPE..=SENSOR_FINE_EARTH_SENSOR).contains(&kind) {
            continue;
        }
        let width = sensor_width(kind);
        let offset = config.offsets[i];
        let Some(value) = readings.get(offset..offset + width) else {
            return Err("sensor reading offset is out of range");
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
            match correct_direction::<7>(q, w, p, config, i, value) {
                Ok(Some(corr)) => {
                    q = corr.quaternion;
                    w = corr.rate;
                    p = corr.covariance;
                }
                Ok(None) => {}
                Err(msg) => config.report_skipped(i, "EKF direction", msg),
            }
            continue;
        }
        let mounting_q = normalize(mul(config.misalignment[i], config.orientation[i]));
        let mut covariance = [[0.0; 3]; 3];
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
            let mut h = [[0.0; 7]; 3];
            let mut residual = [0.0; 3];
            for a in 0..3 {
                h[a][4..].copy_from_slice(&mount[a]);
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
            Err(msg) => config.report_skipped(i, "EKF measurement", msg),
        }
    }
    Ok((q, w, p))
}

/// One subsystem tick for EKF, including diagnostics of the last valid correction.
/// Layout:
/// - `0..4`: quaternion
/// - `4..7`: rate
/// - `7..56`: 7x7 covariance (row-major)
/// - `56..59`: measurement_innovation
/// - `59..68`: measurement_innovation_covariance (3x3)
/// - `68`: normalized_innovation_squared
/// - `69`: normalized_estimation_error_squared
/// - `70..73`: measurement_residual
/// - `73..91`: kalman_gain (6x3 tangent-space gain)
/// - `91..100`: estimated_attitude_covariance (3x3 tangent-space)
/// - `100..109`: estimated_rate_covariance (3x3)
pub fn step_diagnostics(
    state: &mut AttitudeEKF,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    truth: &[f64],
    nees: bool,
) -> Result<[f64; 109], &'static str> {
    step_diagnostics_process(state, dt, readings, config, truth, nees, None)
}

/// [`step_diagnostics`] with an optional dynamics process model.
pub fn step_diagnostics_process(
    state: &mut AttitudeEKF,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    truth: &[f64],
    nees: bool,
    process: process_model::Process,
) -> Result<[f64; 109], &'static str> {
    let (mut q, mut w, mut p) = predict_with(
        state.quaternion,
        state.rate,
        state.covariance,
        state.acceleration_psd,
        dt,
        process,
    )?;
    let mut out = [f64::NAN; 109];
    for i in 0..config.code.len() {
        let kind = config.code[i];
        if !config.enabled[i] || !(SENSOR_GYROSCOPE..=SENSOR_FINE_EARTH_SENSOR).contains(&kind) {
            continue;
        }
        let width = sensor_width(kind);
        let offset = config.offsets[i];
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
            let corr = match correct_direction::<7>(q, w, p, config, i, value) {
                Ok(Some(corr)) => corr,
                Ok(None) => continue,
                Err(msg) => {
                    config.report_skipped(i, "EKF direction", msg);
                    continue;
                }
            };
            let m = corr.width;
            for a in 0..3 {
                out[56 + a] = if a < m { corr.innovation[a] } else { f64::NAN };
                out[70 + a] = if a < m { corr.residual[a] } else { f64::NAN };
                for b in 0..3 {
                    out[59 + a * 3 + b] = if a < m && b < m {
                        corr.innovation_covariance[a][b]
                    } else {
                        f64::NAN
                    };
                }
            }
            out[68] = corr
                .magnetic_nis
                .or_else(|| innovation_nis(corr.innovation_covariance, m, corr.innovation))
                .unwrap_or(f64::NAN);
            let err_j = state_error_jacobian(q);
            for a in 0..6 {
                for b in 0..3 {
                    out[73 + a * 3 + b] = if b < m {
                        (0..7).map(|k| err_j[a][k] * corr.gain[k][b]).sum()
                    } else {
                        f64::NAN
                    };
                }
            }
            mask_diagnostics(&mut out, 56, corr.discarded);
            q = corr.quaternion;
            w = corr.rate;
            p = corr.covariance;
            continue;
        }
        let mount = normalize(mul(config.misalignment[i], config.orientation[i]));
        let mut r = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                r[a][b] = (0..3)
                    .map(|k| config.noise_cholesky[i][a][k] * config.noise_cholesky[i][b][k])
                    .sum();
            }
        }
        let mut h = [[0.0; 7]; 3];
        let mut residual = if kind == SENSOR_GYROSCOPE {
            let rot = dcm(mount);
            for a in 0..3 {
                for b in 0..3 {
                    h[a][b + 4] = rot[a][b];
                }
            }
            let predicted = mul3v(rot, w);
            std::array::from_fn(|j| value[j] - config.bias[i][j] - predicted[j])
        } else {
            let meas = [value[0], value[1], value[2], value[3]];
            let residual = tracker_residual(q, meas, mount);
            let jacobian = tracker_jacobian(q, residual, mount);
            for row in 0..3 {
                h[row][..4].copy_from_slice(&jacobian[row]);
            }
            residual
        };
        let mut saturation = Saturation::new(config, i, value);
        if !saturation.linear(
            p.as_flattened(),
            h.as_flattened_mut(),
            &mut residual,
            r.as_flattened_mut(),
        ) {
            continue;
        }
        let corr = match correct_detailed(q, w, p, residual, h, r) {
            Ok(corr) => corr,
            Err(msg) => {
                config.report_skipped(i, "EKF measurement", msg);
                continue;
            }
        };
        out[56..59].copy_from_slice(&residual);
        for a in 0..3 {
            for b in 0..3 {
                out[59 + a * 3 + b] = corr.s[a][b];
            }
        }
        out[68] = corr.nis;
        out[70..73].copy_from_slice(&corr.post_residual);
        let err_j = state_error_jacobian(q);
        for a in 0..6 {
            for b in 0..3 {
                out[73 + a * 3 + b] = (0..7).map(|k| err_j[a][k] * corr.gain[k][b]).sum();
            }
        }
        mask_diagnostics(&mut out, 56, saturation.discarded());
        q = corr.q;
        w = corr.w;
        p = corr.p;
    }

    out[..4].copy_from_slice(&q);
    out[4..7].copy_from_slice(&w);
    for a in 0..7 {
        for b in 0..7 {
            out[7 + a * 7 + b] = p[a][b];
        }
    }
    let err_j = state_error_jacobian(q);
    let mut err_cov = [[0.0; 6]; 6];
    let mut jp = [[0.0; 7]; 6];
    for a in 0..6 {
        for b in 0..7 {
            jp[a][b] = (0..7).map(|k| err_j[a][k] * p[k][b]).sum();
        }
    }
    for a in 0..6 {
        for b in 0..6 {
            err_cov[a][b] = (0..7).map(|k| jp[a][k] * err_j[b][k]).sum();
        }
    }
    for a in 0..3 {
        for b in 0..3 {
            out[91 + a * 3 + b] = err_cov[a][b];
            out[100 + a * 3 + b] = err_cov[a + 3][b + 3];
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
        out[69] = super::innovation::attitude_nees(&err_cov, &error);
    }
    state.quaternion = q;
    state.rate = w;
    state.covariance = p;
    Ok(out)
}

/// Star-tracker residual `Log(z (M q)*)`, with the reading `z` taken in the
/// hemisphere of `M q` (`mount` the unit mounting quaternion `M`).
pub fn tracker_residual(q: [f64; 4], measured: [f64; 4], mount: [f64; 4]) -> [f64; 3] {
    let predicted = mul(mount, q);
    let obs = if dot4(measured, predicted) < 0.0 {
        measured.map(|x| -x)
    } else {
        measured
    };
    quaternion_to_rotation_vector(mul(obs, conjugate(predicted)))
}

/// `H = -d residual / d q` of [`tracker_residual`] in the four raw components of `q`.
///
/// `residual` is that residual at `q` and `mount` the unit mounting
/// quaternion. With `P = M q` and `residual = Log(z P*)`, a left change
/// `Exp(e) q` turns `P` into `Exp(R(M) e) P`, so the residual becomes
/// `Log(Exp(residual) Exp(-R(M) e))`: `-J_r(residual)^-1 R(M) e` to first
/// order, with `J_r(v)^-1 = J_l(-v)^-1`. The raw components enter through
/// `quaternion_error_jacobian`, which includes the normalisation.
pub fn tracker_jacobian(q: [f64; 4], residual: [f64; 3], mount: [f64; 4]) -> [[f64; 4]; 3] {
    let left = math_native::matmul3(
        math_native::so3_left_jacobian_inverse(residual.map(|x| -x)),
        dcm(mount),
    );
    let lift = math_native::quaternion_error_jacobian(q);
    std::array::from_fn(|row| {
        std::array::from_fn(|col| (0..3).map(|k| left[row][k] * lift[k][col]).sum())
    })
}

fn state_error_jacobian(q: [f64; 4]) -> [[f64; 7]; 6] {
    let mut j = [[0.0; 7]; 6];
    for i in 0..3 {
        j[i][0] = -2.0 * q[i + 1];
    }
    let sk = skew([q[1], q[2], q[3]]);
    for a in 0..3 {
        for b in 0..3 {
            j[a][b + 1] = 2.0 * ((if a == b { q[0] } else { 0.0 }) + sk[a][b]);
        }
    }
    for i in 0..3 {
        j[i + 3][i + 4] = 1.0;
    }
    j
}

fn tangent_covariance(q: [f64; 4], p: Mat7) -> Mat7 {
    let mut proj = identity7();
    for i in 0..4 {
        for j in 0..4 {
            proj[i][j] -= q[i] * q[j];
        }
    }
    sym7(matmul7(matmul7(proj, p), transpose7(proj)))
}

fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn identity7() -> Mat7 {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }))
}

fn matmul7(a: Mat7, b: Mat7) -> Mat7 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..7).map(|k| a[i][k] * b[k][j]).sum()))
}

fn transpose7(a: Mat7) -> Mat7 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

fn add7(a: Mat7, b: Mat7) -> Mat7 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}

fn sym7(a: Mat7) -> Mat7 {
    std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (a[i][j] + a[j][i])))
}
