//! Six-error-state unscented Kalman filter (UKF) with stack-allocated arrays.

use crate::runtime_codes::{
    sensor_residual_width, sensor_width, SENSOR_AUTONOMOUS_STAR_TRACKER, SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GYROSCOPE,
};
use std::f64::consts::PI;

use super::attitude_mekf::SensorConfig;
use super::base::{AttitudeEstimator, Mat3, Mat6};
use super::direction_correction::{
    coarse_sun_censoring, direction_prediction_ungated, fine_pole_weights, innovation_nis,
    innovation_solve, latent_prediction_ungated, non_detection_sigma_terms, non_detection_valid,
    outside_fov_angle,
};
use super::process_model::{self, Process, ProcessInputs, ProcessModel};
use math_native::{
    dot3, qconj as conjugate, quat_to_mat3 as dcm, quat_to_rotvec as quaternion_to_rotation_vector,
    rotvec_to_quat as rotation_to_q, so3_left_jacobian,
};
pub(crate) use math_native::{mv3 as mul3v, qmul as mul, qnormalize_unchecked as normalize};

use super::direction_correction::raw_magnetic_prediction;
use super::saturation::{mask_diagnostics, Saturation};

pub const COVARIANCE_SIZE: usize = 6;
pub(crate) const SIGMA_COUNT: usize = 2 * COVARIANCE_SIZE + 1;

/// Radians. Limit the sigma quaternion vector norm to 0.95 to avoid
/// the half-turn branch cut in rotation-vector coordinates.
#[inline]
pub(crate) fn chart_limit_angle() -> f64 {
    2.0 * 0.95_f64.asin()
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeSequentialUKF {
    pub base: AttitudeEstimator,
    pub alpha: f64,
    pub beta: f64,
    pub kappa: f64,
    /// `true`: a fine Sun/Earth update adds to its noise covariance `R` the
    /// covariance of the angle curvature the sigma points miss, computed from
    /// the prior by `second_order_noise`. No tuning parameter. Default `true`.
    pub fine_sensor_underweighting: bool,
    /// Off by default. When set, a fine Sun or fine Earth sensor that returns
    /// no reading is used as "target outside the field of view".
    pub fine_sensor_no_reading_update: bool,
}

impl AttitudeSequentialUKF {
    pub const COVARIANCE_SIZE: usize = COVARIANCE_SIZE;

    pub fn new(
        base: AttitudeEstimator,
        alpha: f64,
        beta: f64,
        kappa: f64,
    ) -> Result<Self, &'static str> {
        validate_ukf_params(alpha, beta, kappa)?;
        Ok(Self {
            base,
            alpha,
            beta,
            kappa,
            fine_sensor_underweighting: true,
            fine_sensor_no_reading_update: false,
        })
    }

    /// Same estimator with the fine-sensor underweighting switched on or off.
    pub fn with_fine_sensor_underweighting(mut self, enabled: bool) -> Self {
        self.fine_sensor_underweighting = enabled;
        self
    }

    /// Switch the no-reading update of the fine Sun and fine Earth sensors.
    pub fn with_fine_sensor_no_reading_update(mut self, enabled: bool) -> Self {
        self.fine_sensor_no_reading_update = enabled;
        self
    }

    pub fn ukf_params(&self) -> [f64; 3] {
        [self.alpha, self.beta, self.kappa]
    }
}

pub(crate) fn validate_ukf_params(alpha: f64, beta: f64, kappa: f64) -> Result<f64, &'static str> {
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err("alpha must be finite and positive");
    }
    if !beta.is_finite() {
        return Err("beta must be finite");
    }
    if !kappa.is_finite() {
        return Err("kappa must be finite");
    }
    let scale = alpha * alpha * (COVARIANCE_SIZE as f64 + kappa);
    if scale <= 0.0 {
        return Err("alpha and kappa must give a positive UKF scale");
    }
    Ok(scale)
}

/// Covariance of the fine-sensor angle curvature the sigma points miss
/// (measurement underweighting by the second-order term; Zanetti, DeMars and
/// Bishop, "Underweighting Nonlinear Measurements", JGCD 33(5), 2010).
///
/// To second order in the attitude error `e` the angles are
/// `h + H e + (1/2) e^T H_a e`, and for a Gaussian prior `P = C C^T` the last
/// term has covariance `B_ab = (1/2) tr(H_a P H_b P) = (1/2) sum_ij M_a,ij M_b,ij`
/// with `M_a = C^T H_a C`. The sigma points `+-gamma c_i` move along one column
/// of `C` at a time, so the second-order part of their spread `P_zz` is
/// `(gamma^2 / 4) sum_i M_a,ii M_b,ii + ((beta - alpha^2) / 4) t_a t_b` with
/// `t_a = tr(M_a)`: the `i = j` terms and a trace term, and none of the
/// `i != j` terms. Only those are added: `sum_{i<j} M_a,ij M_b,ij`.
///
/// With the defaults (`gamma^2 = 6`, `beta - alpha^2 = 1`) the sigma points
/// hold `1.5 sum_i M_ii^2 + 0.25 t^2` where a Gaussian prior gives
/// `0.5 sum_i M_ii^2`, so the total is conservative (above the Gaussian
/// value). For a small `alpha`, which includes a wide prior whose spread the
/// chart limit shrinks, the `i = j` weight goes to zero and only the trace
/// term `(beta / 4) t_a t_b` is left: covering the `i = j` terms then relies
/// on `beta = 2`.
///
/// `gamma^2 M_ij` is the four-point second difference of the angles at
/// `(+-gamma c_i +- gamma c_j) / 2`, half-way between sigma points. The sigma
/// offsets `gamma c_i` are the attitude part of `dx_pts` and `gamma^2` is
/// `0.5 / w_m[1]`. The term scales with the fourth power of the prior width and
/// never reaches exactly zero: for a 1 mrad sensor it is about as large as `R`
/// at a 0.05 rad prior and below 1% of `R` under about 0.01 rad (a few percent
/// for a target near the edge of the field of view).
/// Returns `None` if an angle is not finite. A reference error from
/// `direction_prediction_ungated` cannot occur first here: the caller's sigma
/// point loop has already evaluated the same sensor and returned it.
pub(crate) fn second_order_noise(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
    dx_pts: &[[f64; 6]; SIGMA_COUNT],
    w_m: &[f64; SIGMA_COUNT],
    z_center: [f64; 3],
) -> Result<Option<[[f64; 2]; 2]>, &'static str> {
    let mut extra = [[0.0; 2]; 2];
    for a in 0..COVARIANCE_SIZE {
        let u = [dx_pts[1 + a][0], dx_pts[1 + a][1], dx_pts[1 + a][2]];
        if u == [0.0; 3] {
            continue;
        }
        for b in (a + 1)..COVARIANCE_SIZE {
            let v = [dx_pts[1 + b][0], dx_pts[1 + b][1], dx_pts[1 + b][2]];
            if v == [0.0; 3] {
                continue;
            }
            let mut diff = [0.0; 2];
            for corner in 0..4 {
                let su = if corner < 2 { 0.5 } else { -0.5 };
                let sv = if corner % 2 == 0 { 0.5 } else { -0.5 };
                let offset = [su * u[0] + sv * v[0], su * u[1] + sv * v[1], su * u[2] + sv * v[2]];
                let (_, z) =
                    direction_prediction_ungated(config, index, normalize(mul(rotation_to_q(offset), q)))?;
                for j in 0..2 {
                    diff[j] += 4.0 * su * sv * wrap_angle(z[j] - z_center[j]);
                }
            }
            for value in &mut diff[..2] {
                *value *= 2.0 * w_m[1];
            }
            for j in 0..2 {
                for k in 0..2 {
                    extra[j][k] += diff[j] * diff[k];
                }
            }
        }
    }
    if extra.iter().flatten().all(|x| x.is_finite()) {
        Ok(Some(extra))
    } else {
        Ok(None)
    }
}

fn ukf_weights(alpha: f64, beta: f64, kappa: f64) -> Result<(f64, [f64; SIGMA_COUNT], [f64; SIGMA_COUNT]), &'static str> {
    let scale = validate_ukf_params(alpha, beta, kappa)?;
    let n = COVARIANCE_SIZE as f64;
    let lam = scale - n;
    let gamma = scale.sqrt();
    let mut w_m = [0.5 / scale; SIGMA_COUNT];
    let mut w_c = [0.5 / scale; SIGMA_COUNT];
    w_m[0] = lam / scale;
    w_c[0] = lam / scale + (1.0 - alpha * alpha + beta);
    Ok((gamma, w_m, w_c))
}

/// Returns the alpha that keeps every sigma point below the chart limit.
///
/// Shrinks the whole sigma set instead of clipping single points so the weights
/// for the returned alpha reproduce `factor * factor^T` exactly.
pub(crate) fn chart_limited_alpha(alpha: f64, kappa: f64, factor: &Mat6) -> f64 {
    let largest = (0..COVARIANCE_SIZE)
        .map(|i| {
            let column = [factor[0][i], factor[1][i], factor[2][i]];
            dot3(column, column).sqrt()
        })
        .fold(0.0, f64::max);
    let root = (COVARIANCE_SIZE as f64 + kappa).sqrt();
    let spread = alpha * root * largest;
    if spread.is_finite() && spread > chart_limit_angle() {
        return chart_limit_angle() / (root * largest);
    }
    alpha
}

// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn jacobi_eigh6(mut a: Mat6) -> ([f64; 6], Mat6) {
    let mut v = identity6();
    for _ in 0..(64 * 6 * 6) {
        let mut p = 0;
        let mut q = 1;
        let mut largest = 0.0_f64;
        for i in 0..6 {
            for j in i + 1..6 {
                let val = a[i][j].abs();
                if val > largest {
                    largest = val;
                    p = i;
                    q = j;
                }
            }
        }
        if largest < 1e-15 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..6 {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
        for k in 0..6 {
            let vkp = v[k][p];
            let vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    let vals = std::array::from_fn(|i| a[i][i]);
    (vals, v)
}

pub(crate) fn cholesky6(a: Mat6) -> Result<Mat6, &'static str> {
    let mut l = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return Err("covariance matrix is not positive definite");
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok(l)
}

// Gershgorin gives a lower eigenvalue bound of 1 - radius for unit-diagonal
// correlations. Keep a wide margin above the 1e-12 eigenvalue repair threshold.
pub(crate) fn correlation_is_well_conditioned(
    n: usize,
    entry: impl Fn(usize, usize) -> f64,
) -> bool {
    (0..n).all(|i| {
        let radius: f64 = (0..n).filter(|&j| i != j).map(|j| entry(i, j).abs()).sum();
        radius < 1.0 - 1.0e-8
    })
}

// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn cholesky_psd(p: Mat6) -> Result<Mat6, &'static str> {
    if p.iter().flatten().any(|x| !x.is_finite()) {
        return Err("UKF covariance must be finite");
    }
    let p_sym = sym6(p);
    let mut d = [0.0; 6];
    let mut has_positive = false;
    for i in 0..6 {
        if p_sym[i][i] > 0.0 {
            d[i] = p_sym[i][i].sqrt();
            has_positive = true;
        }
    }
    if !has_positive {
        return Ok([[0.0; 6]; 6]);
    }
    let mut c_mat = identity6();
    for i in 0..6 {
        if d[i] > 0.0 {
            for j in (i + 1)..6 {
                if d[j] > 0.0 {
                    let val = p_sym[i][j] / (d[i] * d[j]);
                    c_mat[i][j] = val;
                    c_mat[j][i] = val;
                }
            }
        }
    }
    let mut l_c = if correlation_is_well_conditioned(6, |i, j| c_mat[i][j]) {
        cholesky6(c_mat)?
    } else {
        let (mut vals, vecs) = jacobi_eigh6(c_mat);
        let min_val = vals.iter().copied().fold(f64::INFINITY, f64::min);
        if min_val > 1.0e-12 {
            cholesky6(c_mat)?
        } else {
            for v in &mut vals {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            let mut reconstructed = [[0.0; 6]; 6];
            for i in 0..6 {
                for j in 0..6 {
                    let mut sum = if i == j { 1.0e-12 } else { 0.0 };
                    for k in 0..6 {
                        sum += vecs[i][k] * vals[k] * vecs[j][k];
                    }
                    reconstructed[i][j] = sum;
                }
            }
            cholesky6(sym6(reconstructed))?
        }
    };
    for i in 0..6 {
        for j in 0..=i {
            l_c[i][j] *= d[i];
        }
    }
    Ok(l_c)
}

/// Weighted manifold mean solving sum(w_i * log(q_i * mean^-1)) = 0.
pub fn quaternion_mean(quaternions: &[[f64; 4]; SIGMA_COUNT], weights: &[f64; SIGMA_COUNT]) -> [f64; 4] {
    let mut normalized = [[0.0; 4]; SIGMA_COUNT];
    for i in 0..SIGMA_COUNT {
        normalized[i] = normalize(quaternions[i]);
    }
    let mut mean = normalized[0];
    let mut deviations = [[0.0; 3]; SIGMA_COUNT];
    for _ in 0..32 {
        let mean_conj = conjugate(mean);
        let mut scale = 0.0;
        let mut residual = [0.0; 3];
        for i in 0..SIGMA_COUNT {
            let dev = quaternion_to_rotation_vector(mul(normalized[i], mean_conj));
            deviations[i] = dev;
            let dev_norm = dot3(dev, dev).sqrt();
            scale += weights[i].abs() * dev_norm;
            residual[0] += weights[i] * dev[0];
            residual[1] += weights[i] * dev[1];
            residual[2] += weights[i] * dev[2];
        }
        let residual_norm = dot3(residual, residual).sqrt();
        let tolerance = 1.0e-12 + 64.0 * f64::EPSILON * scale;
        if residual_norm <= tolerance {
            return mean;
        }
        let factor = 1.0_f64.min((0.5 * PI) / residual_norm.max(1.0e-15));
        let step = [
            residual[0] * factor,
            residual[1] * factor,
            residual[2] * factor,
        ];
        let mut improved = false;
        let mut alpha = 1.0;
        for _ in 0..16 {
            let candidate = normalize(mul(
                rotation_to_q([alpha * step[0], alpha * step[1], alpha * step[2]]),
                mean,
            ));
            let cand_conj = conjugate(candidate);
            let mut cand_residual = [0.0; 3];
            for i in 0..SIGMA_COUNT {
                let dev = quaternion_to_rotation_vector(mul(normalized[i], cand_conj));
                cand_residual[0] += weights[i] * dev[0];
                cand_residual[1] += weights[i] * dev[1];
                cand_residual[2] += weights[i] * dev[2];
            }
            if dot3(cand_residual, cand_residual).sqrt() < residual_norm {
                mean = candidate;
                improved = true;
                break;
            }
            alpha *= 0.5;
        }
        if !improved {
            break;
        }
    }
    mean
}

#[allow(clippy::type_complexity)]
pub(crate) fn sigma_points(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    alpha: f64,
    beta: f64,
    kappa: f64,
) -> Result<
    (
        [[f64; 4]; SIGMA_COUNT],
        [[f64; 3]; SIGMA_COUNT],
        [f64; SIGMA_COUNT],
        [f64; SIGMA_COUNT],
    ),
    &'static str,
> {
    let chol = cholesky_psd(p)?;
    let (gamma, w_m, w_c) = ukf_weights(chart_limited_alpha(alpha, kappa, &chol), beta, kappa)?;
    let mut q_pts = [[0.0; 4]; SIGMA_COUNT];
    let mut w_pts = [[0.0; 3]; SIGMA_COUNT];
    q_pts[0] = normalize(q);
    w_pts[0] = w;
    for i in 0..COVARIANCE_SIZE {
        let d_theta = [gamma * chol[0][i], gamma * chol[1][i], gamma * chol[2][i]];
        let d_omega = [gamma * chol[3][i], gamma * chol[4][i], gamma * chol[5][i]];
        // Normalizing the center again can create a false measurement spread.
        if d_theta == [0.0; 3] {
            q_pts[1 + i] = q_pts[0];
            q_pts[1 + COVARIANCE_SIZE + i] = q_pts[0];
        } else {
            let dq = rotation_to_q(d_theta);
            q_pts[1 + i] = normalize(mul(dq, q_pts[0]));
            q_pts[1 + COVARIANCE_SIZE + i] = normalize(mul(conjugate(dq), q_pts[0]));
        }
        w_pts[1 + i] = [w[0] + d_omega[0], w[1] + d_omega[1], w[2] + d_omega[2]];
        w_pts[1 + COVARIANCE_SIZE + i] = [w[0] - d_omega[0], w[1] - d_omega[1], w[2] - d_omega[2]];
    }
    Ok((q_pts, w_pts, w_m, w_c))
}

pub(crate) fn state_deviations(
    q_pts: &[[f64; 4]; SIGMA_COUNT],
    w_pts: &[[f64; 3]; SIGMA_COUNT],
    q_ref: [f64; 4],
    w_ref: [f64; 3],
) -> [[f64; 6]; SIGMA_COUNT] {
    let mut deviations = [[0.0; 6]; SIGMA_COUNT];
    // For identical attitudes, q * conjugate(q) can invent a small rotation.
    let fixed_attitude = q_pts.iter().all(|q| *q == q_pts[0]);
    let q_ref_conj = conjugate(q_ref);
    for k in 0..SIGMA_COUNT {
        let d_theta = if fixed_attitude {
            [0.0; 3]
        } else {
            quaternion_to_rotation_vector(mul(q_pts[k], q_ref_conj))
        };
        deviations[k][0] = d_theta[0];
        deviations[k][1] = d_theta[1];
        deviations[k][2] = d_theta[2];
        deviations[k][3] = w_pts[k][0] - w_ref[0];
        deviations[k][4] = w_pts[k][1] - w_ref[1];
        deviations[k][5] = w_pts[k][2] - w_ref[2];
    }
    deviations
}

/// Propagate sigma points and add continuous white angular-acceleration noise.
pub fn predict(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    alpha: f64,
    beta: f64,
    kappa: f64,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    if !dt.is_finite() || dt < 0.0 {
        return Err("dt must be finite and nonnegative");
    }
    // Recombining identical sigma points can invent uncertainty at zero dt.
    if dt == 0.0 {
        validate_ukf_params(alpha, beta, kappa)?;
        if p.iter().flatten().any(|x| !x.is_finite()) {
            return Err("UKF covariance must be finite");
        }
        return Ok((normalize(q), w, p));
    }
    let (q_pts, w_pts, w_m, w_c) = sigma_points(q, w, p, alpha, beta, kappa)?;
    let mut q_prop = [[0.0; 4]; SIGMA_COUNT];
    let mut w_mean = [0.0; 3];
    for k in 0..SIGMA_COUNT {
        let increment = rotation_to_q([-w_pts[k][0] * dt, -w_pts[k][1] * dt, -w_pts[k][2] * dt]);
        q_prop[k] = normalize(mul(increment, q_pts[k]));
        w_mean[0] += w_m[k] * w_pts[k][0];
        w_mean[1] += w_m[k] * w_pts[k][1];
        w_mean[2] += w_m[k] * w_pts[k][2];
    }
    let q_mean = quaternion_mean(&q_prop, &w_m);
    let deviations = state_deviations(&q_prop, &w_pts, q_mean, w_mean);

    let dt2 = dt * dt * 0.5;
    let dt3 = dt * dt * dt / 3.0;
    let mut p_pred = [[0.0; 6]; 6];
    for a in 0..6 {
        for b in 0..6 {
            let mut sum = 0.0;
            for k in 0..SIGMA_COUNT {
                sum += w_c[k] * deviations[k][a] * deviations[k][b];
            }
            p_pred[a][b] = sum;
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            p_pred[i][j] += acceleration_psd[i][j] * dt3;
            let cross = -acceleration_psd[i][j] * dt2;
            p_pred[i][j + 3] += cross;
            p_pred[i + 3][j] += cross;
            p_pred[i + 3][j + 3] += acceleration_psd[i][j] * dt;
        }
    }
    Ok((q_mean, w_mean, sym6(p_pred)))
}

/// Propagate sigma points through the rigid-body process model.
///
/// The additive noise is the Van Loan `Qd` of the error-state Jacobian at the
/// prior mean plus the held actuator-noise term `Gamma Q_u Gamma^T`, with
/// `Gamma` the exact derivative of the prior mean's RK4 step with respect to
/// the held commands ([`process_model::discrete_noise`]).
pub fn predict_dynamics(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    alpha: f64,
    beta: f64,
    kappa: f64,
    model: &ProcessModel,
    inputs: &ProcessInputs,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    if !dt.is_finite() || dt < 0.0 {
        return Err("dt must be finite and nonnegative");
    }
    if dt == 0.0 {
        return predict(q, w, p, acceleration_psd, dt, alpha, beta, kappa);
    }
    let (q_pts, w_pts, w_m, w_c) = sigma_points(q, w, p, alpha, beta, kappa)?;
    let mut q_prop = [[0.0; 4]; SIGMA_COUNT];
    let mut w_prop = [[0.0; 3]; SIGMA_COUNT];
    let mut w_mean = [0.0; 3];
    for k in 0..SIGMA_COUNT {
        let (qk, wk) = process_model::propagate(q_pts[k], w_pts[k], model, inputs, dt)?;
        q_prop[k] = qk;
        w_prop[k] = wk;
        for i in 0..3 {
            w_mean[i] += w_m[k] * wk[i];
        }
    }
    let q_mean = quaternion_mean(&q_prop, &w_m);
    let deviations = state_deviations(&q_prop, &w_prop, q_mean, w_mean);
    let noise = process_model::discrete_noise(q, w, acceleration_psd, model, inputs, dt)?;
    let mut p_pred = [[0.0; 6]; 6];
    for a in 0..6 {
        for b in 0..6 {
            let mut sum = 0.0;
            for k in 0..SIGMA_COUNT {
                sum += w_c[k] * deviations[k][a] * deviations[k][b];
            }
            p_pred[a][b] = sum + noise[a][b];
        }
    }
    Ok((q_mean, w_mean, sym6(p_pred)))
}

/// Dynamics prediction when a process model is given, constant rate otherwise.
pub fn predict_with(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    alpha: f64,
    beta: f64,
    kappa: f64,
    process: Process,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    match process {
        Some((model, inputs)) => {
            predict_dynamics(q, w, p, acceleration_psd, dt, alpha, beta, kappa, model, inputs)
        }
        None => predict(q, w, p, acceleration_psd, dt, alpha, beta, kappa),
    }
}

pub(crate) struct UnscentedCorrection {
    pub(crate) q: [f64; 4],
    pub(crate) w: [f64; 3],
    pub(crate) p: Mat6,
    pub(crate) gain: [[f64; 3]; 6],
    pub(crate) p_zz: Mat3,
}

// Joseph form for a gyro with H = [0, mount]. Keep the prior and sensor
// contributions separate to avoid subtracting nearly equal covariances.
// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn gyro_posterior(p: Mat6, gain: [[f64; 3]; 6], mount: Mat3, r: Mat3) -> Mat6 {
    let mut map = identity6();
    for i in 0..6 {
        for j in 0..3 {
            for k in 0..3 {
                map[i][j + 3] -= gain[i][k] * mount[k][j];
            }
        }
    }
    let mut post = matmul6(matmul6(map, p), transpose6(map));
    for i in 0..6 {
        let kr = mul3v(r, gain[i]);
        for j in 0..6 {
            for k in 0..3 {
                post[i][j] += kr[k] * gain[j][k];
            }
        }
    }
    post
}

pub(crate) fn correct_unscented(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    dx_pts: &[[f64; 6]; SIGMA_COUNT],
    dz_pts: &[[f64; 3]; SIGMA_COUNT],
    w_c: &[f64; SIGMA_COUNT],
    r: Mat3,
    residual: [f64; 3],
    width: usize,
    gyro_mount: Option<Mat3>,
) -> Result<UnscentedCorrection, &'static str> {
    let mut p_zz = [[0.0; 3]; 3];
    for a in 0..width {
        for b in 0..width {
            let mut sum = r[a][b];
            for k in 0..SIGMA_COUNT {
                sum += w_c[k] * dz_pts[k][a] * dz_pts[k][b];
            }
            p_zz[a][b] = sum;
        }
    }
    for a in 0..width {
        for b in a + 1..width {
            let avg = 0.5 * (p_zz[a][b] + p_zz[b][a]);
            p_zz[a][b] = avg;
            p_zz[b][a] = avg;
        }
    }

    let mut p_xz = [[0.0; 3]; 6];
    for a in 0..6 {
        for b in 0..width {
            let mut sum = 0.0;
            for k in 0..SIGMA_COUNT {
                sum += w_c[k] * dx_pts[k][a] * dz_pts[k][b];
            }
            p_xz[a][b] = sum;
        }
    }

    // Solve P_zz K^T = P_xz^T rather than forming inv(P_zz).
    let mut a_zz = [0.0; 9];
    let mut gain_t = [0.0; 18];
    for i in 0..width {
        a_zz[i * width..(i + 1) * width].copy_from_slice(&p_zz[i][..width]);
        for j in 0..6 {
            gain_t[i * 6 + j] = p_xz[j][i];
        }
    }
    innovation_solve(&a_zz, width, &mut gain_t, 6).ok_or("innovation covariance is singular")?;
    let mut gain = [[0.0; 3]; 6];
    for a in 0..6 {
        for b in 0..width {
            gain[a][b] = gain_t[b * 6 + a];
        }
    }

    let mut delta = [0.0; 6];
    for a in 0..6 {
        let mut sum = 0.0;
        for b in 0..width {
            sum += gain[a][b] * residual[b];
        }
        delta[a] = sum;
    }

    let q_next = normalize(mul(rotation_to_q([delta[0], delta[1], delta[2]]), q));
    let w_next = [w[0] + delta[3], w[1] + delta[4], w[2] + delta[5]];

    let p_raw = if let Some(mount) = gyro_mount {
        gyro_posterior(p, gain, mount, r)
    } else {
        // p_raw = p - gain * p_zz * gain^T
        let mut gp = [[0.0; 3]; 6];
        for a in 0..6 {
            for b in 0..width {
                let mut sum = 0.0;
                for k in 0..width {
                    sum += gain[a][k] * p_zz[k][b];
                }
                gp[a][b] = sum;
            }
        }
        let mut p_raw = [[0.0; 6]; 6];
        for a in 0..6 {
            for b in 0..6 {
                let mut sum = 0.0;
                for k in 0..width {
                    sum += gp[a][k] * gain[b][k];
                }
                p_raw[a][b] = p[a][b] - sum;
            }
        }
        p_raw
    };

    let mut reset = identity6();
    let jl = so3_left_jacobian([delta[0], delta[1], delta[2]]);
    for i in 0..3 {
        for j in 0..3 {
            reset[i][j] = jl[i][j];
        }
    }
    let p_next = sym6(matmul6(matmul6(reset, p_raw), transpose6(reset)));

    Ok(UnscentedCorrection {
        q: q_next,
        w: w_next,
        p: p_next,
        gain,
        p_zz,
    })
}

pub(crate) fn sensor_noise_matrix(kind: i64, width: usize, chol_i: &[[f64; 6]; 6], scalars_i: [f64; 3]) -> Mat3 {
    let mut r = [[0.0; 3]; 3];
    if kind == SENSOR_COARSE_SUN_SENSOR {
        r[0][0] = scalars_i[2] * scalars_i[2];
        return r;
    }
    for a in 0..width {
        for b in 0..width {
            let mut sum = 0.0;
            for k in 0..width {
                sum += chol_i[a][k] * chol_i[b][k];
            }
            r[a][b] = sum;
        }
    }
    r
}

#[inline]
pub(crate) fn wrap_angle(v: f64) -> f64 {
    (v + PI).rem_euclid(2.0 * PI) - PI
}

/// Local circular prediction for a fine Sun or Earth sensor. Limit the
/// angular shift by forward support and the paired projections at a pole.
/// See the estimator guide. Relative angles keep equal predictions exact.
/// `poles` holds each point's weight from `fine_pole_weights`: a point at a
/// projection pole takes the centre's angle.
pub(crate) fn circular_mean(angles: &[f64], weights: &[f64], poles: &[f64]) -> f64 {
    let first = angles[0];
    let n = angles.len() / 2;
    let projection = |k: usize| poles[k] * (angles[k] - first).cos() + (1.0 - poles[k]);
    let mut sine = 0.0;
    let mut cosine = 0.0;
    let mut bound = 1.0_f64;
    for (k, (&angle, &weight)) in angles.iter().zip(weights).enumerate() {
        let relative = angle - first;
        sine += weight * (poles[k] * relative.sin());
        cosine += weight * projection(k);
        if k > 0 && k <= n {
            let pair = projection(k).abs() + projection(k + n).abs();
            bound = bound.min(pair);
        }
    }
    if cosine > 1e-12 {
        bound = bound.min(cosine);
        let value = first + sine.atan2(cosine).clamp(-bound, bound);
        if value > std::f64::consts::PI {
            value - 2.0 * std::f64::consts::PI
        } else if value < -std::f64::consts::PI {
            value + 2.0 * std::f64::consts::PI
        } else {
            value
        }
    } else {
        first
    }
}

/// Replace the angle column by its local deviations and return the
/// circular prediction and the unresolved variance of the two possible
/// lifts near the antipode. Near a projection pole (`poles[k] < 1`) a
/// point's angle is its own with probability `poles[k]` and the centre's
/// otherwise, and the mean and variance are those of that mixture. See the
/// estimator guide.
pub(crate) fn fine_deviations(angles: &mut [f64], weights: &[f64], poles: &[f64]) -> (f64, f64) {
    let mean = circular_mean(angles, weights, poles);
    for angle in angles.iter_mut() {
        *angle = wrap_angle(*angle - mean);
    }
    let centre = angles[0];
    let mut spread = 0.0;
    for k in 1..angles.len() {
        spread += weights[k]
            * (poles[k] * (angles[k] * angles[k]) + (1.0 - poles[k]) * (centre * centre));
    }
    let width = (spread / (4.0 * PI)).min(0.5 * PI);
    let mut extra = 0.0;
    for (k, slot) in angles.iter_mut().enumerate().skip(1) {
        let mut angle = *slot;
        let gap = PI - angle.abs();
        let mut variance = 0.0;
        if gap < width {
            let x = gap / width;
            let sign_mean = 0.5 * x * (3.0 - x * x);
            angle = (PI * sign_mean - gap).copysign(angle);
            variance = (PI * PI) * (1.0 - sign_mean * sign_mean);
        }
        let rho = poles[k];
        if rho < 1.0 {
            let offset = angle - centre;
            variance = rho * variance + rho * (1.0 - rho) * (offset * offset);
            angle = rho * angle + (1.0 - rho) * centre;
        }
        *slot = angle;
        extra += weights[k] * variance;
    }
    (mean, extra)
}

pub(crate) fn record_measurement_diagnostics(
    out: &mut [f64; 96],
    width: usize,
    residual: [f64; 3],
    p_zz: Mat3,
    post_residual: [f64; 3],
    gain: [[f64; 3]; 6],
) {
    for a in 0..3 {
        out[43 + a] = if a < width { residual[a] } else { f64::NAN };
        out[57 + a] = if a < width { post_residual[a] } else { f64::NAN };
        for b in 0..3 {
            out[46 + a * 3 + b] = if a < width && b < width {
                p_zz[a][b]
            } else {
                f64::NAN
            };
        }
    }
    out[55] = innovation_nis(p_zz, width, residual).unwrap_or(f64::NAN);
    for a in 0..6 {
        for b in 0..3 {
            out[60 + a * 3 + b] = if b < width { gain[a][b] } else { f64::NAN };
        }
    }
}

/// Non-detection update for a silent fine sensor; see `direction_correction`.
fn correct_non_detection(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    config: &SensorConfig,
    index: usize,
    q_pts: &[[f64; 4]; SIGMA_COUNT],
    dx_pts: &[[f64; 6]; SIGMA_COUNT],
    w_m: &[f64; SIGMA_COUNT],
    w_c: &[f64; SIGMA_COUNT],
) -> ([f64; 4], [f64; 3], Mat6) {
    let mut dz_pts = [0.0; SIGMA_COUNT];
    for k in 0..SIGMA_COUNT {
        dz_pts[k] = outside_fov_angle(config, index, q_pts[k]);
    }
    let terms = non_detection_sigma_terms(&mut dz_pts, w_m, w_c);
    if terms.shift == 0.0 && terms.spread == 0.0 {
        return (q, w, p);
    }
    let mut p_xz = [0.0; 6];
    for a in 0..6 {
        for k in 0..SIGMA_COUNT {
            p_xz[a] += w_c[k] * dx_pts[k][a] * dz_pts[k];
        }
    }
    let delta = p_xz.map(|x| x * terms.shift);
    let mut reset = identity6();
    let jl = so3_left_jacobian([delta[0], delta[1], delta[2]]);
    for i in 0..3 {
        for j in 0..3 {
            reset[i][j] = jl[i][j];
        }
    }
    let mut p_raw = p;
    for a in 0..6 {
        for b in 0..6 {
            p_raw[a][b] += terms.spread * p_xz[a] * p_xz[b];
        }
    }
    let p_next = sym6(matmul6(matmul6(reset, p_raw), transpose6(reset)));
    let q_next = normalize(mul(rotation_to_q([delta[0], delta[1], delta[2]]), q));
    (
        q_next,
        [w[0] + delta[3], w[1] + delta[4], w[2] + delta[5]],
        p_next,
    )
}

// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn step_impl(
    q_init: [f64; 4],
    w_init: [f64; 3],
    p_init: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    alpha: f64,
    beta: f64,
    kappa: f64,
    fine_sensor_underweighting: bool,
    no_reading_update: bool,
    sun_lit: bool,
    mut diagnostics: Option<&mut [f64; 96]>,
    process: Process,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    let (mut q, mut w, mut p) =
        predict_with(q_init, w_init, p_init, acceleration_psd, dt, alpha, beta, kappa, process)?;

    for i in 0..config.code.len() {
        let kind = config.code[i];
        if !config.enabled[i] || !(SENSOR_GYROSCOPE..=SENSOR_FINE_EARTH_SENSOR).contains(&kind) {
            continue;
        }
        let obs_width = sensor_width(kind);
        let offset = config.offsets[i];
        let Some(observed) = readings.get(offset..offset + obs_width) else {
            continue;
        };
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER && observed == [0.0; 4] {
            continue;
        }
        if observed.iter().any(|x| !x.is_finite()) {
            if no_reading_update
                && observed.iter().all(|x| x.is_nan())
                && non_detection_valid(config, i, sun_lit)
            {
                // No reading from a fine sensor: its target is outside the
                // field of view (non-detection update; see direction_correction).
                let (q_pts, w_pts, w_m, w_c) = sigma_points(q, w, p, alpha, beta, kappa)?;
                let dx_pts = state_deviations(&q_pts, &w_pts, q, w);
                (q, w, p) = correct_non_detection(q, w, p, config, i, &q_pts, &dx_pts, &w_m, &w_c);
            }
            continue;
        }

        let (q_pts, w_pts, w_m, w_c) = sigma_points(q, w, p, alpha, beta, kappa)?;
        let dx_pts = state_deviations(&q_pts, &w_pts, q, w);
        let meas_width = sensor_residual_width(kind);
        let mut saturation = Saturation::new(config, i, observed);
        let scalars_i = config.scalars.get(i).copied().unwrap_or([0.0; 3]);
        let mut r = sensor_noise_matrix(kind, meas_width, &config.noise_cholesky[i], scalars_i);

        if kind == SENSOR_GYROSCOPE {
            let mount_q = normalize(mul(config.misalignment[i], config.orientation[i]));
            let mut mount = dcm(mount_q);
            // A fixed bias shifts only the mean. Rotate deviations directly.
            let central = mul3v(mount, w);
            let z_mean: [f64; 3] = std::array::from_fn(|a| central[a] + config.bias[i][a]);
            let mut dz_pts = dx_pts.map(|dx| mul3v(mount, [dx[3], dx[4], dx[5]]));
            let mut residual = [
                observed[0] - z_mean[0],
                observed[1] - z_mean[1],
                observed[2] - z_mean[2],
            ];
            if !saturation.unscented(&mut dz_pts, &w_c, &mut residual, r.as_flattened_mut()) {
                continue;
            }
            saturation.mask_mount(&mut mount);
            let corr = match correct_unscented(
                q,
                w,
                p,
                &dx_pts,
                &dz_pts,
                &w_c,
                r,
                residual,
                3,
                Some(mount),
            ) {
                Ok(corr) => corr,
                Err(msg) => {
                    config.report_skipped(i, "sequential UKF gyro", msg);
                    continue;
                }
            };
            if let Some(out) = diagnostics.as_deref_mut() {
                let post_rot = mul3v(mount, corr.w);
                let mut post_res = [
                    observed[0] - (post_rot[0] + config.bias[i][0]),
                    observed[1] - (post_rot[1] + config.bias[i][1]),
                    observed[2] - (post_rot[2] + config.bias[i][2]),
                ];
                for a in 0..3 {
                    post_res[a] += saturation.shift[a];
                }
                record_measurement_diagnostics(out, 3, residual, corr.p_zz, post_res, corr.gain);
                mask_diagnostics(out, 43, saturation.discarded());
            }
            q = corr.q;
            w = corr.w;
            p = corr.p;
        } else if kind == SENSOR_AUTONOMOUS_STAR_TRACKER {
            let mount_q = normalize(mul(config.misalignment[i], config.orientation[i]));
            let mut z_pts = [[0.0; 4]; SIGMA_COUNT];
            for k in 0..SIGMA_COUNT {
                z_pts[k] = normalize(mul(mount_q, q_pts[k]));
            }
            let z_mean = quaternion_mean(&z_pts, &w_m);
            let z_mean_conj = conjugate(z_mean);
            let mut dz_pts = [[0.0; 3]; SIGMA_COUNT];
            for k in 0..SIGMA_COUNT {
                dz_pts[k] = quaternion_to_rotation_vector(mul(z_pts[k], z_mean_conj));
            }
            let obs_q = normalize([observed[0], observed[1], observed[2], observed[3]]);
            let residual = quaternion_to_rotation_vector(mul(obs_q, z_mean_conj));
            let corr =
                match correct_unscented(q, w, p, &dx_pts, &dz_pts, &w_c, r, residual, 3, None) {
                    Ok(corr) => corr,
                    Err(msg) => {
                        config.report_skipped(i, "sequential UKF star tracker", msg);
                        continue;
                    }
                };
            if let Some(out) = diagnostics.as_deref_mut() {
                let post_pred = normalize(mul(mount_q, corr.q));
                let post_res = quaternion_to_rotation_vector(mul(obs_q, conjugate(post_pred)));
                record_measurement_diagnostics(out, 3, residual, corr.p_zz, post_res, corr.gain);
            }
            q = corr.q;
            w = corr.w;
            p = corr.p;
        } else {
            let mut z_pts = [[0.0; 3]; SIGMA_COUNT];
            let mut all_finite = true;
            for k in 0..SIGMA_COUNT {
                // No field-of-view test on sigma points: the finite reading is the gate.
                let (_, z_k) = if saturation.latent_field {
                    raw_magnetic_prediction(config, i, q_pts[k], &[])?
                } else {
                    latent_prediction_ungated(config, i, q_pts[k])?
                };
                if z_k[..meas_width].iter().any(|x| !x.is_finite()) {
                    all_finite = false;
                    break;
                }
                z_pts[k] = z_k;
            }
            if !all_finite {
                continue;
            }

            let mut dz_pts = [[0.0; 3]; SIGMA_COUNT];
            let mut residual = [0.0; 3];
            if kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR {
                let poles: [[f64; 2]; SIGMA_COUNT] =
                    std::array::from_fn(|k| fine_pole_weights(config, i, q_pts[k]));
                for a in 0..meas_width {
                    let mut angles: [f64; SIGMA_COUNT] = std::array::from_fn(|k| z_pts[k][a]);
                    let pole: [f64; SIGMA_COUNT] = std::array::from_fn(|k| poles[k][a]);
                    let (mean, variance) = fine_deviations(&mut angles, &w_m, &pole);
                    for k in 0..SIGMA_COUNT {
                        dz_pts[k][a] = angles[k];
                    }
                    residual[a] = wrap_angle(observed[a] - mean);
                    r[a][a] += variance;
                }
                if fine_sensor_underweighting {
                    let Some(extra) = second_order_noise(config, i, q, &dx_pts, &w_m, z_pts[0])? else {
                        continue;
                    };
                    for j in 0..2 {
                        for k in 0..2 {
                            r[j][k] += extra[j][k];
                        }
                    }
                }
            } else {
                let mut z_mean = [0.0; 3];
                for a in 0..meas_width {
                    let mut sum = 0.0;
                    for k in 0..SIGMA_COUNT {
                        sum += w_m[k] * z_pts[k][a];
                    }
                    z_mean[a] = sum;
                    for k in 0..SIGMA_COUNT {
                        dz_pts[k][a] = z_pts[k][a] - z_mean[a];
                    }
                    residual[a] = observed[a] - z_mean[a];
                }
                if kind == SENSOR_COARSE_SUN_SENSOR {
                    // Coarse Sun sensor: moments of the clipped reading. Far
                    // from the limits this changes nothing.
                    let variance: f64 = (0..SIGMA_COUNT)
                        .map(|k| w_c[k] * dz_pts[k][0] * dz_pts[k][0])
                        .sum();
                    let terms =
                        coarse_sun_censoring(config, i, z_mean[0], variance, observed[0]);
                    for point in &mut dz_pts[..SIGMA_COUNT] {
                        point[0] *= terms.slope;
                    }
                    residual[0] = observed[0] - terms.expected;
                    r[0][0] = terms.noise;
                }
            }

            if !saturation.unscented(&mut dz_pts, &w_c, &mut residual, r.as_flattened_mut()) {
                continue;
            }
            let corr = match correct_unscented(
                q, w, p, &dx_pts, &dz_pts, &w_c, r, residual, meas_width, None,
            ) {
                Ok(corr) => corr,
                Err(msg) => {
                    config.report_skipped(i, "sequential UKF direction", msg);
                    continue;
                }
            };
            if let Some(out) = diagnostics.as_deref_mut() {
                let (_, post_pred) = if saturation.latent_field {
                    raw_magnetic_prediction(config, i, corr.q, &[])?
                } else {
                    direction_prediction_ungated(config, i, corr.q)?
                };
                let mut post_res = [f64::NAN; 3];
                if post_pred[..meas_width].iter().all(|x| x.is_finite()) {
                    for a in 0..meas_width {
                        let diff = observed[a] - post_pred[a] + saturation.shift[a];
                        post_res[a] =
                            if kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR {
                                wrap_angle(diff)
                            } else {
                                diff
                            };
                    }
                }
                record_measurement_diagnostics(
                    out,
                    meas_width,
                    residual,
                    corr.p_zz,
                    post_res,
                    corr.gain,
                );
                mask_diagnostics(out, 43, saturation.discarded());
            }
            q = corr.q;
            w = corr.w;
            p = corr.p;
        }
    }

    Ok((q, w, p))
}

/// Predict and process valid attitude sensor readings from prepared sensor rows.
/// The fine-sensor underweighting is off.
pub fn step(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    alpha: f64,
    beta: f64,
    kappa: f64,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    step_with_underweighting(
        q,
        w,
        p,
        acceleration_psd,
        dt,
        readings,
        config,
        alpha,
        beta,
        kappa,
        false,
    )
}

/// `step` with the fine-sensor underweighting switched on or off.
pub fn step_with_underweighting(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    alpha: f64,
    beta: f64,
    kappa: f64,
    fine_sensor_underweighting: bool,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    step_impl(
        q,
        w,
        p,
        acceleration_psd,
        dt,
        readings,
        config,
        alpha,
        beta,
        kappa,
        fine_sensor_underweighting,
        false,
        false,
        None,
        None,
    )
}

/// `step` with the no-reading update: a fine Sun or fine Earth sensor whose
/// reading is NaN is used as "target outside the field of view" (see
/// `direction_correction`); the Sun sensor only while `sun_lit` says that the
/// Sun is not eclipsed.
pub fn step_no_reading(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    alpha: f64,
    beta: f64,
    kappa: f64,
    sun_lit: bool,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    step_impl(
        q,
        w,
        p,
        acceleration_psd,
        dt,
        readings,
        config,
        alpha,
        beta,
        kappa,
        false,
        true,
        sun_lit,
        None,
        None,
    )
}

/// `step` with both fine-sensor switches: the underweighting, and the
/// no-reading update (`no_reading_update`, with the Sun sensor used only while
/// `sun_lit` says that the Sun is not eclipsed).
pub fn step_with_switches(
    q: [f64; 4],
    w: [f64; 3],
    p: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    alpha: f64,
    beta: f64,
    kappa: f64,
    fine_sensor_underweighting: bool,
    no_reading_update: bool,
    sun_lit: bool,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    step_impl(
        q,
        w,
        p,
        acceleration_psd,
        dt,
        readings,
        config,
        alpha,
        beta,
        kappa,
        fine_sensor_underweighting,
        no_reading_update,
        sun_lit,
        None,
        None,
    )
}

/// One subsystem tick, including the diagnostics of the last valid correction.
/// Diagnostic layout matches the shared 96-element 6-state simulation result fields.
pub fn step_diagnostics(
    state: &mut AttitudeSequentialUKF,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    truth: &[f64],
    nees: bool,
) -> Result<[f64; 96], &'static str> {
    step_diagnostics_sun(state, dt, readings, config, truth, nees, false)
}

/// `step_diagnostics` with the Sun's state: when the estimator has
/// `fine_sensor_no_reading_update` set, a silent fine Sun sensor is used only
/// while `sun_lit` says that the Sun is not eclipsed.
pub fn step_diagnostics_sun(
    state: &mut AttitudeSequentialUKF,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    truth: &[f64],
    nees: bool,
    sun_lit: bool,
) -> Result<[f64; 96], &'static str> {
    step_diagnostics_process(state, dt, readings, config, truth, nees, sun_lit, None)
}

/// [`step_diagnostics_sun`] with an optional dynamics process model.
pub fn step_diagnostics_process(
    state: &mut AttitudeSequentialUKF,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    truth: &[f64],
    nees: bool,
    sun_lit: bool,
    process: Process,
) -> Result<[f64; 96], &'static str> {
    let mut out = [f64::NAN; 96];
    let (q, w, p) = step_impl(
        state.base.quaternion,
        state.base.rate,
        state.base.covariance,
        state.base.acceleration_psd,
        dt,
        readings,
        config,
        state.alpha,
        state.beta,
        state.kappa,
        state.fine_sensor_underweighting,
        state.fine_sensor_no_reading_update,
        sun_lit,
        Some(&mut out),
        process,
    )?;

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
    state.base.quaternion = q;
    state.base.rate = w;
    state.base.covariance = p;
    Ok(out)
}

pub(crate) fn identity6() -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }))
}

pub(crate) fn matmul6(a: Mat6, b: Mat6) -> Mat6 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut s = 0.0;
            for k in 0..6 {
                s += a[i][k] * b[k][j];
            }
            s
        })
    })
}

pub(crate) fn transpose6(a: Mat6) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

pub(crate) fn sym6(a: Mat6) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (a[i][j] + a[j][i])))
}
