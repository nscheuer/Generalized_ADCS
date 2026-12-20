//! Six-error-state square-root unscented Kalman filter (SR-UKF) with stack-allocated arrays.

use crate::runtime_codes::{
    sensor_residual_width, sensor_width, SENSOR_AUTONOMOUS_STAR_TRACKER, SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GYROSCOPE,
};
use std::f64::consts::PI;

use super::attitude_mekf::SensorConfig;
use super::attitude_sequential_ukf::{
    chart_limited_alpha, fine_deviations, matmul6, second_order_noise,
};
use super::base::{AttitudeEstimator, Mat3, Mat6};
use super::direction_correction::{
    coarse_sun_censoring, direction_prediction_ungated, fine_pole_weights, innovation_nis,
    latent_prediction_ungated, non_detection_sigma_terms, non_detection_valid, outside_fov_angle,
};
use super::innovation::{innovation_solve, sqrt_factor_singular, srukf_correction};
use super::process_model::{self, Process, ProcessInputs, ProcessModel};
use math_native::{
    dot3, qconj as conjugate, quat_to_mat3 as dcm, quat_to_rotvec as quaternion_to_rotation_vector,
    rotvec_to_quat as rotation_to_q, rotvec_to_quat as rotation_vector_to_quaternion,
};
use math_native::{
    mv3 as mul3v, qmul as mul, qnormalize_unchecked as normalize, so3_left_jacobian,
};

use super::direction_correction::raw_magnetic_prediction;
use super::saturation::{mask_diagnostics, Saturation};

pub const COVARIANCE_SIZE: usize = 6;
const SIGMA_COUNT: usize = 2 * COVARIANCE_SIZE + 1;

#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeSequentialSRUKF {
    pub base: AttitudeEstimator,
    pub alpha: f64,
    pub beta: f64,
    pub kappa: f64,
    /// `true`: a fine Sun/Earth update adds the computed second-order
    /// covariance to its noise, as in `AttitudeSequentialUKF`, and refactors
    /// the square-root noise factor. Default `true`.
    pub fine_sensor_underweighting: bool,
    /// Off by default. When set, a fine Sun or fine Earth sensor that returns
    /// no reading is used as "target outside the field of view".
    pub fine_sensor_no_reading_update: bool,
}

impl AttitudeSequentialSRUKF {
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

fn validate_ukf_params(alpha: f64, beta: f64, kappa: f64) -> Result<f64, &'static str> {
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

fn ukf_weights(
    alpha: f64,
    beta: f64,
    kappa: f64,
) -> Result<(f64, [f64; SIGMA_COUNT], [f64; SIGMA_COUNT]), &'static str> {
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

// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn jacobi_eigh_n<const N: usize>(mut a: [[f64; N]; N]) -> ([f64; N], [[f64; N]; N]) {
    let mut v = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }));
    for _ in 0..(64 * N * N) {
        let mut p = 0;
        let mut q = if N > 1 { 1 } else { 0 };
        let mut largest = 0.0_f64;
        for i in 0..N {
            for j in (i + 1)..N {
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
        for k in 0..N {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
        for k in 0..N {
            let vkp = v[k][p];
            let vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    let vals = std::array::from_fn(|i| a[i][i]);
    (vals, v)
}

fn sym_n<const N: usize>(a: [[f64; N]; N]) -> [[f64; N]; N] {
    std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (a[i][j] + a[j][i])))
}

fn cholesky_n<const N: usize>(a: [[f64; N]; N]) -> Result<[[f64; N]; N], &'static str> {
    let mut l = [[0.0; N]; N];
    for i in 0..N {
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

// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn cholesky_psd_n<const N: usize>(p: [[f64; N]; N]) -> Result<[[f64; N]; N], &'static str> {
    if p.iter().flatten().any(|x| !x.is_finite()) {
        return Err("UKF covariance must be finite");
    }
    if N == 1 {
        let mut out = [[0.0; N]; N];
        out[0][0] = if p[0][0] > 0.0 { p[0][0].sqrt() } else { 0.0 };
        return Ok(out);
    }
    let p_sym = sym_n(p);
    let mut d = [0.0; N];
    let mut has_positive = false;
    for i in 0..N {
        if p_sym[i][i] > 0.0 {
            d[i] = p_sym[i][i].sqrt();
            has_positive = true;
        }
    }
    if !has_positive {
        return Ok([[0.0; N]; N]);
    }
    let mut c_mat = [[0.0; N]; N];
    for i in 0..N {
        c_mat[i][i] = 1.0;
        if d[i] > 0.0 {
            for j in (i + 1)..N {
                if d[j] > 0.0 {
                    let val = p_sym[i][j] / (d[i] * d[j]);
                    c_mat[i][j] = val;
                    c_mat[j][i] = val;
                }
            }
        }
    }
    use super::attitude_sequential_ukf::correlation_is_well_conditioned;
    let mut l_c = if correlation_is_well_conditioned(N, |i, j| c_mat[i][j]) {
        cholesky_n(c_mat)?
    } else {
        let (mut vals, vecs) = jacobi_eigh_n(c_mat);
        let min_val = vals.iter().copied().fold(f64::INFINITY, f64::min);
        if min_val > 1.0e-12 {
            cholesky_n(c_mat)?
        } else {
            for v in &mut vals {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            let mut reconstructed = [[0.0; N]; N];
            for i in 0..N {
                for j in 0..N {
                    let mut sum = if i == j { 1.0e-12 } else { 0.0 };
                    for k in 0..N {
                        sum += vecs[i][k] * vals[k] * vecs[j][k];
                    }
                    reconstructed[i][j] = sum;
                }
            }
            cholesky_n(sym_n(reconstructed))?
        }
    };
    for i in 0..N {
        for j in 0..=i {
            l_c[i][j] *= d[i];
        }
    }
    Ok(l_c)
}

/// Rank-1 Cholesky update (`sign = +1.0`) or downdate (`sign = -1.0`) on lower-triangular `S`.
fn cholupdate<const N: usize>(
    s_mat: [[f64; N]; N],
    vec: [f64; N],
    sign: f64,
    innovation: bool,
) -> Result<[[f64; N]; N], &'static str> {
    let fallback = || {
        let raw = rank1_fallback(s_mat, vec, sign);
        // Test the raw innovation before the state covariance repair adds jitter.
        if innovation {
            innovation_solve(raw.as_flattened(), N, &mut [], 0)
                .ok_or("innovation covariance is singular")?;
        }
        cholesky_psd_n(raw)
    };
    let mut out = s_mat;
    let mut x = vec;
    for k in 0..N {
        let diag = out[k][k];
        if diag.abs() < 1.0e-15 {
            return fallback();
        }
        let r2 = diag * diag + sign * x[k] * x[k];
        if r2 <= 1.0e-30 {
            return fallback();
        }
        let r = r2.sqrt();
        let c = r / diag;
        let s = x[k] / diag;
        out[k][k] = r;
        for j in (k + 1)..N {
            out[j][k] = (out[j][k] + sign * s * x[j]) / c;
            x[j] = c * x[j] - s * out[j][k];
        }
    }
    Ok(out)
}

#[inline]
fn rank1_fallback<const N: usize>(
    s_mat: [[f64; N]; N],
    vec: [f64; N],
    sign: f64,
) -> [[f64; N]; N] {
    let mut p = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            let mut sum = sign * vec[i] * vec[j];
            for k in 0..N {
                sum += s_mat[i][k] * s_mat[j][k];
            }
            p[i][j] = sum;
        }
    }
    p
}

/// Householder QR on the first `rows` rows of `a` (`rows >= COLS`), returning lower-triangular
/// `S = R^T` with non-negative diagonal entries.
// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
pub(super) fn qr_to_lower<const MAX_ROWS: usize, const COLS: usize>(
    mut a: [[f64; COLS]; MAX_ROWS],
    rows: usize,
) -> [[f64; COLS]; COLS] {
    for k in 0..COLS {
        let mut scale = 0.0_f64;
        for row in a.iter().take(rows).skip(k) {
            scale = scale.max(row[k].abs());
        }
        if scale == 0.0 {
            continue;
        }
        let mut sum_sq = 0.0;
        for row in a.iter().take(rows).skip(k) {
            let val = row[k] / scale;
            sum_sq += val * val;
        }
        let norm = scale * sum_sq.sqrt();
        let alpha = if a[k][k] >= 0.0 { -norm } else { norm };
        let v0 = a[k][k] - alpha;
        let mut v_sq = v0 * v0;
        for row in a.iter().take(rows).skip(k + 1) {
            v_sq += row[k] * row[k];
        }
        if v_sq > 0.0 {
            a[k][k] = alpha;
            for j in (k + 1)..COLS {
                let mut dot = v0 * a[k][j];
                for i in (k + 1)..rows {
                    dot += a[i][k] * a[i][j];
                }
                let tau = 2.0 * dot / v_sq;
                a[k][j] -= tau * v0;
                for i in (k + 1)..rows {
                    a[i][j] -= tau * a[i][k];
                }
            }
        }
    }

    let mut s = [[0.0; COLS]; COLS];
    for i in 0..COLS {
        let sign = if a[i][i] < 0.0 { -1.0 } else { 1.0 };
        for j in i..COLS {
            s[j][i] = sign * a[i][j];
        }
    }
    s
}

/// Weighted manifold mean solving sum(w_i * log(q_i * mean^-1)) = 0.
pub fn quaternion_mean(
    quaternions: &[[f64; 4]; SIGMA_COUNT],
    weights: &[f64; SIGMA_COUNT],
) -> [f64; 4] {
    let mut normalized = [[0.0; 4]; SIGMA_COUNT];
    for i in 0..SIGMA_COUNT {
        normalized[i] = normalize(quaternions[i]);
    }
    let mut mean = normalized[0];
    for _ in 0..32 {
        let mean_conj = conjugate(mean);
        let mut scale = 0.0;
        let mut residual = [0.0; 3];
        for i in 0..SIGMA_COUNT {
            let dev = quaternion_to_rotation_vector(mul(normalized[i], mean_conj));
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
fn sigma_points_from_sqrt(
    q: [f64; 4],
    w: [f64; 3],
    s_mat: Mat6,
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
    let (gamma, w_m, w_c) = ukf_weights(chart_limited_alpha(alpha, kappa, &s_mat), beta, kappa)?;
    let mut q_pts = [[0.0; 4]; SIGMA_COUNT];
    let mut w_pts = [[0.0; 3]; SIGMA_COUNT];
    q_pts[0] = normalize(q);
    w_pts[0] = w;
    for i in 0..COVARIANCE_SIZE {
        let d_theta = [gamma * s_mat[0][i], gamma * s_mat[1][i], gamma * s_mat[2][i]];
        let d_omega = [gamma * s_mat[3][i], gamma * s_mat[4][i], gamma * s_mat[5][i]];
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

fn state_deviations(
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

fn predict_sqrt(
    q: [f64; 4],
    w: [f64; 3],
    s_in: Mat6,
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
        return Ok((normalize(q), w, s_in));
    }
    let (q_pts, w_pts, w_m, w_c) = sigma_points_from_sqrt(q, w, s_in, alpha, beta, kappa)?;
    let mut q_prop = [[0.0; 4]; SIGMA_COUNT];
    let mut w_mean = [0.0; 3];
    for k in 0..SIGMA_COUNT {
        let increment = rotation_vector_to_quaternion([-w_pts[k][0] * dt, -w_pts[k][1] * dt, -w_pts[k][2] * dt]);
        q_prop[k] = normalize(mul(increment, q_pts[k]));
        w_mean[0] += w_m[k] * w_pts[k][0];
        w_mean[1] += w_m[k] * w_pts[k][1];
        w_mean[2] += w_m[k] * w_pts[k][2];
    }
    let dt2 = dt * dt * 0.5;
    let dt3 = dt * dt * dt / 3.0;
    let mut noise = [[0.0; 6]; 6];
    let mut max_noise = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let n_qq = acceleration_psd[i][j] * dt3;
            let n_qw = -acceleration_psd[i][j] * dt2;
            let n_ww = acceleration_psd[i][j] * dt;
            noise[i][j] = n_qq;
            noise[i][j + 3] = n_qw;
            noise[i + 3][j] = n_qw;
            noise[i + 3][j + 3] = n_ww;
            max_noise = max_noise.max(n_qq.abs()).max(n_qw.abs()).max(n_ww.abs());
        }
    }
    square_root_prediction(&q_prop, &w_pts, w_mean, &w_m, &w_c, noise, max_noise, dt)
}

/// Mean and QR/cholupdate square root of propagated sigma points plus `noise`.
fn square_root_prediction(
    q_prop: &[[f64; 4]; SIGMA_COUNT],
    w_prop: &[[f64; 3]; SIGMA_COUNT],
    w_mean: [f64; 3],
    w_m: &[f64; SIGMA_COUNT],
    w_c: &[f64; SIGMA_COUNT],
    noise: Mat6,
    max_noise: f64,
    dt: f64,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    let q_mean = quaternion_mean(q_prop, w_m);
    let deviations = state_deviations(q_prop, w_prop, q_mean, w_mean);

    let has_noise = dt > 0.0 && max_noise > 0.0;
    let mut compound = [[0.0; 6]; 18];
    for k in 1..SIGMA_COUNT {
        let scale = w_c[k].sqrt();
        for a in 0..6 {
            compound[k - 1][a] = scale * deviations[k][a];
        }
    }
    let rows = if has_noise {
        let s_q = cholesky_psd_n(noise)?;
        for i in 0..6 {
            for j in 0..6 {
                compound[SIGMA_COUNT - 1 + i][j] = s_q[j][i];
            }
        }
        18
    } else {
        12
    };

    let s_pred = qr_to_lower::<18, 6>(compound, rows);
    let sign0 = if w_c[0] >= 0.0 { 1.0 } else { -1.0 };
    let scale0 = w_c[0].abs().sqrt();
    let v0 = std::array::from_fn(|a| scale0 * deviations[0][a]);
    let s_pred = cholupdate(s_pred, v0, sign0, false)?;
    Ok((q_mean, w_mean, s_pred))
}

/// Square-root prediction through the rigid-body process model.
///
/// The additive noise is the Van Loan `Qd` at the prior mean plus the held
/// actuator-noise term through the exact command columns of the prior mean's
/// RK4 step ([`process_model::discrete_noise`]). The Cholesky factor of their
/// sum is folded in through the same QR as the constant-rate noise.
fn predict_sqrt_dynamics(
    q: [f64; 4],
    w: [f64; 3],
    s_in: Mat6,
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
        return predict_sqrt(q, w, s_in, acceleration_psd, dt, alpha, beta, kappa);
    }
    let (q_pts, w_pts, w_m, w_c) = sigma_points_from_sqrt(q, w, s_in, alpha, beta, kappa)?;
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
    let noise = process_model::discrete_noise(q, w, acceleration_psd, model, inputs, dt)?;
    let max_noise = noise.iter().flatten().fold(0.0_f64, |a, x| a.max(x.abs()));
    square_root_prediction(&q_prop, &w_prop, w_mean, &w_m, &w_c, noise, max_noise, dt)
}

fn predict_sqrt_with(
    q: [f64; 4],
    w: [f64; 3],
    s_in: Mat6,
    acceleration_psd: Mat3,
    dt: f64,
    alpha: f64,
    beta: f64,
    kappa: f64,
    process: Process,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    match process {
        Some((model, inputs)) => predict_sqrt_dynamics(
            q, w, s_in, acceleration_psd, dt, alpha, beta, kappa, model, inputs,
        ),
        None => predict_sqrt(q, w, s_in, acceleration_psd, dt, alpha, beta, kappa),
    }
}

/// Propagate sigma points in square-root form and return covariance `P = S * S^T`.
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
    let s_in = cholesky_psd_n(p)?;
    let (q_mean, w_mean, s_pred) = predict_sqrt(q, w, s_in, acceleration_psd, dt, alpha, beta, kappa)?;
    Ok((q_mean, w_mean, s_times_s_t(s_pred)))
}

/// Dynamics-model prediction in square-root form; returns `P = S * S^T`.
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
    let s_in = cholesky_psd_n(p)?;
    let (q_mean, w_mean, s_pred) = predict_sqrt_dynamics(
        q, w, s_in, acceleration_psd, dt, alpha, beta, kappa, model, inputs,
    )?;
    Ok((q_mean, w_mean, s_times_s_t(s_pred)))
}

struct SquareRootCorrection {
    q: [f64; 4],
    w: [f64; 3],
    s: Mat6,
    gain: [[f64; 3]; 6],
    p_zz: Mat3,
}

// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn correct_srukf_m<const M: usize>(
    q: [f64; 4],
    w: [f64; 3],
    s_mat: Mat6,
    dx_pts: &[[f64; 6]; SIGMA_COUNT],
    dz_pts: &[[f64; 3]; SIGMA_COUNT],
    w_c: &[f64; SIGMA_COUNT],
    s_r: [[f64; M]; M],
    residual: [f64; 3],
    gyro_mount: Option<Mat3>,
) -> Result<SquareRootCorrection, &'static str> {
    // Build compound matrix of size (12 + M) x M (max 15 x M).
    let mut compound = [[0.0; M]; 15];
    for k in 1..SIGMA_COUNT {
        let scale = w_c[k].sqrt();
        for a in 0..M {
            compound[k - 1][a] = scale * dz_pts[k][a];
        }
    }
    for i in 0..M {
        for j in 0..M {
            compound[SIGMA_COUNT - 1 + i][j] = s_r[j][i];
        }
    }
    let s_z = qr_to_lower::<15, M>(compound, (SIGMA_COUNT - 1) + M);
    let sign0 = if w_c[0] >= 0.0 { 1.0 } else { -1.0 };
    let scale0 = w_c[0].abs().sqrt();
    let v0 = std::array::from_fn(|a| scale0 * dz_pts[0][a]);
    let s_z = cholupdate(s_z, v0, sign0, true)?;

    let mut p_xz = [[0.0; M]; 6];
    for a in 0..6 {
        for b in 0..M {
            let mut sum = 0.0;
            for k in 0..SIGMA_COUNT {
                sum += w_c[k] * dx_pts[k][a] * dz_pts[k][b];
            }
            p_xz[a][b] = sum;
        }
    }

    // Solve S_z * Y = P_xz^T, then S_z^T * K^T = Y.
    let s_z_flat: Vec<f64> = s_z.iter().flat_map(|row| row.iter().copied()).collect();
    if sqrt_factor_singular(&s_z_flat, M) {
        return Err("innovation covariance is singular");
    }
    let mut gain = [[0.0; 3]; 6];
    for r in 0..6 {
        let mut y = [0.0; M];
        for a in 0..M {
            let mut sum = p_xz[r][a];
            for b in 0..a {
                sum -= s_z[a][b] * y[b];
            }
            y[a] = sum / s_z[a][a];
        }
        let mut k_row = [0.0; M];
        for a in (0..M).rev() {
            let mut sum = y[a];
            for b in (a + 1)..M {
                sum -= s_z[b][a] * k_row[b];
            }
            k_row[a] = sum / s_z[a][a];
        }
        gain[r][..M].copy_from_slice(&k_row);
    }

    let mut delta = [0.0; 6];
    for a in 0..6 {
        let mut sum = 0.0;
        for b in 0..M {
            sum += gain[a][b] * residual[b];
        }
        delta[a] = sum;
    }

    let q_next = normalize(mul(rotation_to_q([delta[0], delta[1], delta[2]]), q));
    let w_next = [w[0] + delta[3], w[1] + delta[4], w[2] + delta[5]];

    let mut reset = identity6();
    let jl = so3_left_jacobian([delta[0], delta[1], delta[2]]);
    for i in 0..3 {
        for j in 0..3 {
            reset[i][j] = jl[i][j];
        }
    }
    let s_next = if let Some(mount) = gyro_mount {
        // QR of the reset Joseph factors [ (I - K H) S, K S_r ] transposed.
        let mut map = identity6();
        for i in 0..6 {
            for j in 0..3 {
                for k in 0..M {
                    map[i][j + 3] -= gain[i][k] * mount[k][j];
                }
            }
        }
        let prior = matmul6(reset, matmul6(map, s_mat));
        let mut factors = [[0.0; 6]; 9];
        for i in 0..6 {
            for j in 0..6 {
                factors[i][j] = prior[j][i];
            }
        }
        for j in 0..6 {
            for k in 0..6 {
                for h in 0..M {
                    let kg = reset[j][k] * gain[k][h];
                    for i in 0..M {
                        factors[6 + i][j] += kg * s_r[h][i];
                    }
                }
            }
        }
        qr_to_lower::<9, 6>(factors, 6 + M)
    } else {
        let mut s_raw = s_mat;
        for (j, _) in s_z.iter().enumerate() {
            let mut u_col = [0.0; 6];
            for a in 0..6 {
                let mut sum = 0.0;
                for k in j..M {
                    sum += gain[a][k] * s_z[k][j];
                }
                u_col[a] = sum;
            }
            s_raw = cholupdate(s_raw, u_col, -1.0, false)?;
        }
        qr_to_lower::<6, 6>(
            super::attitude_sequential_ukf::transpose6(matmul6(reset, s_raw)),
            6,
        )
    };

    let mut p_zz = [[0.0; 3]; 3];
    for a in 0..M {
        for b in a..M {
            let mut sum = 0.0;
            for k in 0..=a.min(b) {
                sum += s_z[a][k] * s_z[b][k];
            }
            p_zz[a][b] = sum;
            p_zz[b][a] = sum;
        }
    }

    Ok(SquareRootCorrection {
        q: q_next,
        w: w_next,
        s: s_next,
        gain,
        p_zz,
    })
}

/// Lower Cholesky factor of s_r s_r^T + extra.
pub(crate) fn noise_sqrt_plus(s_r: [[f64; 2]; 2], extra: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let r00 = s_r[0][0] * s_r[0][0] + s_r[0][1] * s_r[0][1] + extra[0][0];
    let r10 = s_r[1][0] * s_r[0][0] + s_r[1][1] * s_r[0][1] + 0.5 * (extra[1][0] + extra[0][1]);
    let r11 = s_r[1][0] * s_r[1][0] + s_r[1][1] * s_r[1][1] + extra[1][1];
    let l00 = r00.max(0.0).sqrt();
    let l10 = if l00 > 0.0 { r10 / l00 } else { 0.0 };
    [[l00, 0.0], [l10, (r11 - l10 * l10).max(0.0).sqrt()]]
}

fn correct_srukf(
    q: [f64; 4],
    w: [f64; 3],
    s_mat: Mat6,
    dx_pts: &[[f64; 6]; SIGMA_COUNT],
    dz_pts: &[[f64; 3]; SIGMA_COUNT],
    w_c: &[f64; SIGMA_COUNT],
    kind: i64,
    chol_i: &[[f64; 6]; 6],
    scalars_i: [f64; 3],
    residual: [f64; 3],
    width: usize,
    extra_noise: Option<[[f64; 2]; 2]>,
    gyro_mount: Option<Mat3>,
) -> Result<SquareRootCorrection, &'static str> {
    match width {
        1 => {
            let s_r = if kind == SENSOR_COARSE_SUN_SENSOR {
                [[scalars_i[2].abs()]]
            } else {
                [[chol_i[0][0]]]
            };
            correct_srukf_m::<1>(q, w, s_mat, dx_pts, dz_pts, w_c, s_r, residual, None)
        }
        2 => {
            let mut s_r = [[chol_i[0][0], chol_i[0][1]], [chol_i[1][0], chol_i[1][1]]];
            if let Some(extra) = extra_noise {
                s_r = noise_sqrt_plus(s_r, extra);
            }
            correct_srukf_m::<2>(q, w, s_mat, dx_pts, dz_pts, w_c, s_r, residual, None)
        }
        3 => {
            let s_r = [
                [chol_i[0][0], chol_i[0][1], chol_i[0][2]],
                [chol_i[1][0], chol_i[1][1], chol_i[1][2]],
                [chol_i[2][0], chol_i[2][1], chol_i[2][2]],
            ];
            correct_srukf_m::<3>(q, w, s_mat, dx_pts, dz_pts, w_c, s_r, residual, gyro_mount)
        }
        _ => Err("unsupported measurement width"),
    }
}

#[inline]
fn wrap_angle(v: f64) -> f64 {
    (v + PI).rem_euclid(2.0 * PI) - PI
}

fn saturated_factor(
    saturation: &mut Saturation,
    dz: &mut [[f64; 3]; SIGMA_COUNT],
    weights: &[f64; SIGMA_COUNT],
    residual: &mut [f64; 3],
    factor: &[[f64; 6]; 6],
) -> Option<[[f64; 6]; 6]> {
    if !saturation.active {
        return Some(*factor);
    }
    let mut root: Mat3 = std::array::from_fn(|a| std::array::from_fn(|b| factor[a][b]));
    if !saturation.square_root(dz, weights, residual, root.as_flattened_mut()) {
        return None;
    }
    let mut adjusted = *factor;
    for a in 0..3 {
        adjusted[a][..3].copy_from_slice(&root[a]);
    }
    Some(adjusted)
}

fn record_measurement_diagnostics(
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
    s_mat: Mat6,
    config: &SensorConfig,
    index: usize,
    q_pts: &[[f64; 4]; SIGMA_COUNT],
    dx_pts: &[[f64; 6]; SIGMA_COUNT],
    w_m: &[f64; SIGMA_COUNT],
    w_c: &[f64; SIGMA_COUNT],
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    let mut dz_pts = [0.0; SIGMA_COUNT];
    for k in 0..SIGMA_COUNT {
        dz_pts[k] = outside_fov_angle(config, index, q_pts[k]);
    }
    let terms = non_detection_sigma_terms(&mut dz_pts, w_m, w_c);
    if terms.shift == 0.0 && terms.spread == 0.0 {
        return Ok((q, w, s_mat));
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
    let scale = terms.spread.abs().sqrt();
    let s_raw = cholupdate(
        s_mat,
        p_xz.map(|x| scale * x),
        if terms.spread > 0.0 { 1.0 } else { -1.0 },
        false,
    )?;
    let mut a_post = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += reset[j][k] * s_raw[k][i];
            }
            a_post[i][j] = sum;
        }
    }
    let s_next = qr_to_lower::<6, 6>(a_post, 6);
    let q_next = normalize(mul(rotation_to_q([delta[0], delta[1], delta[2]]), q));
    Ok((
        q_next,
        [w[0] + delta[3], w[1] + delta[4], w[2] + delta[5]],
        s_next,
    ))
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
    let s_init = cholesky_psd_n(p_init)?;
    let (mut q, mut w, mut s_mat) = predict_sqrt_with(
        q_init, w_init, s_init, acceleration_psd, dt, alpha, beta, kappa, process,
    )?;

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
                let (q_pts, w_pts, w_m, w_c) =
                    sigma_points_from_sqrt(q, w, s_mat, alpha, beta, kappa)?;
                let dx_pts = state_deviations(&q_pts, &w_pts, q, w);
                (q, w, s_mat) =
                    correct_non_detection(q, w, s_mat, config, i, &q_pts, &dx_pts, &w_m, &w_c)?;
            }
            continue;
        }

        let (q_pts, w_pts, w_m, w_c) =
            sigma_points_from_sqrt(q, w, s_mat, alpha, beta, kappa)?;
        let dx_pts = state_deviations(&q_pts, &w_pts, q, w);
        let meas_width = sensor_residual_width(kind);
        let mut saturation = Saturation::new(config, i, observed);
        let mut scalars_i = config.scalars.get(i).copied().unwrap_or([0.0; 3]);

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
            let Some(factor) = saturated_factor(
                &mut saturation,
                &mut dz_pts,
                &w_c,
                &mut residual,
                &config.noise_cholesky[i],
            ) else {
                continue;
            };
            saturation.mask_mount(&mut mount);
            let Some(corr) = srukf_correction(correct_srukf(
                q,
                w,
                s_mat,
                &dx_pts,
                &dz_pts,
                &w_c,
                kind,
                &factor,
                scalars_i,
                residual,
                3,
                None,
                Some(mount),
            ))?
            else {
                config.report_skipped(
                    i,
                    "sequential SRUKF gyro",
                    "innovation covariance is singular",
                );
                continue;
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
            s_mat = corr.s;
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
            let Some(corr) = srukf_correction(correct_srukf(
                q,
                w,
                s_mat,
                &dx_pts,
                &dz_pts,
                &w_c,
                kind,
                &config.noise_cholesky[i],
                scalars_i,
                residual,
                3,
                None,
                None,
            ))?
            else {
                config.report_skipped(
                    i,
                    "sequential SRUKF star tracker",
                    "innovation covariance is singular",
                );
                continue;
            };
            if let Some(out) = diagnostics.as_deref_mut() {
                let post_pred = normalize(mul(mount_q, corr.q));
                let post_res = quaternion_to_rotation_vector(mul(obs_q, conjugate(post_pred)));
                record_measurement_diagnostics(out, 3, residual, corr.p_zz, post_res, corr.gain);
            }
            q = corr.q;
            w = corr.w;
            s_mat = corr.s;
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
            let mut extra_noise = None;
            if kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR {
                let mut extra = if fine_sensor_underweighting {
                    let Some(noise) = second_order_noise(config, i, q, &dx_pts, &w_m, z_pts[0])? else {
                        continue;
                    };
                    noise
                } else {
                    [[0.0; 2]; 2]
                };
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
                    extra[a][a] += variance;
                }
                if extra[0][0] > 0.0 || extra[1][1] > 0.0 {
                    extra_noise = Some(extra);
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
                    // correct_srukf reads the noise standard deviation from here.
                    scalars_i[2] = terms.noise.sqrt();
                }
            }

            let Some(factor) = saturated_factor(
                &mut saturation,
                &mut dz_pts,
                &w_c,
                &mut residual,
                &config.noise_cholesky[i],
            ) else {
                continue;
            };
            let Some(corr) = srukf_correction(correct_srukf(
                q,
                w,
                s_mat,
                &dx_pts,
                &dz_pts,
                &w_c,
                kind,
                &factor,
                scalars_i,
                residual,
                meas_width,
                extra_noise,
                None,
            ))?
            else {
                config.report_skipped(
                    i,
                    "sequential SRUKF direction",
                    "innovation covariance is singular",
                );
                continue;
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
            s_mat = corr.s;
        }
    }

    Ok((q, w, s_times_s_t(s_mat)))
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
    state: &mut AttitudeSequentialSRUKF,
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
    state: &mut AttitudeSequentialSRUKF,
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
    state: &mut AttitudeSequentialSRUKF,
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

fn s_times_s_t(s: Mat6) -> Mat6 {
    let mut p = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in i..6 {
            let mut sum = 0.0;
            for k in 0..=i {
                sum += s[i][k] * s[j][k];
            }
            p[i][j] = sum;
            p[j][i] = sum;
        }
    }
    p
}

fn identity6() -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }))
}
