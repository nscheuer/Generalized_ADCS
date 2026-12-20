//! Augmented unscented Kalman filter with optional sensor bias, inertia, dipole, and torque estimation.

use crate::runtime_codes::{
    sensor_residual_width, sensor_width, SENSOR_AUTONOMOUS_STAR_TRACKER, SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GYROSCOPE, SENSOR_MAGNETOMETER,
};
use std::f64::consts::PI;

use super::attitude_mekf::SensorConfig;
use super::attitude_sequential_ukf::{
    chart_limit_angle, fine_deviations, sensor_noise_matrix, wrap_angle,
};
use super::augmented_attitude_mekf::{
    clamp_inertia_augmented, diagnostic_nis, identity_dyn, matmul_dyn, matmul_nt_dyn, mul, mul3v,
    normalize, record_augmented_measurement, rk4_propagate_state, sym_dyn, AugmentedAttitudeMEKF,
    AugmentedConfig, AugmentedEstimate, AugmentedMeta, AugmentedRuntimeState, PsdSpec,
};
use super::base::Mat3;
use super::direction_correction::{
    direction_prediction_ungated, direction_prediction_ungated_with_bias, fine_pole_weights,
};
use super::innovation::innovation_solve;
use math_native::{
    dot3, qconj as conjugate, quat_to_mat3 as dcm, quat_to_rotvec as quaternion_to_rotation_vector,
    rotvec_to_quat as rotation_to_q, so3_left_jacobian,
};

use super::direction_correction::raw_magnetic_prediction;
use super::saturation::{mask_diagnostics, Saturation};

#[derive(Clone, Debug, PartialEq)]
pub struct AugmentedAttitudeUKF {
    pub base: AugmentedAttitudeMEKF,
    pub alpha: f64,
    pub beta: f64,
    pub kappa: f64,
    /// Add the second-order covariance of the fine Sun/Earth angles, from the
    /// attitude rows of the sigma points, to their noise. On by default.
    pub fine_sensor_underweighting: bool,
}

#[derive(Clone, Debug)]
pub struct AugmentedUkfRuntimeState {
    pub base: AugmentedRuntimeState,
    pub alpha: f64,
    pub beta: f64,
    pub kappa: f64,
    pub fine_sensor_underweighting: bool,
}

impl AugmentedAttitudeUKF {
    pub fn new(
        quaternion: [f64; 4],
        rate: [f64; 3],
        covariance: Vec<Vec<f64>>,
        acceleration_psd: Mat3,
        sensor_bias_psd: PsdSpec,
        initial_sensor_bias: Option<Vec<f64>>,
        estimate_inertia: bool,
        initial_inertia: Option<[f64; 6]>,
        inertia_psd: PsdSpec,
        estimate_residual_dipole: bool,
        initial_residual_dipole: Option<[f64; 3]>,
        residual_dipole_psd: PsdSpec,
        estimate_external_torque: bool,
        initial_external_torque: Option<[f64; 3]>,
        external_torque_psd: PsdSpec,
        inertia: Option<Mat3>,
        alpha: f64,
        beta: f64,
        kappa: f64,
        record: Vec<String>,
    ) -> Result<Self, String> {
        let cov_dim = covariance.len();
        let base = AugmentedAttitudeMEKF::new(
            quaternion,
            rate,
            covariance,
            acceleration_psd,
            sensor_bias_psd,
            initial_sensor_bias,
            estimate_inertia,
            initial_inertia,
            inertia_psd,
            estimate_residual_dipole,
            initial_residual_dipole,
            residual_dipole_psd,
            estimate_external_torque,
            initial_external_torque,
            external_torque_psd,
            inertia,
            record,
        )?;
        validate_ukf_params_dyn(alpha, beta, kappa, cov_dim).map_err(str::to_owned)?;
        Ok(Self {
            base,
            alpha,
            beta,
            kappa,
            fine_sensor_underweighting: true,
        })
    }

    /// Same estimator with the fine-sensor underweighting switched on or off.
    pub fn with_fine_sensor_underweighting(mut self, enabled: bool) -> Self {
        self.fine_sensor_underweighting = enabled;
        self
    }

    pub fn ukf_params(&self) -> [f64; 3] {
        [self.alpha, self.beta, self.kappa]
    }

    pub fn build_augmented_config(
        &self,
        sensors: &[(&str, bool)],
        satellite_inertia: Option<Mat3>,
    ) -> Result<AugmentedConfig, String> {
        self.base.build_augmented_config(sensors, satellite_inertia)
    }

    // Builds a new runtime state from the borrowed filter; the name is kept.
    #[allow(clippy::wrong_self_convention)]
    pub fn into_runtime_state(
        &self,
        sensors: &[(&str, bool)],
        satellite_inertia: Option<Mat3>,
    ) -> Result<AugmentedUkfRuntimeState, String> {
        let base = self.base.into_runtime_state(sensors, satellite_inertia)?;
        Ok(AugmentedUkfRuntimeState {
            base,
            alpha: self.alpha,
            beta: self.beta,
            kappa: self.kappa,
            fine_sensor_underweighting: self.fine_sensor_underweighting,
        })
    }
}

pub(crate) fn validate_ukf_params_dyn(
    alpha: f64,
    beta: f64,
    kappa: f64,
    n_total: usize,
) -> Result<f64, &'static str> {
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err("alpha must be finite and positive");
    }
    if !beta.is_finite() {
        return Err("beta must be finite");
    }
    if !kappa.is_finite() {
        return Err("kappa must be finite");
    }
    let scale = alpha * alpha * (n_total as f64 + kappa);
    if scale <= 0.0 {
        return Err("alpha and kappa must give a positive UKF scale");
    }
    Ok(scale)
}

pub(crate) fn ukf_weights_dyn(
    alpha: f64,
    beta: f64,
    kappa: f64,
    n_total: usize,
) -> Result<(f64, Vec<f64>, Vec<f64>), &'static str> {
    let scale = validate_ukf_params_dyn(alpha, beta, kappa, n_total)?;
    let n = n_total as f64;
    let lam = scale - n;
    let gamma = scale.sqrt();
    let count = 2 * n_total + 1;
    let mut w_m = vec![0.5 / scale; count];
    let mut w_c = vec![0.5 / scale; count];
    w_m[0] = lam / scale;
    w_c[0] = lam / scale + (1.0 - alpha * alpha + beta);
    Ok((gamma, w_m, w_c))
}

pub(crate) fn jacobi_eigh_dyn(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = identity_dyn(n);
    if n <= 1 {
        let vals = (0..n).map(|i| a[i * n + i]).collect();
        return (vals, v);
    }
    for _ in 0..(64 * n * n) {
        let mut p = 0;
        let mut q = 1;
        let mut largest = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = a[i * n + j].abs();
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
        let tau = (a[q * n + q] - a[p * n + p]) / (2.0 * a[p * n + q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;
        for k in 0..n {
            if k != p && k != q {
                let akp = a[k * n + p];
                let akq = a[k * n + q];
                a[k * n + p] = c * akp - s * akq;
                a[p * n + k] = a[k * n + p];
                a[k * n + q] = s * akp + c * akq;
                a[q * n + k] = a[k * n + q];
            }
        }
        for k in 0..n {
            let vkp = v[k * n + p];
            let vkq = v[k * n + q];
            v[k * n + p] = c * vkp - s * vkq;
            v[k * n + q] = s * vkp + c * vkq;
        }
    }
    let vals = (0..n).map(|i| a[i * n + i]).collect();
    (vals, v)
}

pub(crate) fn cholesky_dyn(a: &[f64], n: usize) -> Result<Vec<f64>, &'static str> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return Err("covariance matrix is not positive definite");
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

pub(crate) fn cholesky_psd_dyn(p: &[f64], n: usize) -> Result<Vec<f64>, &'static str> {
    if p.iter().any(|x| !x.is_finite()) {
        return Err("UKF covariance must be finite");
    }
    if n == 1 {
        let val = if p[0] > 0.0 { p[0].sqrt() } else { 0.0 };
        return Ok(vec![val]);
    }
    let p_sym = sym_dyn(p, n);
    let mut d = vec![0.0; n];
    let mut has_positive = false;
    for i in 0..n {
        let diag = p_sym[i * n + i];
        if diag > 0.0 {
            d[i] = diag.sqrt();
            has_positive = true;
        }
    }
    if !has_positive {
        return Ok(vec![0.0; n * n]);
    }
    let mut c_mat = vec![0.0; n * n];
    for i in 0..n {
        c_mat[i * n + i] = 1.0;
        if d[i] > 0.0 {
            for j in (i + 1)..n {
                if d[j] > 0.0 {
                    let val = p_sym[i * n + j] / (d[i] * d[j]);
                    c_mat[i * n + j] = val;
                    c_mat[j * n + i] = val;
                }
            }
        }
    }
    use super::attitude_sequential_ukf::correlation_is_well_conditioned;
    let mut l_c = if correlation_is_well_conditioned(n, |i, j| c_mat[i * n + j]) {
        cholesky_dyn(&c_mat, n)?
    } else {
        let (mut vals, vecs) = jacobi_eigh_dyn(&c_mat, n);
        let min_val = vals.iter().copied().fold(f64::INFINITY, f64::min);
        if min_val > 1.0e-12 {
            cholesky_dyn(&c_mat, n)?
        } else {
            for v in &mut vals {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            let mut reconstructed = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let mut sum = if i == j { 1.0e-12 } else { 0.0 };
                    for k in 0..n {
                        sum += vecs[i * n + k] * vals[k] * vecs[j * n + k];
                    }
                    reconstructed[i * n + j] = sum;
                }
            }
            cholesky_dyn(&sym_dyn(&reconstructed, n), n)?
        }
    };
    for i in 0..n {
        for j in 0..=i {
            l_c[i * n + j] *= d[i];
        }
    }
    Ok(l_c)
}

pub(crate) fn quaternion_mean_dyn(quaternions: &[[f64; 4]], weights: &[f64]) -> [f64; 4] {
    let count = quaternions.len();
    let normalized: Vec<[f64; 4]> = quaternions.iter().map(|&q| normalize(q)).collect();
    let mut mean = normalized[0];
    for _ in 0..32 {
        let mean_conj = conjugate(mean);
        let mut scale = 0.0;
        let mut residual = [0.0; 3];
        for i in 0..count {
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
            for i in 0..count {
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

/// One row per sigma point, including empty rows for a six-state filter.
/// Keep the variable-width bias and dynamics states in one allocation.
pub(crate) struct AugmentedRows {
    data: Vec<f64>,
    width: usize,
}

impl std::ops::Index<usize> for AugmentedRows {
    type Output = [f64];

    fn index(&self, k: usize) -> &Self::Output {
        let start = k * self.width;
        &self.data[start..start + self.width]
    }
}

impl std::ops::IndexMut<usize> for AugmentedRows {
    fn index_mut(&mut self, k: usize) -> &mut Self::Output {
        let start = k * self.width;
        &mut self.data[start..start + self.width]
    }
}

pub(crate) struct AugmentedSigmaPoints {
    pub q_pts: Vec<[f64; 4]>,
    pub w_pts: Vec<[f64; 3]>,
    pub aug_pts: AugmentedRows,
    pub w_m: Vec<f64>,
    pub w_c: Vec<f64>,
}

pub(crate) fn sigma_points_from_factor_augmented(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    s_mat: &[f64],
    n_total: usize,
    alpha: f64,
    beta: f64,
    kappa: f64,
) -> Result<AugmentedSigmaPoints, &'static str> {
    let n_aug = aug_state.len();
    // Rescale the entire set and its weights to preserve cross-covariances.
    let mut widest = 0.0_f64;
    for i in 0..n_total {
        let d = [s_mat[i], s_mat[n_total + i], s_mat[2 * n_total + i]];
        widest = widest.max(dot3(d, d).sqrt());
    }
    let root = (n_total as f64 + kappa).sqrt();
    let spread = alpha * root * widest;
    let limit = chart_limit_angle();
    let effective_alpha = if spread.is_finite() && spread > limit {
        limit / (root * widest)
    } else {
        alpha
    };
    let (gamma, w_m, w_c) = ukf_weights_dyn(effective_alpha, beta, kappa, n_total)?;
    let count = 2 * n_total + 1;
    let mut q_pts = vec![[0.0; 4]; count];
    let mut w_pts = vec![[0.0; 3]; count];
    let mut aug_pts = AugmentedRows {
        data: vec![0.0; count * n_aug],
        width: n_aug,
    };
    q_pts[0] = normalize(q);
    w_pts[0] = w;
    aug_pts[0].copy_from_slice(aug_state);
    for i in 0..n_total {
        let offset = |row: usize| gamma * s_mat[row * n_total + i];
        let d_theta = [offset(0), offset(1), offset(2)];
        // Normalizing the center again can create a false measurement spread.
        if d_theta == [0.0; 3] {
            q_pts[1 + i] = q_pts[0];
            q_pts[1 + n_total + i] = q_pts[0];
        } else {
            let dq = rotation_to_q(d_theta);
            q_pts[1 + i] = normalize(mul(dq, q_pts[0]));
            q_pts[1 + n_total + i] = normalize(mul(conjugate(dq), q_pts[0]));
        }
        for j in 0..3 {
            let delta = offset(3 + j);
            w_pts[1 + i][j] = w[j] + delta;
            w_pts[1 + n_total + i][j] = w[j] - delta;
        }
        for j in 0..n_aug {
            let delta = offset(6 + j);
            aug_pts[1 + i][j] = aug_state[j] + delta;
            aug_pts[1 + n_total + i][j] = aug_state[j] - delta;
        }
    }
    Ok(AugmentedSigmaPoints {
        q_pts,
        w_pts,
        aug_pts,
        w_m,
        w_c,
    })
}

pub(crate) fn state_deviations_augmented(
    q_pts: &[[f64; 4]],
    w_pts: &[[f64; 3]],
    aug_pts: &AugmentedRows,
    q_ref: [f64; 4],
    w_ref: [f64; 3],
    aug_ref: &[f64],
) -> Vec<f64> {
    let count = q_pts.len();
    let n_aug = aug_ref.len();
    let n_total = 6 + n_aug;
    let mut deviations = vec![0.0; count * n_total];
    // For identical attitudes, q * conjugate(q) can invent a small rotation.
    let fixed_attitude = q_pts.iter().all(|q| *q == q_pts[0]);
    let q_ref_conj = conjugate(q_ref);
    for k in 0..count {
        let d_theta = if fixed_attitude {
            [0.0; 3]
        } else {
            quaternion_to_rotation_vector(mul(q_pts[k], q_ref_conj))
        };
        deviations[k * n_total] = d_theta[0];
        deviations[k * n_total + 1] = d_theta[1];
        deviations[k * n_total + 2] = d_theta[2];
        deviations[k * n_total + 3] = w_pts[k][0] - w_ref[0];
        deviations[k * n_total + 4] = w_pts[k][1] - w_ref[1];
        deviations[k * n_total + 5] = w_pts[k][2] - w_ref[2];
        for j in 0..n_aug {
            deviations[k * n_total + 6 + j] = aug_pts[k][j] - aug_ref[j];
        }
    }
    deviations
}

/// Prediction owns these points. Propagate them in place before computing the mean.
#[allow(clippy::type_complexity)]
pub(crate) fn propagate_sigma_points_augmented(
    pts: &mut AugmentedSigmaPoints,
    aug_meta: &AugmentedMeta,
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
    dt: f64,
) -> Result<([f64; 4], [f64; 3], Vec<f64>, Vec<f64>), &'static str> {
    let dynamic_mode = aug_meta.estimate_inertia
        || aug_meta.estimate_residual_dipole
        || aug_meta.estimate_external_torque;

    use super::augmented_attitude_mekf::InertiaSolve;
    let fixed = if dynamic_mode && !aug_meta.estimate_inertia {
        Some(InertiaSolve::new(&[], aug_meta, nominal_inertia)?)
    } else {
        None
    };
    for k in 0..pts.q_pts.len() {
        clamp_inertia_augmented(&mut pts.aug_pts[k], aug_meta);
        let (q, w) = (pts.q_pts[k], pts.w_pts[k]);
        if !dynamic_mode {
            let increment = rotation_to_q([-w[0] * dt, -w[1] * dt, -w[2] * dt]);
            pts.q_pts[k] = normalize(mul(increment, q));
        } else {
            let local;
            let factor = if let Some(factor) = &fixed {
                factor
            } else {
                local = InertiaSolve::new(&pts.aug_pts[k], aug_meta, nominal_inertia)?;
                &local
            };
            (pts.q_pts[k], pts.w_pts[k]) = rk4_propagate_state(
                q,
                w,
                &pts.aug_pts[k],
                aug_meta,
                factor,
                applied_torque,
                wheel_momentum,
                mag_field_i,
                dt,
            )?;
        }
    }

    Ok(propagated_statistics(
        &pts.q_pts,
        &pts.w_pts,
        &pts.aug_pts,
        &pts.w_m,
        aug_meta,
    ))
}

pub(crate) fn propagated_statistics(
    q_prop: &[[f64; 4]],
    w_prop: &[[f64; 3]],
    aug_prop: &AugmentedRows,
    w_m: &[f64],
    aug_meta: &AugmentedMeta,
) -> ([f64; 4], [f64; 3], Vec<f64>, Vec<f64>) {
    let count = q_prop.len();
    let n_aug = aug_meta.n_aug;
    let q_mean = quaternion_mean_dyn(q_prop, w_m);
    let mut w_mean = [0.0; 3];
    for k in 0..count {
        w_mean[0] += w_m[k] * w_prop[k][0];
        w_mean[1] += w_m[k] * w_prop[k][1];
        w_mean[2] += w_m[k] * w_prop[k][2];
    }
    let mut aug_mean = vec![0.0; n_aug];
    if n_aug > 0 {
        for k in 0..count {
            for j in 0..n_aug {
                aug_mean[j] += w_m[k] * aug_prop[k][j];
            }
        }
        clamp_inertia_augmented(&mut aug_mean, aug_meta);
    }
    let deviations =
        state_deviations_augmented(q_prop, w_prop, aug_prop, q_mean, w_mean, &aug_mean);
    (q_mean, w_mean, aug_mean, deviations)
}

pub(crate) fn build_process_noise_augmented(
    acceleration_psd: Mat3,
    aug_psd: &[f64],
    dt: f64,
) -> Vec<f64> {
    let n_aug = aug_psd.len();
    let n_total = 6 + n_aug;
    let mut noise = vec![0.0; n_total * n_total];
    let dt3_3 = dt.powi(3) / 3.0;
    let dt2_2 = dt.powi(2) / 2.0;
    for i in 0..3 {
        for j in 0..3 {
            noise[i * n_total + j] = acceleration_psd[i][j] * dt3_3;
            let cross_val = -acceleration_psd[i][j] * dt2_2;
            noise[i * n_total + 3 + j] = cross_val;
            noise[(3 + i) * n_total + j] = cross_val;
            noise[(3 + i) * n_total + 3 + j] = acceleration_psd[i][j] * dt;
        }
    }
    for j in 0..n_aug {
        noise[(6 + j) * n_total + 6 + j] = aug_psd[j] * dt;
    }
    noise
}

pub fn predict_augmented_ukf(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    p: &[f64],
    n_total: usize,
    acceleration_psd: Mat3,
    aug_psd: &[f64],
    aug_meta: &AugmentedMeta,
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
    dt: f64,
    alpha: f64,
    beta: f64,
    kappa: f64,
) -> Result<AugmentedEstimate, &'static str> {
    if !dt.is_finite() || dt < 0.0 {
        return Err("dt must be finite and nonnegative");
    }
    if dt == 0.0 {
        if p.iter().any(|x| !x.is_finite()) {
            return Err("UKF covariance must be finite");
        }
        validate_ukf_params_dyn(alpha, beta, kappa, n_total)?;
        return Ok((q, w, aug_state.to_vec(), sym_dyn(p, n_total)));
    }
    let s_mat = cholesky_psd_dyn(p, n_total)?;
    let mut pts =
        sigma_points_from_factor_augmented(q, w, aug_state, &s_mat, n_total, alpha, beta, kappa)?;
    let (q_mean, w_mean, aug_mean, deviations) = propagate_sigma_points_augmented(
        &mut pts,
        aug_meta,
        nominal_inertia,
        applied_torque,
        wheel_momentum,
        mag_field_i,
        dt,
    )?;
    let noise = build_process_noise_augmented(acceleration_psd, aug_psd, dt);
    let p_pred = predicted_covariance(&deviations, &pts.w_c, noise, n_total);
    Ok((q_mean, w_mean, aug_mean, p_pred))
}

pub(crate) fn predicted_covariance(
    deviations: &[f64],
    weights: &[f64],
    mut p_pred: Vec<f64>,
    n_total: usize,
) -> Vec<f64> {
    let count = weights.len();
    for k in 0..count {
        let wc = weights[k];
        let row = &deviations[k * n_total..(k + 1) * n_total];
        for i in 0..n_total {
            let w_ri = wc * row[i];
            for j in 0..n_total {
                p_pred[i * n_total + j] += w_ri * row[j];
            }
        }
    }
    sym_dyn(&p_pred, n_total)
}

pub(crate) struct UnscentedCorrection {
    pub next: ([f64; 4], [f64; 3], Vec<f64>, Vec<f64>),
    pub gain: Vec<f64>,
    // Row-major Pzz in the UKF or its final lower factor in the SRUKF.
    pub innovation: Vec<f64>,
}

impl UnscentedCorrection {
    /// Evaluate the sensor once on the accepted augmented posterior. A missing
    /// post-fit prediction invalidates only the residual field.
    pub(crate) fn post_fit(
        &self,
        i: usize,
        observed: &[f64],
        config: &SensorConfig,
        bias_map: &[[isize; 2]],
    ) -> [f64; 3] {
        let (q, w, aug, _) = &self.next;
        let kind = config.code[i];
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER {
            let mount = normalize(mul(config.misalignment[i], config.orientation[i]));
            let predicted = normalize(mul(mount, *q));
            let obs = normalize([observed[0], observed[1], observed[2], observed[3]]);
            return quaternion_to_rotation_vector(mul(obs, conjugate(predicted)));
        }

        let m = observed.len();
        let offset = bias_map.get(i).map(|b| b[0]).unwrap_or(-1);
        let bias = if offset >= 0 {
            &aug[offset as usize..offset as usize + m]
        } else {
            &config.bias[i][..m]
        };
        if kind == SENSOR_GYROSCOPE {
            let mount = normalize(mul(config.misalignment[i], config.orientation[i]));
            let rotated = mul3v(dcm(mount), *w);
            return std::array::from_fn(|j| observed[j] - (rotated[j] + bias[j]));
        }

        let mut post = [f64::NAN; 3];
        let prediction = if Saturation::new(config, i, observed).latent_field {
            raw_magnetic_prediction(config, i, *q, bias)
        } else {
            direction_prediction_ungated_with_bias(config, i, *q, bias)
        };
        if let Ok((_, predicted)) = prediction {
            for j in 0..m {
                let r = observed[j] - predicted[j];
                if r.is_finite() {
                    post[j] = if matches!(kind, SENSOR_FINE_SUN_SENSOR | SENSOR_FINE_EARTH_SENSOR) {
                        wrap_angle(r)
                    } else {
                        r
                    };
                }
            }
        }
        post
    }
}

pub(crate) fn correct_unscented_augmented(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    p: &[f64],
    n_total: usize,
    dx_pts: &[f64],
    dz_pts: &[f64],
    m: usize,
    w_c: &[f64],
    r_cov: &[f64],
    residual: &[f64],
    aug_meta: &AugmentedMeta,
) -> Result<UnscentedCorrection, &'static str> {
    let count = w_c.len();
    let mut p_zz = r_cov.to_vec();
    for k in 0..count {
        let wc = w_c[k];
        let dz = &dz_pts[k * m..(k + 1) * m];
        for i in 0..m {
            let w_di = wc * dz[i];
            for j in 0..m {
                p_zz[i * m + j] += w_di * dz[j];
            }
        }
    }
    p_zz = sym_dyn(&p_zz, m);

    let mut p_xz = vec![0.0; n_total * m];
    for k in 0..count {
        let wc = w_c[k];
        let dx = &dx_pts[k * n_total..(k + 1) * n_total];
        let dz = &dz_pts[k * m..(k + 1) * m];
        for i in 0..n_total {
            let w_xi = wc * dx[i];
            for j in 0..m {
                p_xz[i * m + j] += w_xi * dz[j];
            }
        }
    }

    // p_xz_t is m x n_total; solve p_zz * X = p_xz^T => gain = X^T (n_total x m)
    let mut p_xz_t = vec![0.0; m * n_total];
    for i in 0..n_total {
        for j in 0..m {
            p_xz_t[j * n_total + i] = p_xz[i * m + j];
        }
    }
    let mut x = p_xz_t;
    innovation_solve(&p_zz, m, &mut x, n_total).ok_or("innovation covariance is singular")?;
    let mut gain = vec![0.0; n_total * m];
    for i in 0..m {
        for j in 0..n_total {
            gain[j * m + i] = x[i * n_total + j];
        }
    }

    let mut delta = vec![0.0; n_total];
    for i in 0..n_total {
        delta[i] = (0..m).map(|j| gain[i * m + j] * residual[j]).sum();
    }

    let q_next = normalize(mul(rotation_to_q([delta[0], delta[1], delta[2]]), q));
    let w_next = [w[0] + delta[3], w[1] + delta[4], w[2] + delta[5]];
    let mut aug_next = aug_state.to_vec();
    for i in 0..aug_next.len() {
        aug_next[i] += delta[6 + i];
    }
    clamp_inertia_augmented(&mut aug_next, aug_meta);

    let k_pzz = matmul_dyn(&gain, n_total, m, &p_zz, m);
    let k_pzz_kt = matmul_nt_dyn(&k_pzz, n_total, m, &gain, n_total);
    let mut p_raw = vec![0.0; n_total * n_total];
    for idx in 0..(n_total * n_total) {
        p_raw[idx] = p[idx] - k_pzz_kt[idx];
    }

    let mut reset = identity_dyn(n_total);
    let jl = so3_left_jacobian([delta[0], delta[1], delta[2]]);
    for i in 0..3 {
        for j in 0..3 {
            reset[i * n_total + j] = jl[i][j];
        }
    }
    let r_p = matmul_dyn(&reset, n_total, n_total, &p_raw, n_total);
    let p_next = matmul_nt_dyn(&r_p, n_total, n_total, &reset, n_total);
    Ok(UnscentedCorrection {
        next: (q_next, w_next, aug_next, sym_dyn(&p_next, n_total)),
        gain,
        innovation: p_zz,
    })
}

pub(crate) fn compute_measurement_sigma_points(
    kind: i64,
    i: usize,
    meas_width: usize,
    observed: &[f64],
    pts: &AugmentedSigmaPoints,
    sensor_config: &SensorConfig,
    sensor_bias_map: &[[isize; 2]],
) -> Option<(Vec<f64>, Vec<f64>, [f64; 2])> {
    let count = pts.q_pts.len();
    if kind == SENSOR_GYROSCOPE {
        let mount_q = normalize(mul(
            sensor_config.misalignment[i],
            sensor_config.orientation[i],
        ));
        let mount = dcm(mount_q);
        let b_off = sensor_bias_map.get(i).map(|m| m[0]).unwrap_or(-1);
        let mut z_pts = vec![0.0; count * 3];
        let mut z_mean = [0.0; 3];
        for k in 0..count {
            let b_k = if b_off >= 0 {
                let u = b_off as usize;
                [pts.aug_pts[k][u], pts.aug_pts[k][u + 1], pts.aug_pts[k][u + 2]]
            } else {
                [
                    sensor_config.bias[i][0],
                    sensor_config.bias[i][1],
                    sensor_config.bias[i][2],
                ]
            };
            let mw = [
                mount[0][0] * pts.w_pts[k][0]
                    + mount[0][1] * pts.w_pts[k][1]
                    + mount[0][2] * pts.w_pts[k][2]
                    + b_k[0],
                mount[1][0] * pts.w_pts[k][0]
                    + mount[1][1] * pts.w_pts[k][1]
                    + mount[1][2] * pts.w_pts[k][2]
                    + b_k[1],
                mount[2][0] * pts.w_pts[k][0]
                    + mount[2][1] * pts.w_pts[k][1]
                    + mount[2][2] * pts.w_pts[k][2]
                    + b_k[2],
            ];
            z_pts[k * 3] = mw[0];
            z_pts[k * 3 + 1] = mw[1];
            z_pts[k * 3 + 2] = mw[2];
            z_mean[0] += pts.w_m[k] * mw[0];
            z_mean[1] += pts.w_m[k] * mw[1];
            z_mean[2] += pts.w_m[k] * mw[2];
        }
        let mut dz = z_pts;
        for row in dz.as_chunks_mut::<3>().0 {
            for a in 0..3 {
                row[a] -= z_mean[a];
            }
        }
        let res = vec![
            observed[0] - z_mean[0],
            observed[1] - z_mean[1],
            observed[2] - z_mean[2],
        ];
        Some((dz, res, [0.0; 2]))
    } else if kind == SENSOR_AUTONOMOUS_STAR_TRACKER {
        let mount_q = normalize(mul(
            sensor_config.misalignment[i],
            sensor_config.orientation[i],
        ));
        let mut z_pts = Vec::with_capacity(count);
        for &q_pt in &pts.q_pts[..count] {
            z_pts.push(normalize(mul(mount_q, q_pt)));
        }
        let z_mean = quaternion_mean_dyn(&z_pts, &pts.w_m);
        let z_mean_conj = conjugate(z_mean);
        let mut dz = vec![0.0; count * 3];
        for k in 0..count {
            let d = quaternion_to_rotation_vector(mul(z_pts[k], z_mean_conj));
            dz[k * 3] = d[0];
            dz[k * 3 + 1] = d[1];
            dz[k * 3 + 2] = d[2];
        }
        let q_obs = normalize([observed[0], observed[1], observed[2], observed[3]]);
        let r_vec = quaternion_to_rotation_vector(mul(q_obs, z_mean_conj));
        Some((dz, vec![r_vec[0], r_vec[1], r_vec[2]], [0.0; 2]))
    } else {
        let b_off = sensor_bias_map.get(i).map(|m| m[0]).unwrap_or(-1);
        let mut z_pts = vec![0.0; count * meas_width];
        let raw = Saturation::new(sensor_config, i, observed).latent_field;
        for k in 0..count {
            let bias = if b_off >= 0 {
                let u = b_off as usize;
                &pts.aug_pts[k][u..u + meas_width]
            } else {
                &[]
            };
            // The finite reading gates the measurement for every sigma point.
            let prediction = if raw {
                raw_magnetic_prediction(sensor_config, i, pts.q_pts[k], bias)
            } else {
                direction_prediction_ungated_with_bias(sensor_config, i, pts.q_pts[k], bias)
            };
            let Ok((_, z_k)) = prediction else {
                return None;
            };
            if z_k[..meas_width].iter().any(|x| !x.is_finite()) {
                return None;
            }
            for a in 0..meas_width {
                z_pts[k * meas_width + a] = z_k[a];
            }
        }
        if kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR {
            let mut dz = z_pts;
            let mut res = vec![0.0; meas_width];
            let mut extra = [0.0; 2];
            let mut angles = vec![0.0; count];
            let mut pole = vec![0.0; count];
            let poles: Vec<[f64; 2]> = (0..count)
                .map(|k| fine_pole_weights(sensor_config, i, pts.q_pts[k]))
                .collect();
            for a in 0..meas_width {
                for k in 0..count {
                    angles[k] = dz[k * meas_width + a];
                    pole[k] = poles[k][a];
                }
                let (mean, variance) = fine_deviations(&mut angles, &pts.w_m, &pole);
                for k in 0..count {
                    dz[k * meas_width + a] = angles[k];
                }
                res[a] = wrap_angle(observed[a] - mean);
                extra[a] = variance;
            }
            Some((dz, res, extra))
        } else {
            let mut z_mean = vec![0.0; meas_width];
            for k in 0..count {
                for a in 0..meas_width {
                    z_mean[a] += pts.w_m[k] * z_pts[k * meas_width + a];
                }
            }
            let mut dz = z_pts;
            for row in dz.chunks_exact_mut(meas_width) {
                for a in 0..meas_width {
                    row[a] -= z_mean[a];
                }
            }
            let mut res = vec![0.0; meas_width];
            for a in 0..meas_width {
                res[a] = observed[a] - z_mean[a];
            }
            Some((dz, res, [0.0; 2]))
        }
    }
}

/// Covariance of the fine-sensor angle curvature the sigma points miss: the
/// `second_order_noise` term of the sequential UKF (see there), built from the
/// attitude rows of the augmented sigma points. A fine-sensor bias adds to the
/// angles, so the other rows add no curvature. `2 w_m[1]` is `1 / gamma^2`.
/// Returns `None` if an angle is not finite.
pub(crate) fn second_order_noise_augmented(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
    dx_pts: &[f64],
    n_total: usize,
    w_m: &[f64],
) -> Result<Option<[[f64; 2]; 2]>, &'static str> {
    let (_, centre) = direction_prediction_ungated(config, index, q)?;
    let n = (dx_pts.len() / n_total - 1) / 2;
    let row = |k: usize| {
        let start = (1 + k) * n_total;
        [dx_pts[start], dx_pts[start + 1], dx_pts[start + 2]]
    };
    let mut extra = [[0.0; 2]; 2];
    for a in 0..n {
        let u = row(a);
        if u == [0.0; 3] {
            continue;
        }
        for b in (a + 1)..n {
            let v = row(b);
            if v == [0.0; 3] {
                continue;
            }
            let mut diff = [0.0; 2];
            for corner in 0..4 {
                let su = if corner < 2 { 0.5 } else { -0.5 };
                let sv = if corner % 2 == 0 { 0.5 } else { -0.5 };
                let offset = [
                    su * u[0] + sv * v[0],
                    su * u[1] + sv * v[1],
                    su * u[2] + sv * v[2],
                ];
                let (_, z) = direction_prediction_ungated(
                    config,
                    index,
                    normalize(mul(rotation_to_q(offset), q)),
                )?;
                for j in 0..2 {
                    diff[j] += 4.0 * su * sv * wrap_angle(z[j] - centre[j]);
                }
            }
            for value in &mut diff {
                *value *= 2.0 * w_m[1];
            }
            for j in 0..2 {
                for k in 0..2 {
                    extra[j][k] += diff[j] * diff[k];
                }
            }
        }
    }
    Ok(extra
        .iter()
        .flatten()
        .all(|x| x.is_finite())
        .then_some(extra))
}

/// One step of the augmented UKF with the fine-sensor underweighting off.
/// [`step_augmented_ukf_with_underweighting`] takes the switch.
pub fn step_augmented_ukf(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    p: &[f64],
    n_total: usize,
    acceleration_psd: Mat3,
    aug_psd: &[f64],
    aug_meta: &AugmentedMeta,
    sensor_bias_map: &[[isize; 2]],
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
    dt: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    alpha: f64,
    beta: f64,
    kappa: f64,
) -> Result<AugmentedEstimate, &'static str> {
    step_impl(
        q,
        w,
        aug_state,
        p,
        n_total,
        acceleration_psd,
        aug_psd,
        aug_meta,
        sensor_bias_map,
        nominal_inertia,
        applied_torque,
        wheel_momentum,
        mag_field_i,
        dt,
        readings,
        sensor_config,
        alpha,
        beta,
        kappa,
        false,
        None,
    )
}

/// [`step_augmented_ukf`] with the fine-sensor underweighting switched on or off.
pub fn step_augmented_ukf_with_underweighting(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    p: &[f64],
    n_total: usize,
    acceleration_psd: Mat3,
    aug_psd: &[f64],
    aug_meta: &AugmentedMeta,
    sensor_bias_map: &[[isize; 2]],
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
    dt: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    alpha: f64,
    beta: f64,
    kappa: f64,
    fine_sensor_underweighting: bool,
) -> Result<AugmentedEstimate, &'static str> {
    step_impl(
        q,
        w,
        aug_state,
        p,
        n_total,
        acceleration_psd,
        aug_psd,
        aug_meta,
        sensor_bias_map,
        nominal_inertia,
        applied_torque,
        wheel_momentum,
        mag_field_i,
        dt,
        readings,
        sensor_config,
        alpha,
        beta,
        kappa,
        fine_sensor_underweighting,
        None,
    )
}

// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn step_impl(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    p: &[f64],
    n_total: usize,
    acceleration_psd: Mat3,
    aug_psd: &[f64],
    aug_meta: &AugmentedMeta,
    sensor_bias_map: &[[isize; 2]],
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
    dt: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    alpha: f64,
    beta: f64,
    kappa: f64,
    underweighting: bool,
    mut diagnostics: Option<&mut [f64]>,
) -> Result<AugmentedEstimate, &'static str> {
    let (mut q, mut w, mut aug_state, mut p) = predict_augmented_ukf(
        q,
        w,
        aug_state,
        p,
        n_total,
        acceleration_psd,
        aug_psd,
        aug_meta,
        nominal_inertia,
        applied_torque,
        wheel_momentum,
        mag_field_i,
        dt,
        alpha,
        beta,
        kappa,
    )?;

    for i in 0..sensor_config.code.len() {
        let kind = sensor_config.code[i];
        if !sensor_config.enabled[i]
            || !(SENSOR_GYROSCOPE..=SENSOR_FINE_EARTH_SENSOR).contains(&kind)
        {
            continue;
        }
        let obs_width = sensor_width(kind);
        let off = sensor_config.offsets[i];
        if off + obs_width > readings.len() {
            continue;
        }
        let observed = &readings[off..off + obs_width];
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER && observed == [0.0; 4] {
            continue;
        }
        if observed.iter().any(|x| !x.is_finite()) {
            continue;
        }
        if matches!(
            kind,
            SENSOR_MAGNETOMETER
                | SENSOR_COARSE_SUN_SENSOR
                | SENSOR_FINE_SUN_SENSOR
                | SENSOR_FINE_EARTH_SENSOR
        ) && sensor_config.reference.get(i).is_none()
        {
            continue;
        }

        // A failed state factor affects every reading. Let the estimator
        // failure policy handle it, even when the entries are still finite.
        let s_mat = cholesky_psd_dyn(&p, n_total)?;
        let pts = sigma_points_from_factor_augmented(
            q, w, &aug_state, &s_mat, n_total, alpha, beta, kappa,
        )?;
        let dx_pts = state_deviations_augmented(
            &pts.q_pts,
            &pts.w_pts,
            &pts.aug_pts,
            q,
            w,
            &aug_state,
        );
        let meas_width = sensor_residual_width(kind);
        let scalars_i = sensor_config.scalars.get(i).copied().unwrap_or([0.0; 3]);
        let r_mat3 = sensor_noise_matrix(kind, meas_width, &sensor_config.noise_cholesky[i], scalars_i);
        let mut r_cov = vec![0.0; meas_width * meas_width];
        for a in 0..meas_width {
            for b in 0..meas_width {
                r_cov[a * meas_width + b] = r_mat3[a][b];
            }
        }

        let Some((mut dz_pts, mut residual, extra)) = compute_measurement_sigma_points(
            kind,
            i,
            meas_width,
            observed,
            &pts,
            sensor_config,
            sensor_bias_map,
        ) else {
            sensor_config.report_skipped(
                i,
                format_args!("augmented UKF sensor {i}"),
                "predicted measurement is not finite",
            );
            continue;
        };

        let mut saturation = Saturation::new(sensor_config, i, observed);
        if !saturation.unscented(
            dz_pts.as_chunks_mut::<3>().0,
            &pts.w_c,
            &mut residual,
            &mut r_cov,
        ) {
            continue;
        }

        if meas_width == 2 {
            r_cov[0] += extra[0];
            r_cov[3] += extra[1];
            if underweighting {
                let Some(second) =
                    second_order_noise_augmented(sensor_config, i, q, &dx_pts, n_total, &pts.w_m)?
                else {
                    sensor_config.report_skipped(
                        i,
                        format_args!("augmented UKF sensor {i}"),
                        "predicted measurement is not finite",
                    );
                    continue;
                };
                for j in 0..2 {
                    for k in 0..2 {
                        r_cov[j * 2 + k] += second[j][k];
                    }
                }
            }
        }

        if let Ok(corr) = correct_unscented_augmented(
            q,
            w,
            &aug_state,
            &p,
            n_total,
            &dx_pts,
            &dz_pts,
            meas_width,
            &pts.w_c,
            &r_cov,
            &residual,
            aug_meta,
        ) {
            if let Some(out) = diagnostics.as_deref_mut() {
                let mut post = corr.post_fit(i, observed, sensor_config, sensor_bias_map);
                for a in 0..3 {
                    post[a] += saturation.shift[a];
                }
                let nis = diagnostic_nis(&corr.innovation, &residual);
                record_augmented_measurement(
                    out, &residual, &corr.innovation, nis, &post, &corr.gain,
                );
                mask_diagnostics(out, 43, saturation.discarded());
            }
            (q, w, aug_state, p) = corr.next;
        } else {
            sensor_config.report_skipped(
                i,
                "augmented UKF measurement",
                "innovation covariance is singular",
            );
        }
    }

    Ok((q, w, aug_state, p))
}

pub fn step_diagnostics(
    state: &mut AugmentedUkfRuntimeState,
    dt: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
) -> Result<Vec<f64>, &'static str> {
    let n_aug = state.base.aug_state.len();
    let n_total = state.base.n_total;
    let cov_len = n_total * n_total;
    let mut out = vec![f64::NAN; 96 + n_aug + cov_len];
    let (qn, wn, an, pn) = step_impl(
        state.base.quaternion,
        state.base.rate,
        &state.base.aug_state,
        &state.base.covariance,
        state.base.n_total,
        state.base.acceleration_psd,
        &state.base.aug_psd,
        &state.base.aug_meta,
        &state.base.sensor_bias_map,
        state.base.nominal_inertia,
        applied_torque,
        wheel_momentum,
        mag_field_i,
        dt,
        readings,
        sensor_config,
        state.alpha,
        state.beta,
        state.kappa,
        state.fine_sensor_underweighting,
        Some(&mut out),
    )?;
    state.base.quaternion = qn;
    state.base.rate = wn;
    state.base.aug_state = an;
    state.base.covariance = pn;

    out[..4].copy_from_slice(&state.base.quaternion);
    out[4..7].copy_from_slice(&state.base.rate);
    for a in 0..6 {
        for b in 0..6 {
            out[7 + a * 6 + b] = state.base.covariance[a * n_total + b];
        }
    }
    for a in 0..3 {
        for b in 0..3 {
            out[78 + a * 3 + b] = state.base.covariance[a * n_total + b];
            out[87 + a * 3 + b] = state.base.covariance[(a + 3) * n_total + (b + 3)];
        }
    }
    if n_aug > 0 {
        out[96..96 + n_aug].copy_from_slice(&state.base.aug_state);
    }
    out[96 + n_aug..96 + n_aug + cov_len].copy_from_slice(&state.base.covariance);
    Ok(out)
}
