//! Augmented square-root unscented Kalman filter with optional sensor bias, inertia, dipole, and torque estimation.

use super::attitude_mekf::SensorConfig;
use super::augmented_attitude_mekf::{
    clamp_inertia_augmented, identity_dyn, matmul_nt_dyn, mul, normalize,
    record_augmented_measurement, sym_dyn, AugmentedAttitudeMEKF, AugmentedConfig,
    AugmentedEstimate, AugmentedMeta, AugmentedRuntimeState, PsdSpec,
};
use super::augmented_attitude_ukf::{
    build_process_noise_augmented, cholesky_psd_dyn, compute_measurement_sigma_points,
    propagate_sigma_points_augmented, second_order_noise_augmented,
    sigma_points_from_factor_augmented, state_deviations_augmented, validate_ukf_params_dyn,
    UnscentedCorrection,
};
use super::base::Mat3;
use super::innovation::{innovation_solve, sqrt_factor_singular, srukf_correction};
use crate::runtime_codes::{
    sensor_residual_width, sensor_width, SENSOR_AUTONOMOUS_STAR_TRACKER, SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GYROSCOPE, SENSOR_MAGNETOMETER,
};
use math_native::{rotvec_to_quat as rotation_to_q, so3_left_jacobian};

use super::saturation::{mask_diagnostics, Saturation};

#[derive(Clone, Debug, PartialEq)]
pub struct AugmentedAttitudeSRUKF {
    pub base: AugmentedAttitudeMEKF,
    pub alpha: f64,
    pub beta: f64,
    pub kappa: f64,
    /// Add the second-order covariance of the fine Sun/Earth angles, from the
    /// attitude rows of the sigma points, to their noise. On by default.
    pub fine_sensor_underweighting: bool,
}

#[derive(Clone, Debug)]
pub struct AugmentedSrukfRuntimeState {
    pub base: AugmentedRuntimeState,
    pub alpha: f64,
    pub beta: f64,
    pub kappa: f64,
    pub fine_sensor_underweighting: bool,
}

impl AugmentedAttitudeSRUKF {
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
    ) -> Result<AugmentedSrukfRuntimeState, String> {
        let base = self.base.into_runtime_state(sensors, satellite_inertia)?;
        Ok(AugmentedSrukfRuntimeState {
            base,
            alpha: self.alpha,
            beta: self.beta,
            kappa: self.kappa,
            fine_sensor_underweighting: self.fine_sensor_underweighting,
        })
    }
}

// Only retain a factor if we can rule out a correlation eigenvalue below
// the existing repair threshold. Forward substitution bounds each row of
// |L^-1 diag(sqrt(diag(P)))|. Their squared sum bounds the inverse norm.
pub(crate) fn retain_factor(cache: &mut Vec<f64>, lower: Vec<f64>, p: &[f64], n: usize) {
    cache.clear();
    let mut bound = vec![0.; n];
    let mut total = 0.;
    for i in 0..n {
        let diag = lower[i * n + i];
        let variance = p[i * n + i];
        if diag <= 0. || variance <= 0. {
            return;
        }
        let mut row = variance.sqrt();
        for j in 0..i {
            row += lower[i * n + j].abs() * bound[j];
        }
        bound[i] = row / diag;
        total += bound[i] * bound[i];
        if !total.is_finite() || total >= 1e8 {
            return;
        }
    }
    *cache = lower;
}

pub(crate) fn take_factor(
    cache: &mut Vec<f64>,
    p: &[f64],
    n: usize,
) -> Result<Vec<f64>, &'static str> {
    if cache.len() == n * n {
        Ok(std::mem::take(cache))
    } else {
        cholesky_psd_dyn(p, n)
    }
}

/// Householder QR on `rows x cols` row-major matrix (`rows >= cols`), returning lower-triangular
/// `S = R^T` (`cols x cols`) with non-negative diagonal entries.
pub(crate) fn qr_to_lower_dyn(a_in: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut a = a_in.to_vec();
    for k in 0..cols {
        let mut scale = 0.0_f64;
        for i in k..rows {
            scale = scale.max(a[i * cols + k].abs());
        }
        if scale == 0.0 {
            continue;
        }
        let mut sum_sq = 0.0;
        for i in k..rows {
            let val = a[i * cols + k] / scale;
            sum_sq += val * val;
        }
        let norm = scale * sum_sq.sqrt();
        let alpha = if a[k * cols + k] >= 0.0 { -norm } else { norm };
        let v0 = a[k * cols + k] - alpha;
        let mut v_sq = v0 * v0;
        for i in (k + 1)..rows {
            v_sq += a[i * cols + k] * a[i * cols + k];
        }
        if v_sq > 0.0 {
            a[k * cols + k] = alpha;
            for j in (k + 1)..cols {
                let mut dot = v0 * a[k * cols + j];
                for i in (k + 1)..rows {
                    dot += a[i * cols + k] * a[i * cols + j];
                }
                let tau = 2.0 * dot / v_sq;
                a[k * cols + j] -= tau * v0;
                for i in (k + 1)..rows {
                    a[i * cols + j] -= tau * a[i * cols + k];
                }
            }
        }
    }

    let mut s = vec![0.0; cols * cols];
    for i in 0..cols {
        let sign = if a[i * cols + i] < 0.0 { -1.0 } else { 1.0 };
        for j in i..cols {
            s[j * cols + i] = sign * a[i * cols + j];
        }
    }
    s
}

fn rank1_fallback_dyn(s_mat: &[f64], vec: &[f64], n: usize, sign: f64) -> Vec<f64> {
    let mut p = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = sign * vec[i] * vec[j];
            for k in 0..n {
                sum += s_mat[i * n + k] * s_mat[j * n + k];
            }
            p[i * n + j] = sum;
        }
    }
    p
}

/// Rank-1 Cholesky update (`sign = +1.0`) or downdate (`sign = -1.0`) on lower-triangular `S`.
pub(crate) fn cholupdate_dyn(
    s_mat: &[f64],
    vec: &[f64],
    n: usize,
    sign: f64,
    innovation: bool,
) -> Result<Vec<f64>, &'static str> {
    let fallback = || {
        let raw = rank1_fallback_dyn(s_mat, vec, n, sign);
        // Test the raw innovation before the state covariance repair adds jitter.
        if innovation {
            innovation_solve(&raw, n, &mut [], 0).ok_or("innovation covariance is singular")?;
        }
        cholesky_psd_dyn(&raw, n)
    };
    let mut out = s_mat.to_vec();
    let mut x = vec.to_vec();
    for k in 0..n {
        let diag = out[k * n + k];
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
        out[k * n + k] = r;
        for j in (k + 1)..n {
            out[j * n + k] = (out[j * n + k] + sign * s * x[j]) / c;
            x[j] = c * x[j] - s * out[j * n + k];
        }
    }
    Ok(out)
}

fn predict_sqrt_augmented(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    s_mat: &[f64],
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
        validate_ukf_params_dyn(alpha, beta, kappa, n_total)?;
        return Ok((q, w, aug_state.to_vec(), s_mat.to_vec()));
    }
    let mut pts =
        sigma_points_from_factor_augmented(q, w, aug_state, s_mat, n_total, alpha, beta, kappa)?;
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
    let s_pred = predicted_factor(&deviations, &pts.w_c, &noise, n_total)?;
    Ok((q_mean, w_mean, aug_mean, s_pred))
}

pub(crate) fn predicted_factor(
    deviations: &[f64],
    weights: &[f64],
    noise: &[f64],
    n_total: usize,
) -> Result<Vec<f64>, &'static str> {
    let count = weights.len();
    let max_noise = noise.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let has_noise = max_noise > 0.0;
    let rows = (count - 1) + if has_noise { n_total } else { 0 };
    let mut compound = vec![0.0; rows * n_total];
    for k in 1..count {
        let scale = weights[k].sqrt();
        for j in 0..n_total {
            compound[(k - 1) * n_total + j] = scale * deviations[k * n_total + j];
        }
    }
    if has_noise {
        let s_q = cholesky_psd_dyn(noise, n_total)?;
        for i in 0..n_total {
            for j in 0..n_total {
                compound[(count - 1 + i) * n_total + j] = s_q[j * n_total + i];
            }
        }
    }
    let s_pred = qr_to_lower_dyn(&compound, rows, n_total);
    let sign0 = if weights[0] >= 0.0 { 1.0 } else { -1.0 };
    let scale0 = weights[0].abs().sqrt();
    let v0: Vec<f64> = (0..n_total).map(|j| scale0 * deviations[j]).collect();
    cholupdate_dyn(&s_pred, &v0, n_total, sign0, false)
}

pub fn predict_augmented_srukf(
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
    let s_in = cholesky_psd_dyn(p, n_total)?;
    let (q_mean, w_mean, aug_mean, s_pred) = predict_sqrt_augmented(
        q,
        w,
        aug_state,
        &s_in,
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
    let p_pred = matmul_nt_dyn(&s_pred, n_total, n_total, &s_pred, n_total);
    Ok((q_mean, w_mean, aug_mean, sym_dyn(&p_pred, n_total)))
}

fn correct_srukf_augmented(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    s_mat: &[f64],
    n_total: usize,
    dx_pts: &[f64],
    dz_pts: &[f64],
    m: usize,
    w_c: &[f64],
    s_r: &[f64],
    residual: &[f64],
    aug_meta: &AugmentedMeta,
) -> Result<UnscentedCorrection, &'static str> {
    let count = w_c.len();
    let rows = (count - 1) + m;
    let mut compound = vec![0.0; rows * m];
    for k in 1..count {
        let scale = w_c[k].sqrt();
        for a in 0..m {
            compound[(k - 1) * m + a] = scale * dz_pts[k * m + a];
        }
    }
    for i in 0..m {
        for j in 0..m {
            compound[(count - 1 + i) * m + j] = s_r[j * m + i];
        }
    }
    let s_z = qr_to_lower_dyn(&compound, rows, m);
    let sign0 = if w_c[0] >= 0.0 { 1.0 } else { -1.0 };
    let scale0 = w_c[0].abs().sqrt();
    let v0: Vec<f64> = (0..m).map(|a| scale0 * dz_pts[a]).collect();
    let s_z = cholupdate_dyn(&s_z, &v0, m, sign0, true)?;

    if sqrt_factor_singular(&s_z, m) {
        return Err("innovation covariance is singular");
    }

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

    // Solve S_z * Y = P_xz^T, then S_z^T * K^T = Y.
    let mut gain = vec![0.0; n_total * m];
    let mut y = vec![0.0; m];
    let mut k_row = vec![0.0; m];
    for r in 0..n_total {
        for a in 0..m {
            let mut sum = p_xz[r * m + a];
            for b in 0..a {
                sum -= s_z[a * m + b] * y[b];
            }
            y[a] = sum / s_z[a * m + a];
        }
        for a in (0..m).rev() {
            let mut sum = y[a];
            for b in (a + 1)..m {
                sum -= s_z[b * m + a] * k_row[b];
            }
            k_row[a] = sum / s_z[a * m + a];
        }
        for a in 0..m {
            gain[r * m + a] = k_row[a];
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

    let mut s_raw = s_mat.to_vec();
    let mut u_col = vec![0.0; n_total];
    for j in 0..m {
        for a in 0..n_total {
            let mut sum = 0.0;
            for k in j..m {
                sum += gain[a * m + k] * s_z[k * m + j];
            }
            u_col[a] = sum;
        }
        s_raw = cholupdate_dyn(&s_raw, &u_col, n_total, -1.0, false)?;
    }

    let mut reset = identity_dyn(n_total);
    let jl = so3_left_jacobian([delta[0], delta[1], delta[2]]);
    for i in 0..3 {
        for j in 0..3 {
            reset[i * n_total + j] = jl[i][j];
        }
    }
    let mut a_post = vec![0.0; n_total * n_total];
    for i in 0..n_total {
        for j in 0..n_total {
            let mut sum = 0.0;
            for k in 0..n_total {
                sum += reset[j * n_total + k] * s_raw[k * n_total + i];
            }
            a_post[i * n_total + j] = sum;
        }
    }
    let s_next = qr_to_lower_dyn(&a_post, n_total, n_total);
    Ok(UnscentedCorrection {
        next: (q_next, w_next, aug_next, s_next),
        gain,
        innovation: s_z,
    })
}

/// One step of the augmented SRUKF with the fine-sensor underweighting off.
/// [`step_augmented_srukf_with_underweighting`] takes the switch.
pub fn step_augmented_srukf(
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
        None,
    )
}

/// [`step_augmented_srukf`] with the fine-sensor underweighting switched on or off.
pub fn step_augmented_srukf_with_underweighting(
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
    mut factor: Option<&mut Vec<f64>>,
) -> Result<AugmentedEstimate, &'static str> {
    let s_in = match factor.as_deref_mut() {
        Some(cache) => take_factor(cache, p, n_total)?,
        None => cholesky_psd_dyn(p, n_total)?,
    };
    let (mut q, mut w, mut aug_state, mut s_mat) = predict_sqrt_augmented(
        q,
        w,
        aug_state,
        &s_in,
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

        let pts = sigma_points_from_factor_augmented(
            q, w, &aug_state, &s_mat, n_total, alpha, beta, kappa,
        )?;
        let dx_pts =
            state_deviations_augmented(&pts.q_pts, &pts.w_pts, &pts.aug_pts, q, w, &aug_state);
        let meas_width = sensor_residual_width(kind);
        let scalars_i = sensor_config.scalars.get(i).copied().unwrap_or([0.0; 3]);
        let chol_i = &sensor_config.noise_cholesky[i];
        let mut s_r = vec![0.0; meas_width * meas_width];
        if kind == SENSOR_COARSE_SUN_SENSOR {
            s_r[0] = scalars_i[2].abs();
        } else {
            for a in 0..meas_width {
                for b in 0..meas_width {
                    s_r[a * meas_width + b] = chol_i[a][b];
                }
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
                format_args!("augmented SRUKF sensor {i}"),
                "predicted measurement is not finite",
            );
            continue;
        };

        let mut saturation = Saturation::new(sensor_config, i, observed);
        if !saturation.square_root(
            dz_pts.as_chunks_mut::<3>().0,
            &pts.w_c,
            &mut residual,
            &mut s_r,
        ) {
            continue;
        }

        let mut added = [[extra[0], 0.0], [0.0, extra[1]]];
        if underweighting && meas_width == 2 {
            let Some(second) =
                second_order_noise_augmented(sensor_config, i, q, &dx_pts, n_total, &pts.w_m)?
            else {
                sensor_config.report_skipped(
                    i,
                    format_args!("augmented SRUKF sensor {i}"),
                    "predicted measurement is not finite",
                );
                continue;
            };
            for j in 0..2 {
                for k in 0..2 {
                    added[j][k] += second[j][k];
                }
            }
        }
        if added[0][0] > 0.0 || added[1][1] > 0.0 {
            let noise = super::attitude_sequential_srukf::noise_sqrt_plus(
                [[s_r[0], s_r[1]], [s_r[2], s_r[3]]],
                added,
            );
            s_r[..2].copy_from_slice(&noise[0]);
            s_r[2..].copy_from_slice(&noise[1]);
        }

        if let Some(corr) = srukf_correction(correct_srukf_augmented(
            q, w, &aug_state, &s_mat, n_total, &dx_pts, &dz_pts, meas_width, &pts.w_c, &s_r,
            &residual, aug_meta,
        ))? {
            if let Some(out) = diagnostics.as_deref_mut() {
                let mut post = corr.post_fit(i, observed, sensor_config, sensor_bias_map);
                for a in 0..3 {
                    post[a] += saturation.shift[a];
                }
                // Use the accepted lower factor after the signed central update.
                // NIS = ||Sz^-1 r||², without factoring the reconstructed Pzz.
                let m = meas_width;
                let sz = &corr.innovation;
                let mut covariance = [0.0; 9];
                let mut whitened = [0.0; 3];
                let mut nis = 0.0;
                for a in 0..m {
                    let mut value = residual[a];
                    for b in 0..a {
                        value -= sz[a * m + b] * whitened[b];
                    }
                    whitened[a] = value / sz[a * m + a];
                    nis += whitened[a] * whitened[a];
                    for b in 0..m {
                        covariance[a * m + b] =
                            (0..=a.min(b)).map(|j| sz[a * m + j] * sz[b * m + j]).sum();
                    }
                }
                record_augmented_measurement(out, &residual, &covariance, nis, &post, &corr.gain);
                mask_diagnostics(out, 43, saturation.discarded());
            }
            (q, w, aug_state, s_mat) = corr.next;
        } else {
            sensor_config.report_skipped(
                i,
                "augmented SRUKF measurement",
                "innovation covariance is singular",
            );
        }
    }

    let p_out = matmul_nt_dyn(&s_mat, n_total, n_total, &s_mat, n_total);
    if let Some(cache) = factor {
        retain_factor(cache, s_mat, &p_out, n_total);
    }
    Ok((q, w, aug_state, sym_dyn(&p_out, n_total)))
}

pub fn step_diagnostics(
    state: &mut AugmentedSrukfRuntimeState,
    dt: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
) -> Result<Vec<f64>, &'static str> {
    step_with_factor(
        state,
        dt,
        readings,
        sensor_config,
        applied_torque,
        wheel_momentum,
        mag_field_i,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_with_factor(
    state: &mut AugmentedSrukfRuntimeState,
    dt: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
    factor: Option<&mut Vec<f64>>,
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
        factor,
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
