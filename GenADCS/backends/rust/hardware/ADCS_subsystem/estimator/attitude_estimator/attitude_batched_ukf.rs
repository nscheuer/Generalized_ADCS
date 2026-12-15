//! Six-error-state batched unscented Kalman filter (UKF) with stack-allocated arrays.
//!
//! Each tick has two parts. Gyroscopes, magnetometers, star trackers and coarse Sun sensors
//! with a finite reading are stacked into a single measurement update, which does not depend
//! on the sensor order. Each fine Sun or fine Earth sensor with a finite reading is then
//! applied on its own, in sensor order, with sigma points drawn again from the estimate left
//! by the updates before it: the update of the sequential UKF. The two angles are far from
//! linear over a wide prior, and stacking them on the prior sigma points made the filter
//! overconfident.
//!
//! A fine sensor reading is fused whenever it is finite (the sensor saw the target); sigma
//! points are not tested against the field of view. A sensor with a finite reading that
//! cannot be used is skipped with a warning on stderr. Diagnostics describe the last update
//! of the tick: the last fine sensor applied, or the first three rows of the stacked update.

use super::attitude_mekf::SensorConfig;
use super::attitude_sequential_ukf::{
    cholesky6, fine_deviations, conjugate, correct_unscented, dcm, identity6, matmul6, mul, mul3v,
    normalize, quaternion_to_rotation_vector, record_measurement_diagnostics, rotation_to_q,
    sensor_noise_matrix, sigma_points, state_deviations, sym6, transpose6, validate_ukf_params,
    wrap_angle, SIGMA_COUNT,
};
#[allow(unused_imports)]
pub use super::attitude_sequential_ukf::{predict, predict_dynamics, predict_with, quaternion_mean};
use super::augmented_attitude_mekf::so3_left_jacobian;
use super::process_model::Process;
use super::base::{AttitudeEstimator, Mat3, Mat6};
use super::direction_correction::{
    coarse_sun_censoring, direction_prediction_ungated, innovation_solve, latent_prediction,
};

pub const COVARIANCE_SIZE: usize = 6;
const MAX_BATCH_MEAS: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeBatchedUKF {
    pub base: AttitudeEstimator,
    pub alpha: f64,
    pub beta: f64,
    pub kappa: f64,
}

impl AttitudeBatchedUKF {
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
        })
    }

    pub fn ukf_params(&self) -> [f64; 3] {
        [self.alpha, self.beta, self.kappa]
    }
}

/// Predict, then apply the stacked update of every sensor except the fine Sun and Earth
/// sensors (codes 4 and 5), which `fine_sensor_updates` applies afterwards.
#[allow(clippy::too_many_arguments)]
fn predict_and_stack(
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
    mut diagnostics: Option<&mut [f64; 96]>,
    process: Process,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    // Avoid creating spurious attitude variance from roundoff at zero dt.
    let (mut q, mut w, mut p) = if dt == 0.0 {
        (normalize(q_init), w_init, p_init)
    } else {
        predict_with(q_init, w_init, p_init, acceleration_psd, dt, alpha, beta, kappa, process)?
    };

    let (q_pts, w_pts, w_m, w_c) = sigma_points(q, w, p, alpha, beta, kappa)?;
    let mut dx_pts = state_deviations(&q_pts, &w_pts, q, w);
    // A deterministic attitude has zero cross-covariance even if q*q* rounds.
    if p[..3].iter().all(|row| row[..3] == [0.0; 3]) {
        for point in &mut dx_pts {
            point[..3].fill(0.0);
        }
    }

    let mut dz_t = [[0.0; SIGMA_COUNT]; MAX_BATCH_MEAS];
    let mut res_all = [0.0; MAX_BATCH_MEAS];
    let mut p_zz = vec![[0.0; MAX_BATCH_MEAS]; MAX_BATCH_MEAS];
    let mut m_total = 0usize;
    // (sensor index, first row, width) of each stacked measurement block.
    let mut blocks: Vec<(usize, usize, usize)> = Vec::new();

    for i in 0..config.code.len() {
        let kind = config.code[i];
        if !config.enabled[i] || !(0..=5).contains(&kind) {
            continue;
        }
        let obs_width = match kind {
            0 | 1 => 3,
            2 => 4,
            3 => 1,
            _ => 2,
        };
        let offset = config.offsets[i];
        let Some(observed) = readings.get(offset..offset + obs_width) else {
            continue;
        };
        if kind == 2 && observed == [0.0; 4] {
            continue;
        }
        if observed.iter().any(|x| !x.is_finite()) {
            continue;
        }
        if kind == 4 || kind == 5 {
            // Applied one at a time after the stacked update (fine_sensor_updates).
            continue;
        }
        let meas_width = if matches!(kind, 0 | 1 | 2) { 3 } else { obs_width };
        if m_total + meas_width > MAX_BATCH_MEAS {
            return Err("too many active attitude measurements for batched UKF stack buffer");
        }
        let mut coarse_sun_noise = None;

        if kind == 0 {
            let mount_q = normalize(mul(config.misalignment[i], config.orientation[i]));
            let mount = dcm(mount_q);
            let mut z_pts = [[0.0; 3]; SIGMA_COUNT];
            let mut z_mean = [0.0; 3];
            for k in 0..SIGMA_COUNT {
                let rot_w = mul3v(mount, w_pts[k]);
                z_pts[k] = [
                    rot_w[0] + config.bias[i][0],
                    rot_w[1] + config.bias[i][1],
                    rot_w[2] + config.bias[i][2],
                ];
                z_mean[0] += w_m[k] * z_pts[k][0];
                z_mean[1] += w_m[k] * z_pts[k][1];
                z_mean[2] += w_m[k] * z_pts[k][2];
            }
            for a in 0..3 {
                for k in 0..SIGMA_COUNT {
                    dz_t[m_total + a][k] = z_pts[k][a] - z_mean[a];
                }
                res_all[m_total + a] = observed[a] - z_mean[a];
            }
        } else if kind == 2 {
            let mount_q = normalize(mul(config.misalignment[i], config.orientation[i]));
            let mut z_pts = [[0.0; 4]; SIGMA_COUNT];
            for k in 0..SIGMA_COUNT {
                z_pts[k] = normalize(mul(mount_q, q_pts[k]));
            }
            let z_mean = quaternion_mean(&z_pts, &w_m);
            let z_mean_conj = conjugate(z_mean);
            for k in 0..SIGMA_COUNT {
                let dz = quaternion_to_rotation_vector(mul(z_pts[k], z_mean_conj));
                dz_t[m_total][k] = dz[0];
                dz_t[m_total + 1][k] = dz[1];
                dz_t[m_total + 2][k] = dz[2];
            }
            let obs_q = normalize([observed[0], observed[1], observed[2], observed[3]]);
            let res = quaternion_to_rotation_vector(mul(obs_q, z_mean_conj));
            res_all[m_total] = res[0];
            res_all[m_total + 1] = res[1];
            res_all[m_total + 2] = res[2];
        } else {
            let mut z_pts = [[0.0; 3]; SIGMA_COUNT];
            let mut all_finite = true;
            for k in 0..SIGMA_COUNT {
                let (_, z_k) = latent_prediction(config, i, q_pts[k])?;
                if z_k[..meas_width].iter().any(|x| !x.is_finite()) {
                    all_finite = false;
                    break;
                }
                z_pts[k] = z_k;
            }
            if !all_finite {
                eprintln!(
                    "WARNING: batched UKF sensor {i} update skipped (predicted measurement is not finite)"
                );
                continue;
            }
            for a in 0..meas_width {
                let mut sum = 0.0;
                for k in 0..SIGMA_COUNT {
                    sum += w_m[k] * z_pts[k][a];
                }
                let z_mean_a = sum;
                for k in 0..SIGMA_COUNT {
                    dz_t[m_total + a][k] = z_pts[k][a] - z_mean_a;
                }
                res_all[m_total + a] = observed[a] - z_mean_a;
                if kind == 3 {
                    // Coarse Sun sensor: moments of the clipped reading.
                    // Far from the limits this changes nothing.
                    let variance: f64 = (0..SIGMA_COUNT)
                        .map(|k| w_c[k] * dz_t[m_total][k] * dz_t[m_total][k])
                        .sum();
                    let terms = coarse_sun_censoring(config, i, z_mean_a, variance, observed[0]);
                    for k in 0..SIGMA_COUNT {
                        dz_t[m_total][k] *= terms.slope;
                    }
                    res_all[m_total] = observed[0] - terms.expected;
                    coarse_sun_noise = Some(terms.noise);
                }
            }
        }

        let scalars_i = config.scalars.get(i).copied().unwrap_or([0.0; 3]);
        let mut r = sensor_noise_matrix(kind, meas_width, &config.noise_cholesky[i], scalars_i);
        if let Some(noise) = coarse_sun_noise {
            r[0][0] = noise;
        }
        for a in 0..meas_width {
            for b in 0..meas_width {
                p_zz[m_total + a][m_total + b] = r[a][b];
            }
        }
        blocks.push((i, m_total, meas_width));
        m_total += meas_width;
    }

    if m_total > 0 {
        for a in 0..m_total {
            for b in a..m_total {
                let mut sum = p_zz[a][b];
                for k in 0..SIGMA_COUNT {
                    sum += w_c[k] * dz_t[a][k] * dz_t[b][k];
                }
                let avg = if a == b {
                    sum
                } else {
                    let mut sum_ba = p_zz[b][a];
                    for k in 0..SIGMA_COUNT {
                        sum_ba += w_c[k] * dz_t[b][k] * dz_t[a][k];
                    }
                    0.5 * (sum + sum_ba)
                };
                p_zz[a][b] = avg;
                p_zz[b][a] = avg;
            }
        }

        let mut p_xz = [[0.0; MAX_BATCH_MEAS]; 6];
        for a in 0..6 {
            for b in 0..m_total {
                let mut sum = 0.0;
                for k in 0..SIGMA_COUNT {
                    sum += w_c[k] * dx_pts[k][a] * dz_t[b][k];
                }
                p_xz[a][b] = sum;
            }
        }

        // Solve P_zz [K^T | y] = [P_xz^T | res] rather than forming inv(P_zz);
        // the last column gives the NIS res^T y.
        let stack = |p_zz: &[[f64; MAX_BATCH_MEAS]],
                     p_xz: &[[f64; MAX_BATCH_MEAS]; 6],
                     res_all: &[f64; MAX_BATCH_MEAS],
                     m_total: usize| {
            let mut a_zz = vec![0.0; m_total * m_total];
            let mut rhs = vec![0.0; m_total * 7];
            for a in 0..m_total {
                for b in 0..m_total {
                    a_zz[a * m_total + b] = p_zz[a][b];
                }
                for b in 0..6 {
                    rhs[a * 7 + b] = p_xz[b][a];
                }
                rhs[a * 7 + 6] = res_all[a];
            }
            (a_zz, rhs)
        };
        let (a_zz, mut rhs) = stack(&p_zz, &p_xz, &res_all, m_total);
        if innovation_solve(&a_zz, m_total, &mut rhs, 7).is_none() {
            // Drop only the offending sensors: keep each block, in sensor order, while the
            // kept rows still pass the shared singular test.
            let mut rows: Vec<usize> = Vec::new();
            for &(sensor, start, width) in &blocks {
                let mut trial = rows.clone();
                trial.extend(start..start + width);
                let n = trial.len();
                let sub: Vec<f64> = (0..n * n).map(|k| p_zz[trial[k / n]][trial[k % n]]).collect();
                let mut zero = vec![0.0; n];
                if innovation_solve(&sub, n, &mut zero, 1).is_some() {
                    rows = trial;
                } else {
                    eprintln!(
                        "WARNING: batched UKF sensor {sensor} update skipped (innovation covariance is singular)"
                    );
                }
            }
            if rows.is_empty() {
                return Ok((q, w, p));
            }
            let kept_zz: Vec<[f64; MAX_BATCH_MEAS]> = rows
                .iter()
                .map(|&a| std::array::from_fn(|b| if b < rows.len() { p_zz[a][rows[b]] } else { 0.0 }))
                .collect();
            for (a, row) in kept_zz.into_iter().enumerate() {
                p_zz[a] = row;
            }
            let kept_xz: [[f64; MAX_BATCH_MEAS]; 6] = std::array::from_fn(|a| {
                std::array::from_fn(|b| if b < rows.len() { p_xz[a][rows[b]] } else { 0.0 })
            });
            p_xz = kept_xz;
            let kept_res: [f64; MAX_BATCH_MEAS] =
                std::array::from_fn(|b| if b < rows.len() { res_all[rows[b]] } else { 0.0 });
            res_all = kept_res;
            m_total = rows.len();
            let (a_zz, kept_rhs) = stack(&p_zz, &p_xz, &res_all, m_total);
            rhs = kept_rhs;
            if innovation_solve(&a_zz, m_total, &mut rhs, 7).is_none() {
                return Ok((q, w, p));
            }
        }
        let mut gain = [[0.0; MAX_BATCH_MEAS]; 6];
        for a in 0..6 {
            for b in 0..m_total {
                gain[a][b] = rhs[b * 7 + a];
            }
        }

        let mut delta = [0.0; 6];
        for a in 0..6 {
            let mut sum = 0.0;
            for b in 0..m_total {
                sum += gain[a][b] * res_all[b];
            }
            delta[a] = sum;
        }

        let p_prior = p;
        q = normalize(mul(rotation_to_q([delta[0], delta[1], delta[2]]), q));
        w = [w[0] + delta[3], w[1] + delta[4], w[2] + delta[5]];

        let mut gp = [[0.0; MAX_BATCH_MEAS]; 6];
        for a in 0..6 {
            for b in 0..m_total {
                let mut sum = 0.0;
                for k in 0..m_total {
                    sum += gain[a][k] * p_zz[k][b];
                }
                gp[a][b] = sum;
            }
        }
        let mut p_raw = [[0.0; 6]; 6];
        for a in 0..6 {
            for b in 0..6 {
                let mut sum = 0.0;
                for k in 0..m_total {
                    sum += gp[a][k] * gain[b][k];
                }
                p_raw[a][b] = p[a][b] - sum;
            }
        }

        let mut reset = identity6();
        let jl = so3_left_jacobian([delta[0], delta[1], delta[2]]);
        for i in 0..3 {
            for j in 0..3 {
                reset[i][j] = jl[i][j];
            }
        }
        p = sym6(matmul6(matmul6(reset, p_raw), transpose6(reset)));

        if let Some(out) = diagnostics.as_deref_mut() {
            let diag_w = m_total.min(3);
            for a in 0..3 {
                out[43 + a] = if a < diag_w { res_all[a] } else { f64::NAN };
                for b in 0..3 {
                    out[46 + a * 3 + b] = if a < diag_w && b < diag_w {
                        p_zz[a][b]
                    } else {
                        f64::NAN
                    };
                }
            }

            out[55] = (0..m_total).map(|a| res_all[a] * rhs[a * 7 + 6]).sum();

            let a_prior: Vec<f64> = p_prior.iter().flatten().copied().collect();
            let mut p_inv_delta = delta.to_vec();
            if innovation_solve(&a_prior, 6, &mut p_inv_delta, 1).is_some() {
                for a in 0..3 {
                    if a < diag_w {
                        let mut h_delta = 0.0;
                        for k in 0..6 {
                            h_delta += p_xz[k][a] * p_inv_delta[k];
                        }
                        out[57 + a] = res_all[a] - h_delta;
                    } else {
                        out[57 + a] = f64::NAN;
                    }
                }
            } else {
                eprintln!("WARNING: batched UKF prior covariance is singular; skipping post-residual diagnostic");
                for a in 0..3 {
                    out[57 + a] = f64::NAN;
                }
            }

            for a in 0..6 {
                for b in 0..3 {
                    out[60 + a * 3 + b] = if b < diag_w { gain[a][b] } else { f64::NAN };
                }
            }
        }
    }

    Ok((q, w, p))
}

/// Fine Sun and Earth sensors, one at a time in sensor order, after the stacked update of the
/// other sensors: sigma points are drawn again from the current estimate and carry no
/// field-of-view test (the finite reading is the gate). This is the update of the sequential
/// UKF. Diagnostics are those of the last sensor applied.
#[allow(clippy::too_many_arguments)]
fn fine_sensor_updates(
    mut q: [f64; 4],
    mut w: [f64; 3],
    mut p: Mat6,
    readings: &[f64],
    config: &SensorConfig,
    alpha: f64,
    beta: f64,
    kappa: f64,
    mut diagnostics: Option<&mut [f64; 96]>,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    for i in 0..config.code.len() {
        let kind = config.code[i];
        if !config.enabled[i] || !(kind == 4 || kind == 5) {
            continue;
        }
        let offset = config.offsets[i];
        let Some(observed) = readings.get(offset..offset + 2) else {
            continue;
        };
        if observed.iter().any(|x| !x.is_finite()) {
            continue;
        }

        let (q_pts, w_pts, w_m, w_c) = sigma_points(q, w, p, alpha, beta, kappa)?;
        let dx_pts = state_deviations(&q_pts, &w_pts, q, w);
        let mut z_pts = [[0.0; 3]; SIGMA_COUNT];
        let mut all_finite = true;
        for k in 0..SIGMA_COUNT {
            let (_, z_k) = direction_prediction_ungated(config, i, q_pts[k])?;
            if z_k[..2].iter().any(|x| !x.is_finite()) {
                all_finite = false;
                break;
            }
            z_pts[k] = z_k;
        }
        if !all_finite {
            eprintln!(
                "WARNING: batched UKF sensor {i} update skipped (predicted measurement is not finite)"
            );
            continue;
        }

        let mut dz_pts = [[0.0; 3]; SIGMA_COUNT];
        let mut residual = [0.0; 3];
        let scalars_i = config.scalars.get(i).copied().unwrap_or([0.0; 3]);
        let mut r = sensor_noise_matrix(kind, 2, &config.noise_cholesky[i], scalars_i);
        for a in 0..2 {
            let mut angles: [f64; SIGMA_COUNT] = std::array::from_fn(|k| z_pts[k][a]);
            let (mean, variance) = fine_deviations(&mut angles, &w_m);
            for k in 0..SIGMA_COUNT {
                dz_pts[k][a] = angles[k];
            }
            residual[a] = wrap_angle(observed[a] - mean);
            r[a][a] += variance;
        }

        // A known attitude gives a constant bearing even when the rate varies.
        if p[..3].iter().all(|row| row[..3] == [0.0; 3]) {
            dz_pts.fill([0.0; 3]);
        }
        let corr = match correct_unscented(q, w, p, &dx_pts, &dz_pts, &w_c, r, residual, 2) {
            Ok(corr) => corr,
            Err(msg) => {
                eprintln!("WARNING: batched UKF sensor {i} update skipped ({msg})");
                continue;
            }
        };
        if let Some(out) = diagnostics.as_deref_mut() {
            let (_, post_pred) = direction_prediction_ungated(config, i, corr.q)?;
            let mut post_res = [f64::NAN; 3];
            if post_pred[..2].iter().all(|x| x.is_finite()) {
                for a in 0..2 {
                    post_res[a] = wrap_angle(observed[a] - post_pred[a]);
                }
            }
            if let Err(msg) =
                record_measurement_diagnostics(out, 2, residual, corr.p_zz, post_res, corr.gain)
            {
                eprintln!("WARNING: batched UKF sensor {i} diagnostics skipped ({msg})");
            }
        }
        q = corr.q;
        w = corr.w;
        p = corr.p;
    }
    Ok((q, w, p))
}

#[allow(clippy::too_many_arguments)]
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
    mut diagnostics: Option<&mut [f64; 96]>,
    process: Process,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    let (q, w, p) = predict_and_stack(
        q_init,
        w_init,
        p_init,
        acceleration_psd,
        dt,
        readings,
        config,
        alpha,
        beta,
        kappa,
        diagnostics.as_deref_mut(),
        process,
    )?;
    fine_sensor_updates(q, w, p, readings, config, alpha, beta, kappa, diagnostics)
}

/// Predict and consume all valid attitude sensor readings from prepared sensor rows.
#[allow(clippy::too_many_arguments)]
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
        None,
        None,
    )
}

/// One subsystem tick, including the diagnostics of the batched correction.
/// Diagnostic layout matches the shared 96-element 6-state simulation result fields.
pub fn step_diagnostics(
    state: &mut AttitudeBatchedUKF,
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
    state: &mut AttitudeBatchedUKF,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    truth: &[f64],
    nees: bool,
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
        match cholesky6(p) {
            Ok(l) => {
                let mut z = [0.0; 6];
                for a in 0..6 {
                    let mut sum = error[a];
                    for b in 0..a {
                        sum -= l[a][b] * z[b];
                    }
                    z[a] = sum / l[a][a];
                }
                out[56] = z.iter().map(|x| x * x).sum();
            }
            Err(msg) => {
                eprintln!("WARNING: batched UKF NEES skipped ({msg})");
                out[56] = f64::NAN;
            }
        }
    }
    state.base.quaternion = q;
    state.base.rate = w;
    state.base.covariance = p;
    Ok(out)
}
