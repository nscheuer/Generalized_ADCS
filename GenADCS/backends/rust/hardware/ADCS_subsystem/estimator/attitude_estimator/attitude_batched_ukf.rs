//! Six-error-state batched unscented Kalman filter (UKF).
//!
//! Each tick has two parts. Gyroscopes, magnetometers, star trackers and coarse Sun sensors
//! with a finite reading are stacked into a single measurement update. If it is singular,
//! sensor order can affect which blocks survive. Each fine Sun or fine Earth reading is then
//! applied on its own, in sensor order, with sigma points drawn again from the estimate left
//! by the updates before it: the update of the sequential UKF. The two angles are far from
//! linear over a wide prior, and stacking them on the prior sigma points made the filter
//! overconfident.
//!
//! A fine sensor reading is fused whenever it is finite (the sensor saw the target); sigma
//! points are not tested against the field of view. A sensor with a finite reading that
//! cannot be used is skipped and counted (see `SensorConfig::report_skipped`). Diagnostics describe the last update
//! of the tick. For a stacked update NIS uses all accepted rows. The diagnostic vectors
//! show at most the first three components.

use super::attitude_mekf::SensorConfig;
use super::attitude_sequential_ukf::{
    correct_unscented, fine_deviations, identity6, matmul6, mul, mul3v, normalize,
    record_measurement_diagnostics, sensor_noise_matrix, sigma_points, state_deviations, sym6,
    transpose6, validate_ukf_params, wrap_angle, SIGMA_COUNT,
};
use super::direction_correction::raw_magnetic_prediction;

#[allow(unused_imports)]
pub use super::attitude_sequential_ukf::{predict, predict_dynamics, predict_with, quaternion_mean};
use super::process_model::Process;
use super::base::{AttitudeEstimator, Mat3, Mat6};
use super::direction_correction::{
    coarse_sun_censoring, direction_prediction_ungated, fine_pole_weights, innovation_solve,
    latent_prediction,
};

use super::innovation::innovation_solve_buffered;
use super::saturation::{mask_diagnostics, Saturation};
use math_native::{
    qconj as conjugate, quat_to_mat3 as dcm, quat_to_rotvec as quaternion_to_rotation_vector,
    rotvec_to_quat as rotation_to_q, so3_left_jacobian,
};

use crate::runtime_codes::{
    sensor_residual_width, sensor_width, SENSOR_AUTONOMOUS_STAR_TRACKER, SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GYROSCOPE,
};

pub const COVARIANCE_SIZE: usize = 6;

/// Scratch owned by one sampler. Each tick resets the active rows but retains capacity
/// for the largest stack seen so far. No estimate or calibration lives here.
#[derive(Default)]
pub struct BatchedWorkspace {
    dz_t: Vec<[f64; SIGMA_COUNT]>,
    res_all: Vec<f64>,
    blocks: Vec<NoiseBlock>,
    p_zz: Vec<f64>,
    p_zx: Vec<[f64; 6]>,
    rhs: Vec<f64>,
    gp: Vec<f64>,
    solve: Vec<f64>,
    // Used only if the full innovation covariance is singular.
    rows: Vec<usize>,
    sub: Vec<f64>,
}

struct NoiseBlock {
    sensor: usize,
    start: usize,
    width: usize,
    noise: Mat3,
    discarded: [bool; 3],
}

fn pack_rhs(p_zx: &[[f64; 6]], residual: &[f64], rhs: &mut Vec<f64>) {
    rhs.resize(residual.len() * 7, 0.0);
    for (i, row) in rhs.as_chunks_mut::<7>().0.iter_mut().enumerate() {
        row[..6].copy_from_slice(&p_zx[i]);
        row[6] = residual[i];
    }
}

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
// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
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
    diagnostics: Option<&mut [f64; 96]>,
    process: Process,
    workspace: &mut BatchedWorkspace,
) -> Result<([f64; 4], [f64; 3], Mat6), &'static str> {
    let (mut q, mut w, mut p) =
        predict_with(q_init, w_init, p_init, acceleration_psd, dt, alpha, beta, kappa, process)?;

    let (q_pts, w_pts, w_m, w_c) = sigma_points(q, w, p, alpha, beta, kappa)?;
    let mut dx_pts = state_deviations(&q_pts, &w_pts, q, w);
    // A deterministic attitude has zero cross-covariance even if q*q* rounds.
    if p[..3].iter().all(|row| row[..3] == [0.0; 3]) {
        for point in &mut dx_pts {
            point[..3].fill(0.0);
        }
    }

    let BatchedWorkspace {
        dz_t, res_all, blocks, p_zz, p_zx, rhs, gp, solve, rows, sub,
    } = workspace;
    dz_t.clear();
    res_all.clear();
    blocks.clear();
    let mut m_total = 0usize;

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
            continue;
        }
        if kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR {
            // Applied one at a time after the stacked update (fine_sensor_updates).
            continue;
        }
        let meas_width = sensor_residual_width(kind);
        dz_t.resize(m_total + meas_width, [0.0; SIGMA_COUNT]);
        res_all.resize(m_total + meas_width, 0.0);
        let mut saturation = Saturation::new(config, i, observed);
        let mut coarse_sun_noise = None;

        if kind == SENSOR_GYROSCOPE {
            let mount_q = normalize(mul(config.misalignment[i], config.orientation[i]));
            let mount = dcm(mount_q);
            // A fixed bias shifts only the mean. Rotate deviations directly.
            let central = mul3v(mount, w);
            for (k, dx) in dx_pts.iter().enumerate() {
                let dz = mul3v(mount, [dx[3], dx[4], dx[5]]);
                for a in 0..3 {
                    dz_t[m_total + a][k] = dz[a];
                }
            }
            for a in 0..3 {
                res_all[m_total + a] = observed[a] - (central[a] + config.bias[i][a]);
            }
        } else if kind == SENSOR_AUTONOMOUS_STAR_TRACKER {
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
                let (_, z_k) = if saturation.latent_field {
                    raw_magnetic_prediction(config, i, q_pts[k], &[])?
                } else {
                    latent_prediction(config, i, q_pts[k])?
                };
                if z_k[..meas_width].iter().any(|x| !x.is_finite()) {
                    all_finite = false;
                    break;
                }
                z_pts[k] = z_k;
            }
            if !all_finite {
                config.report_skipped(
                    i,
                    format_args!("batched UKF sensor {i}"),
                    "predicted measurement is not finite",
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
                if kind == SENSOR_COARSE_SUN_SENSOR {
                    // Coarse Sun sensor: moments of the clipped reading.
                    // Far from the limits this changes nothing.
                    let variance: f64 = (0..SIGMA_COUNT)
                        .map(|k| w_c[k] * dz_t[m_total][k] * dz_t[m_total][k])
                        .sum();
                    let terms = coarse_sun_censoring(config, i, z_mean_a, variance, observed[0]);
                    for value in &mut dz_t[m_total][..SIGMA_COUNT] {
                        *value *= terms.slope;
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
        if saturation.active {
            // Condition within this three-axis sensor before stacking the
            // effective measurement with the other sensors.
            let mut points: [[f64; 3]; SIGMA_COUNT] =
                std::array::from_fn(|k| std::array::from_fn(|a| dz_t[m_total + a][k]));
            if !saturation.unscented(
                &mut points,
                &w_c,
                &mut res_all[m_total..],
                r.as_flattened_mut(),
            ) {
                continue;
            }
            for a in 0..3 {
                if saturation.discarded()[a] {
                    dz_t[m_total + a].fill(0.0);
                }
            }
        }
        // Defer placing the noise blocks until we know the accepted row count.
        blocks.push(NoiseBlock {
            sensor: i,
            start: m_total,
            width: meas_width,
            noise: r,
            discarded: saturation.discarded(),
        });
        m_total += meas_width;
    }

    if m_total > 0 {
        // Store P_zz in the row-major layout used by innovation_solve.
        let size = m_total
            .checked_mul(m_total)
            .ok_or("batched UKF matrix too large")?;
        p_zz.clear();
        p_zz.try_reserve_exact(size)
            .map_err(|_| "cannot allocate batched UKF matrix")?;
        p_zz.resize(size, 0.0);
        for &NoiseBlock { start, width, ref noise, .. } in blocks.iter() {
            for a in 0..width {
                for b in 0..width {
                    p_zz[(start + a) * m_total + start + b] = noise[a][b];
                }
            }
        }
        for a in 0..m_total {
            for b in a..m_total {
                let mut sum = p_zz[a * m_total + b];
                for k in 0..SIGMA_COUNT {
                    sum += w_c[k] * dz_t[a][k] * dz_t[b][k];
                }
                let avg = if a == b {
                    sum
                } else {
                    let mut sum_ba = p_zz[b * m_total + a];
                    for k in 0..SIGMA_COUNT {
                        sum_ba += w_c[k] * dz_t[b][k] * dz_t[a][k];
                    }
                    0.5 * (sum + sum_ba)
                };
                p_zz[a * m_total + b] = avg;
                p_zz[b * m_total + a] = avg;
            }
        }

        p_zx.resize(m_total, [0.0; 6]);
        for a in 0..6 {
            for b in 0..m_total {
                let mut sum = 0.0;
                for k in 0..SIGMA_COUNT {
                    sum += w_c[k] * dx_pts[k][a] * dz_t[b][k];
                }
                p_zx[b][a] = sum;
            }
        }

        // Solve P_zz [K^T | y] = [P_xz^T | res] rather than forming inv(P_zz);
        // the last column gives the NIS res^T y.
        rows.clear();
        pack_rhs(p_zx, &res_all[..m_total], rhs);
        if innovation_solve_buffered(p_zz, m_total, rhs, 7, solve).is_none() {
            // Drop only the offending sensors: keep each block, in sensor order, while the
            // kept rows still pass the shared singular test.
            for &NoiseBlock { sensor, start, width, .. } in blocks.iter() {
                let previous = rows.len();
                rows.extend(start..start + width);
                let n = rows.len();
                sub.resize(n * n, 0.0);
                for (a, &i) in rows.iter().enumerate() {
                    for (b, &j) in rows.iter().enumerate() {
                        sub[a * n + b] = p_zz[i * m_total + j];
                    }
                }
                // Factor only. No right-hand side is needed to test the pivots.
                if innovation_solve_buffered(sub, n, &mut [], 0, solve).is_none() {
                    rows.truncate(previous);
                    config.report_skipped(
                        sensor,
                        format_args!("batched UKF sensor {sensor}"),
                        "innovation covariance is singular",
                    );
                }
            }
            if rows.is_empty() {
                return Ok((q, w, p));
            }
            // The kept indices increase, so every source is at or after
            // its destination. Compact in place in row-major order.
            for (a, &i) in rows.iter().enumerate() {
                res_all[a] = res_all[i];
                p_zx[a] = p_zx[i];
                for (b, &j) in rows.iter().enumerate() {
                    p_zz[a * rows.len() + b] = p_zz[i * m_total + j];
                }
            }
            m_total = rows.len();
            p_zz.truncate(m_total * m_total);
            pack_rhs(p_zx, &res_all[..m_total], rhs);
            if innovation_solve_buffered(p_zz, m_total, rhs, 7, solve).is_none() {
                return Ok((q, w, p));
            }
        }

        let gain = |a: usize, b: usize| rhs[b * 7 + a];
        let mut delta = [0.0; 6];
        for a in 0..6 {
            let mut sum = 0.0;
            for b in 0..m_total {
                sum += gain(a, b) * res_all[b];
            }
            delta[a] = sum;
        }

        let p_prior = p;
        q = normalize(mul(rotation_to_q([delta[0], delta[1], delta[2]]), q));
        w = [w[0] + delta[3], w[1] + delta[4], w[2] + delta[5]];

        let kept = |b: &NoiseBlock| rows.is_empty() || rows.binary_search(&b.start).is_ok();
        let p_raw = if blocks
            .iter()
            .any(|b| kept(b) && config.code[b.sensor] == SENSOR_GYROSCOPE)
        {
            // Correct sigma errors before forming the covariance and add
            // K R K^T blockwise. For a linear sensor this is Joseph form.
            let mut errors = dx_pts;
            let mut post = [[0.0; 6]; 6];
            let mut col = 0;
            for block in blocks.iter().filter(|b| kept(b)) {
                for a in 0..6 {
                    for j in 0..block.width {
                        let g = gain(a, col + j);
                        for t in 0..SIGMA_COUNT {
                            errors[t][a] -= g * dz_t[block.start + j][t];
                        }
                        for (k, &r) in block.noise[j][..block.width].iter().enumerate() {
                            let gr = g * r;
                            for (b, entry) in post[a].iter_mut().enumerate() {
                                *entry += gr * gain(b, col + k);
                            }
                        }
                    }
                }
                col += block.width;
            }
            for t in 0..SIGMA_COUNT {
                for a in 0..6 {
                    for b in 0..6 {
                        post[a][b] += w_c[t] * errors[t][a] * errors[t][b];
                    }
                }
            }
            post
        } else {
            gp.resize(m_total, 0.0);
            let mut p_raw = [[0.0; 6]; 6];
            for a in 0..6 {
                for b in 0..m_total {
                    let mut sum = 0.0;
                    for k in 0..m_total {
                        sum += gain(a, k) * p_zz[k * m_total + b];
                    }
                    gp[b] = sum;
                }
                for b in 0..6 {
                    let mut sum = 0.0;
                    for (k, &value) in gp.iter().enumerate() {
                        sum += value * gain(b, k);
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
        p = sym6(matmul6(matmul6(reset, p_raw), transpose6(reset)));

        if let Some(out) = diagnostics {
            let diag_w = m_total.min(3);
            for a in 0..3 {
                out[43 + a] = if a < diag_w { res_all[a] } else { f64::NAN };
                for b in 0..3 {
                    out[46 + a * 3 + b] = if a < diag_w && b < diag_w {
                        p_zz[a * m_total + b]
                    } else {
                        f64::NAN
                    };
                }
            }

            out[55] = (0..m_total).map(|a| res_all[a] * rhs[a * 7 + 6]).sum();

            let mut p_inv_delta = delta;
            if innovation_solve(p_prior.as_flattened(), 6, &mut p_inv_delta, 1).is_some() {
                for a in 0..3 {
                    if a < diag_w {
                        let mut h_delta = 0.0;
                        for k in 0..6 {
                            h_delta += p_zx[a][k] * p_inv_delta[k];
                        }
                        out[57 + a] = res_all[a] - h_delta;
                    } else {
                        out[57 + a] = f64::NAN;
                    }
                }
            } else {
                for a in 0..3 {
                    out[57 + a] = f64::NAN;
                }
            }

            for a in 0..6 {
                for b in 0..3 {
                    out[60 + a * 3 + b] = if b < diag_w { gain(a, b) } else { f64::NAN };
                }
            }
            let mut discarded = [false; 3];
            let mut col = 0;
            for block in blocks.iter().filter(|b| kept(b)) {
                let n = block.width.min(diag_w - col);
                discarded[col..col + n].copy_from_slice(&block.discarded[..n]);
                col += n;
                if col == diag_w {
                    break;
                }
            }
            mask_diagnostics(out, 43, discarded);
        }
    }

    Ok((q, w, p))
}

/// Fine Sun and Earth sensors, one at a time in sensor order, after the stacked update of the
/// other sensors: sigma points are drawn again from the current estimate and carry no
/// field-of-view test (the finite reading is the gate). This is the update of the sequential
/// UKF. Diagnostics are those of the last sensor applied.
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
        if !config.enabled[i]
            || !(kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR)
        {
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
            config.report_skipped(
                i,
                format_args!("batched UKF sensor {i}"),
                "predicted measurement is not finite",
            );
            continue;
        }

        let mut dz_pts = [[0.0; 3]; SIGMA_COUNT];
        let mut residual = [0.0; 3];
        let scalars_i = config.scalars.get(i).copied().unwrap_or([0.0; 3]);
        let mut r = sensor_noise_matrix(kind, 2, &config.noise_cholesky[i], scalars_i);
        let poles: [[f64; 2]; SIGMA_COUNT] =
            std::array::from_fn(|k| fine_pole_weights(config, i, q_pts[k]));
        for a in 0..2 {
            let mut angles: [f64; SIGMA_COUNT] = std::array::from_fn(|k| z_pts[k][a]);
            let pole: [f64; SIGMA_COUNT] = std::array::from_fn(|k| poles[k][a]);
            let (mean, variance) = fine_deviations(&mut angles, &w_m, &pole);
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
        let corr = match correct_unscented(q, w, p, &dx_pts, &dz_pts, &w_c, r, residual, 2, None) {
            Ok(corr) => corr,
            Err(msg) => {
                config.report_skipped(i, format_args!("batched UKF sensor {i}"), msg);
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
            record_measurement_diagnostics(out, 2, residual, corr.p_zz, post_res, corr.gain);
        }
        q = corr.q;
        w = corr.w;
        p = corr.p;
    }
    Ok((q, w, p))
}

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
    workspace: &mut BatchedWorkspace,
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
        workspace,
    )?;
    fine_sensor_updates(q, w, p, readings, config, alpha, beta, kappa, diagnostics)
}

/// Predict and consume all valid attitude sensor readings from prepared sensor rows.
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
        &mut BatchedWorkspace::default(),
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
    step_diagnostics_with_workspace(
        state, dt, readings, config, truth, nees, process, &mut BatchedWorkspace::default(),
    )
}

/// Same tick as [`step_diagnostics_process`], reusing storage between ticks.
pub fn step_diagnostics_with_workspace(
    state: &mut AttitudeBatchedUKF,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    truth: &[f64],
    nees: bool,
    process: Process,
    workspace: &mut BatchedWorkspace,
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
        workspace,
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
