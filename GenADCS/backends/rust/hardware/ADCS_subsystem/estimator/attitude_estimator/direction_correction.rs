//! Shared magnetic and optical direction-sensor corrections for 6-state MEKF and 7-state EKF.

use std::f64::consts::PI;

use super::attitude_mekf::SensorConfig;
use super::base::Mat3;
use super::censored_measurement::{
    censored_measurement_update, non_detection_moments, CensoredTerms,
};

/// Result of a single direction-sensor measurement update (width 1, 2, or 3).
#[derive(Clone, Debug)]
pub struct DirectionCorrection<const N: usize> {
    pub quaternion: [f64; 4],
    pub rate: [f64; 3],
    pub covariance: [[f64; N]; N],
    pub innovation: [f64; 3],
    pub innovation_covariance: Mat3,
    pub gain: [[f64; 3]; N],
    pub residual: [f64; 3],
    pub width: usize,
}

/// Predict the measurement of direction sensor `index` (codes 1, 3, 4, 5, 8) at attitude `q`.
///
/// Returns a 3-element array with valid entries in `0..width` (`width` = 3 for code 1,
/// 1 for codes 3 and 8, 2 for codes 4 and 5). Unavailable fine sensors return `f64::NAN`.
pub fn direction_prediction(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
) -> Result<(usize, [f64; 3]), &'static str> {
    predict_direction(config, index, q, true, true)
}

/// `direction_prediction` with the coarse Sun sensor (code 3) left before its
/// cosine cut-off and output clip: `sensitivity * cos(incidence) + bias`,
/// negative when the Sun is behind the sensor.
pub fn latent_prediction(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
) -> Result<(usize, [f64; 3]), &'static str> {
    predict_direction(config, index, q, false, true)
}

/// Same as [`direction_prediction`], but fine sensors (codes 4 and 5) return their two angles
/// for any attitude, without the field-of-view test.
///
/// The sequential UKF and SRUKF use this for sigma points: a sigma point is a hypothesis about
/// the attitude, not a statement that the sensor saw the target. They gate on the reading.
pub fn direction_prediction_ungated(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
) -> Result<(usize, [f64; 3]), &'static str> {
    predict_direction(config, index, q, true, false)
}

/// [`direction_prediction_ungated`] with the coarse Sun sensor left unclipped, as in
/// [`latent_prediction`]. The sequential UKF and SRUKF use this for sigma points.
pub fn latent_prediction_ungated(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
) -> Result<(usize, [f64; 3]), &'static str> {
    predict_direction(config, index, q, false, false)
}

/// Clipped-reading terms for coarse Sun sensor `index`, whose unclipped
/// prediction has this `mean` and `variance` under the state uncertainty.
/// The sensor holds the bias below the cosine cut-off, adds its noise, and
/// clips the result to `[0, saturation]`. The unclipped value lies within
/// `bias +/- sensitivity`; the update uses that range to stay stable when the
/// prior is wide (about 1 rad).
pub fn coarse_sun_censoring(
    config: &SensorConfig,
    index: usize,
    mean: f64,
    variance: f64,
    reading: f64,
) -> CensoredTerms {
    let [saturation, sensitivity, noise_std] =
        config.scalars.get(index).copied().unwrap_or([0.0; 3]);
    let bias = config.bias[index][0];
    let reach = sensitivity.abs();
    censored_measurement_update(
        reading,
        mean,
        variance,
        noise_std * noise_std,
        bias,
        0.0,
        saturation,
        bias - reach,
        bias + reach,
    )
}

/// Angle by which the target of fine sensor `index` is outside its field of view.
///
/// A fine Sun or fine Earth sensor reads while `|atan2(x, z)|` and
/// `|atan2(y, z)|` of the target direction in the sensor frame are within its
/// two half-angles: a rectangular pyramid bounded by four planes through the
/// sensor. This is the largest of the angles from those planes to the target,
/// positive outside: the sensor reads exactly while it is not positive. It
/// changes one for one with a rotation towards the nearest side and, unlike
/// the two `atan2` angles, has no jump behind the sensor.
pub fn outside_fov_angle(config: &SensorConfig, index: usize, q: [f64; 4]) -> f64 {
    let mount_q = normalize(mul(config.misalignment[index], config.orientation[index]));
    let reference = config.reference.get(index).copied().unwrap_or([0.0; 3]);
    let s = unit3(mul3v(dcm(mount_q), mul3v(dcm(normalize(q)), reference)));
    let fov = config.fov.get(index).copied().unwrap_or([0.0, 0.0]);
    let side_x = s[0].abs() * fov[0].cos() - s[2] * fov[0].sin();
    let side_y = s[1].abs() * fov[1].cos() - s[2] * fov[1].sin();
    side_x.max(side_y).clamp(-1.0, 1.0).asin()
}

/// Whether a missing reading from sensor `index` can only mean "target out of
/// view": an enabled fine Sun or fine Earth sensor with a finite, non-zero
/// target reference and both half-angles in (0, 90) degrees. The Sun sensor
/// also needs `sun_lit`: the caller states that the Sun is not eclipsed, the
/// condition under which the Sun sensors are sampled. The Earth sensor has no
/// such condition: it is silent only when the Earth is out of view.
pub fn non_detection_valid(config: &SensorConfig, index: usize, sun_lit: bool) -> bool {
    let kind = config.code[index];
    if (kind != 4 && kind != 5) || !config.enabled[index] {
        return false;
    }
    if kind == 4 && !sun_lit {
        return false;
    }
    let Some(reference) = config.reference.get(index) else {
        return false;
    };
    if !reference.iter().all(|x| x.is_finite()) || !(dot3(*reference, *reference) > 0.0) {
        return false;
    }
    let fov = config.fov.get(index).copied().unwrap_or([0.0, 0.0]);
    fov.iter().all(|&half| half > 0.0 && half < 0.5 * PI)
}

/// Unscented terms for a silent fine sensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonDetectionTerms {
    /// Change of the mean of the angle, over its variance.
    pub shift: f64,
    /// Change of its variance, over its variance squared.
    pub spread: f64,
}

/// Unscented terms for a silent fine sensor: a negative-information
/// (non-detection) update. `outside_fov_angle` is treated as a scalar
/// measurement known only to be positive. On entry `dz_pts` holds that angle
/// at each sigma point; on return its deviations, with variance
/// `v = sum(w_c * dz_pts^2)`. `non_detection_moments` gives the mean and
/// variance after the silence (the moments of the truncated normal
/// distribution: the fully censored case of the Tobit Kalman filter, Allik et
/// al., IEEE Trans. Control Systems Technology 24(1), 2016). With `p_xz` the
/// cross-covariance with the state, the state moves by `p_xz * shift` and its
/// covariance changes by `p_xz * p_xz^T * spread`. Both are zero when the
/// filter already has the target out of view.
pub fn non_detection_sigma_terms(dz_pts: &mut [f64], w_m: &[f64], w_c: &[f64]) -> NonDetectionTerms {
    let mean: f64 = dz_pts.iter().zip(w_m).map(|(z, w)| w * z).sum();
    for z in dz_pts.iter_mut() {
        *z -= mean;
    }
    let variance: f64 = dz_pts.iter().zip(w_c).map(|(z, w)| w * z * z).sum();
    if !(variance > 0.0) {
        return NonDetectionTerms {
            shift: 0.0,
            spread: 0.0,
        };
    }
    let after = non_detection_moments(mean, variance, 0.0);
    NonDetectionTerms {
        shift: (after.expected - mean) / variance,
        spread: (after.variance - variance) / (variance * variance),
    }
}

/// Left attitude-error derivative k (s x a). Select the gain at the prior
/// before adding bias. Differencing across the boundary would mix both gains.
pub(super) fn sun_pair_slope(config: &SensorConfig, index: usize, q: [f64; 4]) -> [f64; 3] {
    let mount = dcm(normalize(mul(config.misalignment[index], config.orientation[index])));
    let normal = config.normal.get(index).copied().unwrap_or([0., 0., 1.]);
    let axis = std::array::from_fn(|j| (0..3).map(|i| mount[i][j] * normal[i]).sum());
    let body = mul3v(dcm(normalize(q)), config.reference[index]);
    let [negative, positive, _] = config.scalars.get(index).copied().unwrap_or([0.; 3]);
    // Use the same evaluation order as predict_direction at grazing incidence.
    let projection = dot3(normal, unit3(mul3v(mount, body)));
    let gain = if projection > 0. { positive } else { negative };
    mul3v(skew(unit3(body)), axis).map(|v| v * gain)
}

fn predict_direction(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
    clipped: bool,
    fov_gate: bool,
) -> Result<(usize, [f64; 3]), &'static str> {
    let code = config.code[index];
    let reference = config
        .reference
        .get(index)
        .copied()
        .ok_or("magnetic and optical corrections require inertial references")?;
    if !reference.iter().all(|x| x.is_finite()) {
        return Err("magnetic and optical corrections require finite inertial references");
    }

    let q_norm = normalize(q);
    let mount_q = normalize(mul(config.misalignment[index], config.orientation[index]));
    let direction = mul3v(dcm(mount_q), mul3v(dcm(q_norm), reference));
    let bias = config.bias[index];
    let scalars = config
        .scalars
        .get(index)
        .copied()
        .unwrap_or([0.0, 0.0, 0.0]);

    match code {
        1 => {
            let sat = scalars[0];
            Ok((
                3,
                [
                    (direction[0] + bias[0]).max(-sat).min(sat),
                    (direction[1] + bias[1]).max(-sat).min(sat),
                    (direction[2] + bias[2]).max(-sat).min(sat),
                ],
            ))
        }
        3 => {
            let sat = scalars[0];
            let sensitivity = scalars[1];
            let normal = config
                .normal
                .get(index)
                .copied()
                .unwrap_or([0.0, 0.0, 1.0]);
            // The cosine law needs the Sun direction, not the vector in metres.
            if !clipped {
                let val = sensitivity * dot3(normal, unit3(direction)) + bias[0];
                return Ok((1, [val, 0.0, 0.0]));
            }
            let val = (sensitivity * dot3(normal, unit3(direction)).max(0.0) + bias[0])
                .max(0.0)
                .min(sat);
            Ok((1, [val, 0.0, 0.0]))
        }
        8 => {
            // Coarse Sun sensor pair: the signed cosine with the lit
            // hemisphere's gain, never clipped. The first scalar holds the
            // negative-hemisphere gain (a pair has no saturation).
            let normal = config
                .normal
                .get(index)
                .copied()
                .unwrap_or([0.0, 0.0, 1.0]);
            let projection = dot3(normal, unit3(direction));
            let gain = if projection > 0.0 { scalars[1] } else { scalars[0] };
            Ok((1, [gain * projection + bias[0], 0.0, 0.0]))
        }
        4 | 5 => {
            let angle_x = direction[0].atan2(direction[2]);
            let angle_y = direction[1].atan2(direction[2]);
            let fov = config.fov.get(index).copied().unwrap_or([0.0, 0.0]);
            if fov_gate && (angle_x.abs() > fov[0] || angle_y.abs() > fov[1]) {
                return Ok((2, [f64::NAN, f64::NAN, 0.0]));
            }
            Ok((2, [angle_x + bias[0], angle_y + bias[1], 0.0]))
        }
        _ => Err("unsupported direction sensor code"),
    }
}

/// Apply a direction-sensor measurement update to a 6-state MEKF or 7-state EKF state.
///
/// Returns `Ok(None)` when the predicted measurement is unavailable (outside FOV) or when
/// the finite-difference Jacobian is non-finite.
pub fn correct_direction<const N: usize>(
    q: [f64; 4],
    w: [f64; 3],
    p: [[f64; N]; N],
    config: &SensorConfig,
    index: usize,
    observed: &[f64],
) -> Result<Option<DirectionCorrection<N>>, &'static str> {
    assert!(N == 6 || N == 7, "state dimension must be 6 or 7");
    let full = N == 7;
    let code = config.code[index];
    // The coarse Sun sensor is linearised before its clip; see below.
    let (width, mut expected) = latent_prediction(config, index, q)?;
    if expected[..width].iter().any(|x| !x.is_finite()) {
        return Ok(None);
    }
    if observed.len() < width {
        return Err("sensor reading offset is out of range");
    }

    let mut h = [[0.0; N]; 3];
    if code == 8 {
        let slope = sun_pair_slope(config, index, q);
        if full {
            // dtheta = 2 vec(dq * conj(q)) for a unit quaternion.
            let row = mul([0., slope[0], slope[1], slope[2]], q).map(|x| 2. * x);
            h[0][..4].copy_from_slice(&row);
        } else {
            h[0][..3].copy_from_slice(&slope);
        }
    } else {
        let eps = 1e-7;
        let cols = if full { 4 } else { 3 };
        for j in 0..cols {
            let (qp, qm) = if full {
                let mut plus = q;
                let mut minus = q;
                plus[j] += eps;
                minus[j] -= eps;
                (normalize(plus), normalize(minus))
            } else {
                let mut d = [0.0; 3];
                d[j] = eps;
                let dq_p = rotation_to_q(d);
                let dq_m = rotation_to_q([-d[0], -d[1], -d[2]]);
                (normalize(mul(dq_p, q)), normalize(mul(dq_m, q)))
            };
            let (_, pred_p) = latent_prediction(config, index, qp)?;
            let (_, pred_m) = latent_prediction(config, index, qm)?;
            for row in 0..width {
                let deriv = (pred_p[row] - pred_m[row]) / (2.0 * eps);
                if !deriv.is_finite() {
                    return Ok(None);
                }
                h[row][j] = deriv;
            }
        }
    }

    let mut coarse_sun_noise = 0.0;
    if code == 3 {
        // A clipped reading is not a point on the cosine law: use the moments
        // of the clipped reading. Far from the limits this changes nothing.
        let variance: f64 = (0..N)
            .map(|a| h[0][a] * (0..N).map(|b| p[a][b] * h[0][b]).sum::<f64>())
            .sum();
        let terms = coarse_sun_censoring(config, index, expected[0], variance, observed[0]);
        expected[0] = terms.expected;
        for value in h[0].iter_mut() {
            *value *= terms.slope;
        }
        coarse_sun_noise = terms.noise;
    }

    let mut residual = [f64::NAN; 3];
    for i in 0..width {
        let mut r = observed[i] - expected[i];
        if code == 4 || code == 5 {
            r = (r + PI).rem_euclid(2.0 * PI) - PI;
        }
        residual[i] = r;
    }

    let mut r_mat = [[0.0; 3]; 3];
    if code == 3 {
        r_mat[0][0] = coarse_sun_noise;
    } else if code == 8 {
        // A pair reading is never clipped: plain noise variance.
        let noise_std = config.scalars.get(index).map(|s| s[2]).unwrap_or(0.0);
        r_mat[0][0] = noise_std * noise_std;
    } else {
        let chol = &config.noise_cholesky[index];
        for a in 0..width {
            for b in 0..width {
                r_mat[a][b] = (0..width).map(|k| chol[a][k] * chol[b][k]).sum();
            }
        }
    }

    // P * H^T (N x width)
    let mut pht = [[0.0; 3]; N];
    for i in 0..N {
        for j in 0..width {
            pht[i][j] = (0..N).map(|k| p[i][k] * h[j][k]).sum();
        }
    }

    // S = H * P * H^T + R (width x width)
    let mut s = [[f64::NAN; 3]; 3];
    for i in 0..width {
        for j in 0..width {
            s[i][j] = (0..N).map(|k| h[i][k] * pht[k][j]).sum::<f64>() + r_mat[i][j];
        }
    }

    let sinv = inverse_submatrix(s, width).ok_or("direction innovation covariance is singular")?;

    // Gain K = P * H^T * S^-1 (N x width)
    let mut gain = [[f64::NAN; 3]; N];
    for i in 0..N {
        for j in 0..width {
            gain[i][j] = (0..width).map(|k| pht[i][k] * sinv[k][j]).sum();
        }
    }

    let mut delta = [0.0; N];
    for i in 0..N {
        delta[i] = (0..width).map(|j| gain[i][j] * residual[j]).sum();
    }

    // A = I - K * H (N x N)
    let mut a_mat = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            let kh: f64 = (0..width).map(|k| gain[i][k] * h[k][j]).sum();
            a_mat[i][j] = (if i == j { 1.0 } else { 0.0 }) - kh;
        }
    }

    // Joseph form: P_next = A * P * A^T + K * R * K^T
    let mut ap = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            ap[i][j] = (0..N).map(|k| a_mat[i][k] * p[k][j]).sum();
        }
    }
    let mut kr = [[0.0; 3]; N];
    for i in 0..N {
        for j in 0..width {
            kr[i][j] = (0..width).map(|k| gain[i][k] * r_mat[k][j]).sum();
        }
    }
    let mut joseph = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            let ap_at: f64 = (0..N).map(|k| ap[i][k] * a_mat[j][k]).sum();
            let kr_kt: f64 = (0..width).map(|k| kr[i][k] * gain[j][k]).sum();
            joseph[i][j] = ap_at + kr_kt;
        }
    }

    let (q_next, w_next, reset) = if full {
        let mut qn = [
            q[0] + delta[0],
            q[1] + delta[1],
            q[2] + delta[2],
            q[3] + delta[3],
        ];
        let qn_norm = qn.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !qn.iter().all(|x| x.is_finite()) || qn_norm == 0.0 {
            return Err("EKF quaternion correction is invalid");
        }
        qn = qn.map(|x| x / qn_norm);
        let wn = [w[0] + delta[4], w[1] + delta[5], w[2] + delta[6]];
        let mut res = [[0.0; N]; N];
        for i in 0..N {
            res[i][i] = 1.0;
        }
        for i in 0..4 {
            for j in 0..4 {
                res[i][j] -= qn[i] * qn[j];
            }
        }
        (qn, wn, res)
    } else {
        let d = [delta[0], delta[1], delta[2]];
        let dq = rotation_to_q(d);
        let qn = normalize(mul(dq, q));
        let wn = [w[0] + delta[3], w[1] + delta[4], w[2] + delta[5]];
        let mut res = [[0.0; N]; N];
        for i in 0..N {
            res[i][i] = 1.0;
        }
        let sk = skew(d);
        for i in 0..3 {
            for j in 0..3 {
                res[i][j] += 0.5 * sk[i][j];
            }
        }
        (qn, wn, res)
    };

    // P_reset = reset * joseph * reset^T, symmetrized
    let mut rj = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            rj[i][j] = (0..N).map(|k| reset[i][k] * joseph[k][j]).sum();
        }
    }
    let mut p_next = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            p_next[i][j] = (0..N).map(|k| rj[i][k] * reset[j][k]).sum();
        }
    }
    let mut p_sym = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            p_sym[i][j] = 0.5 * (p_next[i][j] + p_next[j][i]);
        }
    }

    let mut post_residual = [f64::NAN; 3];
    for i in 0..width {
        let h_delta: f64 = (0..N).map(|j| h[i][j] * delta[j]).sum();
        post_residual[i] = residual[i] - h_delta;
    }

    Ok(Some(DirectionCorrection {
        quaternion: q_next,
        rate: w_next,
        covariance: p_sym,
        innovation: residual,
        innovation_covariance: s,
        gain,
        residual: post_residual,
        width,
    }))
}

pub(crate) fn inverse_submatrix(a: Mat3, width: usize) -> Option<Mat3> {
    let mut out = [[0.0; 3]; 3];
    match width {
        1 => {
            if a[0][0].abs() < 1e-60 || !a[0][0].is_finite() {
                return None;
            }
            out[0][0] = 1.0 / a[0][0];
            Some(out)
        }
        2 => {
            let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
            if det.abs() < 1e-60 || !det.is_finite() {
                return None;
            }
            out[0][0] = a[1][1] / det;
            out[0][1] = -a[0][1] / det;
            out[1][0] = -a[1][0] / det;
            out[1][1] = a[0][0] / det;
            Some(out)
        }
        3 => {
            let d = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
            if d.abs() < 1e-60 || !d.is_finite() {
                return None;
            }
            out = [
                [
                    (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / d,
                    (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / d,
                    (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / d,
                ],
                [
                    (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / d,
                    (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / d,
                    (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / d,
                ],
                [
                    (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / d,
                    (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / d,
                    (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d,
                ],
            ];
            Some(out)
        }
        _ => None,
    }
}

/// Solve `A X = B` for a symmetric `n x n` matrix `A` (row-major, overwritten)
/// by an LDL^T factorisation with symmetric pivoting on the largest remaining
/// diagonal, like the C++ backend's Eigen `ldlt()`. `B` is `n x cols`
/// (row-major) and is overwritten with `X`. Unlike an explicit inverse, this
/// stays accurate when `A` is ill-conditioned. Returns `None` when a pivot is
/// non-finite or below 1e-30 in magnitude.
pub(crate) fn ldlt_solve(a: &mut [f64], n: usize, b: &mut [f64], cols: usize) -> Option<()> {
    let mut swaps = vec![0usize; n];
    for k in 0..n {
        let mut piv = k;
        for i in (k + 1)..n {
            if a[i * n + i].abs() > a[piv * n + piv].abs() {
                piv = i;
            }
        }
        swaps[k] = piv;
        if piv != k {
            for j in 0..n {
                a.swap(k * n + j, piv * n + j);
            }
            for i in 0..n {
                a.swap(i * n + k, i * n + piv);
            }
            for c in 0..cols {
                b.swap(k * cols + c, piv * cols + c);
            }
        }
        let d = a[k * n + k];
        if !d.is_finite() || d.abs() < 1e-30 {
            return None;
        }
        for i in (k + 1)..n {
            for j in (k + 1)..=i {
                let v = a[i * n + j] - a[i * n + k] * a[j * n + k] / d;
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        for i in (k + 1)..n {
            a[i * n + k] /= d;
        }
    }
    for c in 0..cols {
        for k in 0..n {
            for i in (k + 1)..n {
                b[i * cols + c] -= a[i * n + k] * b[k * cols + c];
            }
        }
        for k in 0..n {
            b[k * cols + c] /= a[k * n + k];
        }
        for k in (0..n).rev() {
            for i in (k + 1)..n {
                b[k * cols + c] -= a[i * n + k] * b[i * cols + c];
            }
        }
    }
    for k in (0..n).rev() {
        if swaps[k] != k {
            for c in 0..cols {
                b.swap(k * cols + c, swaps[k] * cols + c);
            }
        }
    }
    Some(())
}

/// Normalized innovation squared `x^T A^-1 x` over the leading `width x width`
/// block of `A`, by an LDL^T solve.
pub(crate) fn innovation_nis(a: Mat3, width: usize, x: [f64; 3]) -> Option<f64> {
    let mut a_flat: Vec<f64> = (0..width * width)
        .map(|k| a[k / width][k % width])
        .collect();
    let mut y = x[..width].to_vec();
    ldlt_solve(&mut a_flat, width, &mut y, 1)?;
    Some((0..width).map(|i| x[i] * y[i]).sum())
}

fn normalize(q: [f64; 4]) -> [f64; 4] {
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    q.map(|x| x / n)
}

fn mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn rotation_to_q(v: [f64; 3]) -> [f64; 4] {
    let angle = dot3(v, v).sqrt();
    if angle < 1e-12 {
        return normalize([1.0 - angle * angle / 8.0, v[0] * 0.5, v[1] * 0.5, v[2] * 0.5]);
    }
    let scale = (angle * 0.5).sin() / angle;
    [
        (angle * 0.5).cos(),
        v[0] * scale,
        v[1] * scale,
        v[2] * scale,
    ]
}

fn dcm(q: [f64; 4]) -> Mat3 {
    let q = normalize(q);
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Unit vector along `v`; a zero vector is returned unchanged.
fn unit3(v: [f64; 3]) -> [f64; 3] {
    let n = dot3(v, v).sqrt();
    if n > 0.0 {
        v.map(|x| x / n)
    } else {
        v
    }
}

fn mul3v(a: Mat3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| a[i][j] * v[j]).sum())
}

fn skew(v: [f64; 3]) -> Mat3 {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}
