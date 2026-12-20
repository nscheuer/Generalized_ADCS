//! Shared magnetic and optical direction-sensor corrections for 6-state MEKF and 7-state EKF.

use crate::runtime_codes::{
    SENSOR_COARSE_SUN_SENSOR, SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_MAGNETOMETER,
};
use std::f64::consts::PI;

use super::attitude_mekf::SensorConfig;
use super::base::Mat3;
use super::censored_measurement::{
    censored_measurement_update, non_detection_moments, CensoredTerms,
};
pub(crate) use super::innovation::{innovation_nis, innovation_solve};
use math_native::{dot3, quat_to_mat3 as dcm, rotvec_to_quat as rotation_to_q, skew3 as skew};
use math_native::{mv3 as mul3v, qmul as mul, qnormalize_unchecked as normalize};

use super::saturation::Saturation;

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
    pub magnetic_nis: Option<f64>,
    pub(super) discarded: [bool; 3],
}

// Both estimator crates compile this module. Keep the full-hemisphere
// latent model when a low-level configuration leaves the angle unset.
fn outside_coarse_cone(cosine: f64, half_angle: f64) -> bool {
    half_angle > 0. && half_angle < 0.5 * PI && cosine < half_angle.cos()
}

pub(crate) struct MagneticProjection {
    pub basis: [[f64; 3]; 2],
    pub transform: [[f64; 3]; 2],
    pub noise: [[f64; 2]; 2],
    u: [f64; 3],
    variance: f64,
}

impl MagneticProjection {
    pub(crate) fn radial_nis(&self, residual: [f64; 3]) -> f64 {
        if self.variance > 0.0 {
            dot3(self.u, residual).powi(2) / self.variance
        } else {
            f64::NAN
        }
    }
}

/// For a fixed-bias magnetometer u^T H = 0. Condition transverse noise on
/// the measured radial noise before discarding that row (see innovation.py).
pub(crate) fn magnetic_projection(
    config: &SensorConfig,
    index: usize,
    expected: [f64; 3],
    observed: &[f64],
) -> Option<MagneticProjection> {
    let saturation = config.scalars.get(index)?[0];
    if config.code[index] != SENSOR_MAGNETOMETER
        || (0..3).any(|i| expected[i].abs() >= saturation || observed[i].abs() >= saturation)
    {
        return None;
    }
    let field = std::array::from_fn(|i| expected[i] - config.bias[index][i]);
    if !(dot3(field, field) > 0.0) {
        return None;
    }
    let u = unit3(field);
    let mut axis = [0.0; 3];
    axis[(0..3).min_by(|&i, &j| u[i].abs().total_cmp(&u[j].abs()))?] = 1.0;
    let tangent = unit3(mul3v(skew(u), axis));
    let basis = [tangent, mul3v(skew(u), tangent)];
    let factor = &config.noise_cholesky[index];
    let project = |v: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|j| (0..3).map(|k| v[k] * factor[k][j]).sum())
    };
    let radial = project(u);
    let variance = dot3(radial, radial);
    let mut transform = basis;
    if variance > 0.0 {
        for row in &mut transform {
            let regression = dot3(project(*row), radial) / variance;
            for j in 0..3 {
                row[j] -= regression * u[j];
            }
        }
    }
    let w = transform.map(project);
    let noise = std::array::from_fn(|i| std::array::from_fn(|j| dot3(w[i], w[j])));
    Some(MagneticProjection { basis, transform, noise, u, variance })
}

/// Predict the measurement of direction sensor `index` (codes 1, 3, 4, 5) at attitude `q`.
///
/// Returns a 3-element array with valid entries in `0..width` (`width` = 3 for code 1,
/// 1 for code 3, 2 for codes 4 and 5). Unavailable fine sensors return `f64::NAN`.
pub fn direction_prediction(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
) -> Result<(usize, [f64; 3]), &'static str> {
    predict_direction(config, index, q, true, true, &[])
}

/// `direction_prediction` with the coarse Sun sensor (code 3) left before its
/// cosine cut-off and output clip: `sensitivity * cos(incidence) + bias`,
/// negative when the Sun is behind the sensor.
pub fn latent_prediction(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
) -> Result<(usize, [f64; 3]), &'static str> {
    predict_direction(
        config,
        index,
        q,
        config.code[index] == SENSOR_MAGNETOMETER,
        true,
        &[],
    )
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
    predict_direction(config, index, q, true, false, &[])
}

/// Evaluate a sigma point with its own estimated sensor bias. An empty
/// override leaves the configured bias intact. Never copy the sensor table.
pub(crate) fn direction_prediction_ungated_with_bias(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
    bias_override: &[f64],
) -> Result<(usize, [f64; 3]), &'static str> {
    predict_direction(config, index, q, true, false, bias_override)
}

/// [`direction_prediction_ungated`] with the coarse Sun sensor left unclipped, as in
/// [`latent_prediction`]. The sequential UKF and SRUKF use this for sigma points.
pub fn latent_prediction_ungated(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
) -> Result<(usize, [f64; 3]), &'static str> {
    predict_direction(
        config,
        index,
        q,
        config.code[index] == SENSOR_MAGNETOMETER,
        false,
        &[],
    )
}

/// Pre-limit magnetic field, including the bias of this sigma point or estimate.
/// The public latent prediction retains its existing coarse-Sun-only semantics.
pub(super) fn raw_magnetic_prediction(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
    bias: &[f64],
) -> Result<(usize, [f64; 3]), &'static str> {
    predict_direction(config, index, q, false, false, bias)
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

/// Radius, on the unit sphere, of the disc around each projection pole of a
/// fine Sun or Earth angle inside which a sigma point's angle is treated as
/// undefined. See `fine_pole_weights` and the estimator guide.
pub(crate) const FINE_POLE_RADIUS: f64 = 0.1;

/// Weight of each fine-sensor angle of a sigma point near a projection pole.
///
/// `atan2(x, z)` is undefined where x and z both vanish, and `atan2(y, z)`
/// where y and z do. With `r = hypot(x, z)` or `hypot(y, z)` of the unit
/// target direction in sensor axes the weight is the smoothstep
/// `t^2 (3 - 2 t)` of `t = min(1, r / FINE_POLE_RADIUS)`: zero at the pole
/// and one outside the disc.
pub(crate) fn fine_pole_weights(config: &SensorConfig, index: usize, q: [f64; 4]) -> [f64; 2] {
    let mount_q = normalize(mul(config.misalignment[index], config.orientation[index]));
    let reference = config.reference.get(index).copied().unwrap_or([0.0; 3]);
    let s = mul3v(dcm(mount_q), mul3v(dcm(normalize(q)), reference));
    let norm = dot3(s, s).sqrt();
    if !(norm > 0.0) {
        return [1.0, 1.0];
    }
    std::array::from_fn(|a| {
        let t = ((s[a] / norm).hypot(s[2] / norm) / FINE_POLE_RADIUS).min(1.0);
        t * t * (3.0 - 2.0 * t)
    })
}

/// Whether a missing reading from sensor `index` can only mean "target out of
/// view": an enabled fine Sun or fine Earth sensor with a finite, non-zero
/// target reference and both half-angles in (0, 90) degrees. The Sun sensor
/// also needs `sun_lit`: the caller states that the Sun is not eclipsed, the
/// condition under which the Sun sensors are sampled. The Earth sensor has no
/// such condition: it is silent only when the Earth is out of view.
pub fn non_detection_valid(config: &SensorConfig, index: usize, sun_lit: bool) -> bool {
    let kind = config.code[index];
    if (kind != SENSOR_FINE_SUN_SENSOR && kind != SENSOR_FINE_EARTH_SENSOR)
        || !config.enabled[index]
    {
        return false;
    }
    if kind == SENSOR_FINE_SUN_SENSOR && !sun_lit {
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

fn predict_direction(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
    clipped: bool,
    fov_gate: bool,
    bias_override: &[f64],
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
    let mut bias = config.bias[index];
    let width = bias_override.len().min(bias.len());
    bias[..width].copy_from_slice(&bias_override[..width]);
    let scalars = config
        .scalars
        .get(index)
        .copied()
        .unwrap_or([0.0, 0.0, 0.0]);

    match code {
        SENSOR_MAGNETOMETER => {
            if !clipped {
                return Ok((3, std::array::from_fn(|a| direction[a] + bias[a])));
            }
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
        SENSOR_COARSE_SUN_SENSOR => {
            let sat = scalars[0];
            let sensitivity = scalars[1];
            let normal = config
                .normal
                .get(index)
                .copied()
                .unwrap_or([0.0, 0.0, 1.0]);
            // The cosine law needs the Sun direction, not the vector in metres.
            let half_angle = config.fov.get(index).map_or(0., |v| v[0]);
            let cosine = dot3(normal, unit3(direction));
            let projection = if outside_coarse_cone(cosine, half_angle) {
                0.
            } else {
                cosine
            };
            if !clipped {
                let val = sensitivity * projection + bias[0];
                return Ok((1, [val, 0.0, 0.0]));
            }
            let val = (sensitivity * projection.max(0.0) + bias[0])
                .max(0.0)
                .min(sat);
            Ok((1, [val, 0.0, 0.0]))
        }
        SENSOR_FINE_SUN_SENSOR | SENSOR_FINE_EARTH_SENSOR => {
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

/// Jacobian of the prediction of direction sensor `index` in the left attitude error.
///
/// The derivative of [`latent_prediction`] (`clipped` false) or
/// [`direction_prediction`] (`clipped` true) at `Exp(e) q` with respect to `e`
/// at zero, one row per reading (rows past the width are zero). `expected` is
/// that prediction at `q`: a row that a saturation or clip holds constant is
/// zero. With `full` the four columns are instead the raw quaternion
/// components, through the normalisation; otherwise the fourth is zero.
///
/// The reference turns into the sensor frame as `M R(q) v`, which moves by
/// `-M [R(q) v x] e`. The magnetometer reads it directly; the coarse Sun
/// sensor reads `sensitivity * normal . M R(q) v / |v|` (the cosine law, held
/// at zero behind the sensor when clipped); the fine sensors read the two
/// `atan2` angles, whose gradients are `(z, 0, -x) / (x^2 + z^2)` and
/// `(0, z, -y) / (y^2 + z^2)`.
pub fn direction_attitude_jacobian(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
    expected: &[f64; 3],
    clipped: bool,
    full: bool,
) -> Result<(usize, [[f64; 4]; 3]), &'static str> {
    measurement_jacobian(
        config,
        index,
        q,
        expected,
        clipped || config.code[index] == SENSOR_MAGNETOMETER,
        full,
    )
}

pub(super) fn measurement_jacobian(
    config: &SensorConfig,
    index: usize,
    q: [f64; 4],
    expected: &[f64; 3],
    clipped: bool,
    full: bool,
) -> Result<(usize, [[f64; 4]; 3]), &'static str> {
    let reference = config
        .reference
        .get(index)
        .copied()
        .ok_or("magnetic and optical corrections require inertial references")?;
    let mount = dcm(normalize(mul(
        config.misalignment[index],
        config.orientation[index],
    )));
    let body = mul3v(dcm(normalize(q)), reference);
    let rotated = math_native::matmul3(mount, skew(body)).map(|row| row.map(|x| -x));
    let scalars = config
        .scalars
        .get(index)
        .copied()
        .unwrap_or([0.0, 0.0, 0.0]);
    let mut h = [[0.0; 3]; 3];
    let width = match config.code[index] {
        SENSOR_MAGNETOMETER => {
            for row in 0..3 {
                if !clipped || expected[row].abs() < scalars[0] {
                    h[row] = rotated[row];
                }
            }
            3
        }
        SENSOR_COARSE_SUN_SENSOR => {
            let normal = config.normal.get(index).copied().unwrap_or([0.0, 0.0, 1.0]);
            let norm = dot3(reference, reference).sqrt();
            let cosine = if norm > 0.0 {
                dot3(normal, mul3v(mount, body)) / norm
            } else {
                0.0
            };
            let half_angle = config.fov.get(index).map_or(0., |v| v[0]);
            if norm > 0.0
                && !outside_coarse_cone(cosine, half_angle)
                && (!clipped || (cosine > 0.0 && expected[0] > 0.0 && expected[0] < scalars[0]))
            {
                for col in 0..3 {
                    h[0][col] = scalars[1]
                        * (0..3).map(|k| normal[k] * rotated[k][col]).sum::<f64>()
                        / norm;
                }
            }
            1
        }
        SENSOR_FINE_SUN_SENSOR | SENSOR_FINE_EARTH_SENSOR => {
            let s = mul3v(mount, body);
            let xden = s[0] * s[0] + s[2] * s[2];
            let yden = s[1] * s[1] + s[2] * s[2];
            for col in 0..3 {
                h[0][col] = (s[2] * rotated[0][col] - s[0] * rotated[2][col]) / xden;
                h[1][col] = (s[2] * rotated[1][col] - s[1] * rotated[2][col]) / yden;
            }
            2
        }
        _ => return Err("unsupported direction sensor code"),
    };
    let mut result = [[0.0; 4]; 3];
    if full {
        let lift = math_native::quaternion_error_jacobian(q);
        for row in 0..width {
            for col in 0..4 {
                result[row][col] = (0..3).map(|k| h[row][k] * lift[k][col]).sum();
            }
        }
    } else {
        for row in 0..width {
            result[row][..3].copy_from_slice(&h[row]);
        }
    }
    Ok((width, result))
}

/// Derivative of the clipped prediction of direction sensor `index` in its bias.
///
/// The diagonal: reading `k` depends only on bias `k`. `expected` is the
/// clipped prediction with the bias estimate. The bias adds before the clamp,
/// so the derivative is one inside the limits and zero where the clamp holds
/// the reading: a magnetometer axis with `|expected| >= saturation`, a coarse
/// Sun reading at zero or at saturation (behind the sensor the reading is the
/// bias, clamped). The fine sensors add their bias without a clamp.
pub fn direction_bias_jacobian(
    config: &SensorConfig,
    index: usize,
    expected: &[f64; 3],
) -> Result<(usize, [f64; 3]), &'static str> {
    let saturation = config.scalars.get(index).map_or(0.0, |s| s[0]);
    match config.code.get(index) {
        Some(1) => Ok((
            3,
            expected.map(|x| if x.abs() < saturation { 1.0 } else { 0.0 }),
        )),
        Some(3) => {
            let inside = expected[0] > 0.0 && expected[0] < saturation;
            Ok((1, [if inside { 1.0 } else { 0.0 }, 0.0, 0.0]))
        }
        Some(4 | 5) => Ok((2, [1.0, 1.0, 0.0])),
        _ => Err("unsupported direction sensor code"),
    }
}

/// Pivoted square root for nearly exact scalar directions, including zero pivots.
fn direction_factor<const N: usize>(mut p: [[f64; N]; N]) -> Result<[[f64; N]; N], &'static str> {
    let mut l = [[0.0; N]; N];
    let tol = 64.0 * f64::EPSILON * (0..N).map(|i| p[i][i].abs()).fold(0.0, f64::max);
    for k in 0..N {
        let mut pivot = 0;
        for i in 1..N {
            if p[i][i] > p[pivot][pivot] {
                pivot = i;
            }
        }
        let d = p[pivot][pivot];
        if d <= 0.0 {
            if p.iter().flatten().any(|x| x.abs() > tol) {
                return Err("direction covariance is indefinite");
            }
            break;
        }
        for i in 0..N {
            l[i][k] = p[i][pivot] / d.sqrt();
        }
        for i in 0..N {
            for j in 0..N {
                p[i][j] -= l[i][k] * l[j][k];
            }
            p[i][pivot] = 0.0;
        }
        p[pivot].fill(0.0);
    }
    Ok(l)
}

/// Apply a direction-sensor measurement update to a 6-state MEKF or 7-state EKF state.
///
/// Returns `Ok(None)` when the predicted measurement is unavailable (outside FOV) or when
/// its Jacobian is non-finite.
// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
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
    if code == SENSOR_MAGNETOMETER && observed.len() < 3 {
        return Err("sensor reading offset is out of range");
    }
    let mut saturation = Saturation::new(config, index, observed);
    // The coarse Sun sensor is always linearised before its clip.
    let (width, mut expected) = if saturation.latent_field {
        raw_magnetic_prediction(config, index, q, &[])?
    } else {
        latent_prediction(config, index, q)?
    };
    if expected[..width].iter().any(|x| !x.is_finite()) {
        // The estimate can put a target outside the FOV despite a real detection.
        if config.enabled.get(index) == Some(&true)
            && observed
                .get(..width)
                .is_some_and(|v| v.iter().all(|x| x.is_finite()))
        {
            config.report_skipped(
                index,
                "EKF/MEKF direction",
                "non-finite direction prediction",
            );
        }
        return Ok(None);
    }
    if observed.len() < width {
        return Err("sensor reading offset is out of range");
    }

    let mut h = [[0.0; N]; 3];
    let cols = if full { 4 } else { 3 };
    let (_, attitude) = measurement_jacobian(
        config,
        index,
        q,
        &expected,
        code == SENSOR_MAGNETOMETER && !saturation.latent_field,
        full,
    )?;
    for row in 0..width {
        for j in 0..cols {
            if !attitude[row][j].is_finite() {
                return Ok(None);
            }
            h[row][j] = attitude[row][j];
        }
    }

    let mut coarse_sun_noise = 0.0;
    if code == SENSOR_COARSE_SUN_SENSOR {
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
        if code == SENSOR_FINE_SUN_SENSOR || code == SENSOR_FINE_EARTH_SENSOR {
            r = (r + PI).rem_euclid(2.0 * PI) - PI;
        }
        residual[i] = r;
    }

    let mut r_mat = [[0.0; 3]; 3];
    if code == SENSOR_COARSE_SUN_SENSOR {
        r_mat[0][0] = coarse_sun_noise;
    } else {
        let chol = &config.noise_cholesky[index];
        for a in 0..width {
            for b in 0..width {
                r_mat[a][b] = (0..width).map(|k| chol[a][k] * chol[b][k]).sum();
            }
        }
    }

    if !saturation.linear(
        p.as_flattened(),
        h.as_flattened_mut(),
        &mut residual,
        r_mat.as_flattened_mut(),
    ) {
        return Ok(None);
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

    let mut gain = [[f64::NAN; 3]; N];
    let mut magnetic_nis = None;
    if let Some(proj) = magnetic_projection(config, index, expected, observed) {
        let mut hp = vec![0.0; 2 * N];
        let mut s2 = [[0.0; 3]; 3];
        for i in 0..2 {
            for k in 0..N {
                hp[i * N + k] = dot3(proj.basis[i], pht[k]);
            }
            for j in 0..2 {
                let mut v = proj.noise[i][j];
                for k in 0..N {
                    let h2 = (0..3).map(|a| proj.basis[j][a] * h[a][k]).sum::<f64>();
                    v += hp[i * N + k] * h2;
                }
                s2[i][j] = v;
            }
        }
        let s_flat = [s2[0][0], s2[0][1], s2[1][0], s2[1][1]];
        innovation_solve(&s_flat, 2, &mut hp, N).ok_or("innovation covariance is singular")?;
        for i in 0..N {
            for j in 0..3 {
                gain[i][j] = hp[i] * proj.transform[0][j] + hp[N + i] * proj.transform[1][j];
            }
        }
        let [a, b] = proj.transform.map(|row| dot3(row, residual));
        magnetic_nis = Some(
            innovation_nis(s2, 2, [a, b, 0.0]).unwrap_or(f64::NAN) + proj.radial_nis(residual),
        );
    } else {
        let s_flat: Vec<f64> = (0..width * width).map(|k| s[k / width][k % width]).collect();
        let mut hp: Vec<f64> = (0..width * N).map(|k| pht[k % N][k / N]).collect();
        innovation_solve(&s_flat, width, &mut hp, N).ok_or("innovation covariance is singular")?;
        for i in 0..N {
            for j in 0..width {
                gain[i][j] = hp[j * N + i];
            }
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
    // Apply A to a square root when R is below sqrt(eps) times
    // the projected attitude variance. This leaves the given R intact.
    let factored = code == SENSOR_COARSE_SUN_SENSOR
        && coarse_sun_noise
            < f64::EPSILON.sqrt()
                * h[0].iter().map(|x| x * x).sum::<f64>()
                * (0..cols).map(|i| p[i][i]).fold(0.0, f64::max);
    let prior = if factored { direction_factor(p)? } else { p };
    let mut ap = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..N {
            ap[i][j] = (0..N).map(|k| a_mat[i][k] * prior[k][j]).sum();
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
            let right = if factored { &ap[j] } else { &a_mat[j] };
            let ap_at: f64 = (0..N).map(|k| ap[i][k] * right[k]).sum();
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
        magnetic_nis,
        discarded: saturation.discarded(),
        width,
    }))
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

