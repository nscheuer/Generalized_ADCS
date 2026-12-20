//! Rust implementations of the shared sensor measurement and estimation kernels.
//! The body-to-sensor rotation applies orientation first, then misalignment.
//! See docs/source/CONVENTIONS.md.

use math_native::{mv3 as mul3v, qmul as mul, qnormalize_unchecked as normalize};
use math_native::{
    cross3 as cross, matmul3 as matmul, qconj as conj, quat_to_mat3 as dcm, skew3 as skew,
    transpose3 as transpose,
};

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];
pub type Vec2 = [f64; 2];
pub type Mat2 = [[f64; 2]; 2];

/// A deterministic measurement, or one perturbed by an explicit standard-normal draw.
/// The draw width follows from the sensor. There is no implicit random stream here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MeasurementNoise<T> {
    Off,
    Draw(T),
}

impl<T> MeasurementNoise<T> {
    /// Select between the clean and noisy readings of the same sample.
    pub fn when(enabled: bool, draw: T) -> Self {
        if enabled {
            Self::Draw(draw)
        } else {
            Self::Off
        }
    }
}

/// Reject an n x n noise covariance with a non-finite entry or whose
/// transpose differs by more than roundoff.
pub fn require_symmetric(n: usize, at: impl Fn(usize, usize) -> f64) -> Result<(), &'static str> {
    let mut scale = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let value = at(i, j);
            if !value.is_finite() {
                return Err("noise covariance must be finite");
            }
            scale = scale.max(value.abs());
        }
    }
    for i in 0..n {
        for j in 0..i {
            if (at(i, j) - at(j, i)).abs() > 1e-12 * scale {
                return Err("noise covariance must be symmetric");
            }
        }
    }
    Ok(())
}

pub fn cholesky3(a: Mat3) -> Option<Mat3> {
    let mut l = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let mut v = a[i][j];
            for k in 0..j {
                v -= l[i][k] * l[j][k];
            }
            if i == j {
                if !(v > 0.0) {
                    return None;
                }
                l[i][j] = v.sqrt();
            } else {
                l[i][j] = v / l[j][j];
            }
        }
    }
    Some(l)
}

pub fn vector_measurement(
    v: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    bias: Vec3,
    l: Mat3,
    saturation: f64,
    with_bias: bool,
    noise: MeasurementNoise<Vec3>,
) -> Vec3 {
    let mut out = mul3v(mounting(orientation, misalignment), rotate(attitude, v));
    if with_bias {
        out = add3(out, bias);
    }
    if let MeasurementNoise::Draw(draw) = noise {
        out = add3(out, mul3v(l, draw));
    }
    out.map(|x| x.max(-saturation).min(saturation))
}

pub fn rate_measurement(
    rate: Vec3,
    orientation: [f64; 4],
    misalignment: [f64; 4],
    bias: Vec3,
    l: Mat3,
    saturation: f64,
    with_bias: bool,
    noise: MeasurementNoise<Vec3>,
) -> Vec3 {
    let mut out = mul3v(mounting(orientation, misalignment), rate);
    if with_bias {
        out = add3(out, bias)
    }
    if let MeasurementNoise::Draw(draw) = noise {
        out = add3(out, mul3v(l, draw))
    }
    out.map(|x| x.max(-saturation).min(saturation))
}

pub fn scalar_sun_measurement(
    sun: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    normal: Vec3,
    sensitivity: f64,
    bias: f64,
    noise_std: f64,
    saturation: f64,
    with_bias: bool,
    noise: MeasurementNoise<f64>,
) -> f64 {
    scalar_sun_measurement_with_earthshine(
        sun,
        attitude,
        orientation,
        misalignment,
        normal,
        sensitivity,
        bias,
        noise_std,
        saturation,
        with_bias,
        noise,
        0.,
    )
}
/// Coarse Sun reading with an additive earthshine term, added before bias,
/// noise and clamping (skipped when zero, so `scalar_sun_measurement` is
/// unchanged).
pub fn scalar_sun_measurement_with_earthshine(
    sun: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    normal: Vec3,
    sensitivity: f64,
    bias: f64,
    noise_std: f64,
    saturation: f64,
    with_bias: bool,
    noise: MeasurementNoise<f64>,
    earthshine: f64,
) -> f64 {
    scalar_sun_measurement_with_earthshine_in_cone(
        sun,
        attitude,
        orientation,
        misalignment,
        normal,
        sensitivity,
        bias,
        noise_std,
        saturation,
        with_bias,
        noise,
        earthshine,
        0.,
    )
}

pub fn scalar_sun_measurement_with_earthshine_in_cone(
    sun: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    normal: Vec3,
    sensitivity: f64,
    bias: f64,
    noise_std: f64,
    saturation: f64,
    with_bias: bool,
    noise: MeasurementNoise<f64>,
    earthshine: f64,
    half_angle: f64,
) -> f64 {
    let sun_norm = dot(sun, sun).sqrt();
    let projection = if sun_norm > 0. {
        let body = rotate(attitude, sun);
        let normal_body = mul3v(transpose(mounting(orientation, misalignment)), normal);
        (dot(normal_body, body) / sun_norm).max(0.)
    } else {
        0.
    };
    let mut out = if outside_coarse_cone(projection, half_angle) {
        0.
    } else {
        sensitivity * projection
    };
    if earthshine != 0. {
        out += earthshine
    }
    if with_bias {
        out += bias
    }
    if let MeasurementNoise::Draw(draw) = noise {
        out += noise_std * draw
    }
    out.max(0.).min(saturation)
}

pub fn fine_direction_measurement(
    direction: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    bias: Vec2,
    l: Mat2,
    with_bias: bool,
    noise: MeasurementNoise<Vec2>,
) -> Vec2 {
    let s = mul3v(
        mounting(orientation, misalignment),
        rotate(attitude, direction),
    );
    let mut out = [s[0].atan2(s[2]), s[1].atan2(s[2])];
    if with_bias {
        out = add2(out, bias)
    }
    if let MeasurementNoise::Draw(draw) = noise {
        out = add2(out, mul2v(l, draw));
    }
    out
}

pub fn gnss_measurement(
    position: [f64; 3],
    velocity: [f64; 3],
    bias: Vec<f64>,
    l: [[f64; 6]; 6],
    with_bias: bool,
    noise: MeasurementNoise<[f64; 6]>,
) -> Vec<f64> {
    let mut out = position.into_iter().chain(velocity).collect::<Vec<_>>();
    if with_bias {
        for (x, b) in out.iter_mut().zip(bias) {
            *x += b
        }
    }
    if let MeasurementNoise::Draw(draw) = noise {
        for i in 0..out.len() {
            for j in 0..=i {
                out[i] += l[i][j] * draw[j]
            }
        }
    }
    out
}

/// Sun inside the forward cone, or the boresight within `earth_limb_margin`
/// of Earth's apparent disk, makes the tracker unavailable. `earth` is the
/// spacecraft-to-Earth-center vector in metres.
pub fn star_tracker_available(
    earth: Option<Vec3>,
    sun: Option<Vec3>,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    fov_half_angle: f64,
    earth_limb_margin: f64,
) -> bool {
    const EARTH_RADIUS_M: f64 = crate::earth_constants::EARTH_EQUATORIAL_RADIUS_M;
    // Include roundoff at tangency in the exclusion.
    const LIMB_TOLERANCE_RAD: f64 = 1e-14;
    let angle = |v: Vec3| {
        let s = rotate_inertial_to_sensor(v, attitude, orientation, misalignment);
        s[0].hypot(s[1]).atan2(s[2])
    };
    if let Some(v) = earth {
        let r = dot(v, v).sqrt();
        if !r.is_finite() || r <= EARTH_RADIUS_M {
            return false;
        }
        if angle(v) <= (EARTH_RADIUS_M / r).asin() + earth_limb_margin + LIMB_TOLERANCE_RAD {
            return false;
        }
    }
    if let Some(v) = sun {
        if v != [0.0; 3] && angle(v) < fov_half_angle {
            return false;
        }
    }
    true
}

pub fn star_tracker_measurement(
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    l: Mat3,
    noise: MeasurementNoise<Vec3>,
) -> [f64; 4] {
    let mut q = normalize(mul(misalignment, mul(orientation, attitude)));
    if let MeasurementNoise::Draw(draw) = noise {
        let eta = mul3v(l, draw);
        let dq = normalize([1., 0.5 * eta[0], 0.5 * eta[1], 0.5 * eta[2]]);
        q = normalize(mul(dq, q));
    }
    q
}
pub fn small_rotation_noise_quaternion_from_cholesky(l: Mat3, draw: Vec3) -> [f64; 4] {
    let eta = mul3v(l, draw);
    normalize([1., 0.5 * eta[0], 0.5 * eta[1], 0.5 * eta[2]])
}
pub fn star_tracker_residual(measured: [f64; 4], estimated: [f64; 4]) -> Vec3 {
    let mut q = normalize(mul(measured, conj(estimated)));
    if q[0] < 0. {
        q = q.map(|x| -x)
    }
    [2. * q[1], 2. * q[2], 2. * q[3]]
}
pub fn star_tracker_mrp_jacobian(d: Vec3) -> Mat3 {
    let s = dot(d, d);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            4. / (1. + s).powi(2) * ((if i == j { 1. + s } else { 0. }) - 2. * d[i] * d[j])
        })
    })
}
pub fn star_tracker_information(cov: Mat3, orientation: [f64; 4], misalignment: [f64; 4]) -> Mat3 {
    let m = mounting(orientation, misalignment);
    information_from_covariance(cov, m)
}
pub fn magnetometer_information(
    field: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    noise: Mat3,
    field_cov: Mat3,
) -> Mat3 {
    let m = mounting(orientation, misalignment);
    let r = dcm(attitude);
    let f = mul3v(m, mul3v(r, field));
    let c = addm(
        noise,
        matmul(
            matmul(matmul(matmul(m, r), field_cov), transpose(r)),
            transpose(m),
        ),
    );
    let k = skew(f);
    information_from_covariance(c, matmul(k, m))
}
/// Attitude-free earthshine factor a (R/|r|)^2 max(r_hat . s_hat_earth, 0):
/// a Lambertian Earth seen as a point at the sub-satellite point (GenADCS
/// 0.2.2; full model in Bhanderi and Bak 2005, doi:10.2514/6.2005-6465).
/// `sun_from_earth` is the Sun from the Earth's centre, `position` the
/// satellite, both inertial.
pub fn earthshine_scale(
    sun_from_earth: Vec3,
    position: Vec3,
    albedo: f64,
    earth_radius: f64,
) -> f64 {
    let radius = dot(position, position).sqrt();
    let sun_norm = dot(sun_from_earth, sun_from_earth).sqrt();
    if albedo == 0. || radius <= 0. || sun_norm <= 0. {
        return 0.;
    }
    let elevation = (dot(position, sun_from_earth) / (radius * sun_norm)).max(0.);
    let ratio = earth_radius / radius;
    albedo * ratio * ratio * elevation
}
/// Earthshine reading of one photodiode: the factor times its cosine to nadir.
pub fn earthshine_measurement(
    sun_from_earth: Vec3,
    position: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    normal: Vec3,
    sensitivity: f64,
    albedo: f64,
    earth_radius: f64,
) -> f64 {
    earthshine_measurement_in_cone(
        sun_from_earth,
        position,
        attitude,
        orientation,
        misalignment,
        normal,
        sensitivity,
        albedo,
        earth_radius,
        0.,
    )
}

pub fn earthshine_measurement_in_cone(
    sun_from_earth: Vec3,
    position: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    normal: Vec3,
    sensitivity: f64,
    albedo: f64,
    earth_radius: f64,
    half_angle: f64,
) -> f64 {
    let factor = earthshine_scale(sun_from_earth, position, albedo, earth_radius);
    if factor == 0. {
        return 0.;
    }
    factor
        * scalar_sun_measurement_with_earthshine_in_cone(
            position.map(|x| -x),
            attitude,
            orientation,
            misalignment,
            normal,
            sensitivity,
            0.,
            0.,
            f64::INFINITY,
            false,
            MeasurementNoise::Off,
            0.,
            half_angle,
        )
}

// A zero angle is an unconfigured low-level slot. A full hemisphere
// retains the signed latent cosine in the censored prediction.
pub fn outside_coarse_cone(cosine: f64, half_angle: f64) -> bool {
    half_angle > 0. && half_angle < std::f64::consts::FRAC_PI_2 && cosine < half_angle.cos()
}

pub fn coarse_sun_available(
    sun: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    normal: Vec3,
    fov: f64,
    enabled: bool,
    visible: bool,
) -> bool {
    if !enabled || !visible {
        return false;
    }
    let sun_norm = dot(sun, sun).sqrt();
    if sun_norm <= 0. {
        return false;
    }
    let sb = rotate(attitude, sun);
    let nb = mul3v(transpose(mounting(orientation, misalignment)), normal);
    dot(nb, sb) >= sun_norm * fov.cos()
}
pub fn coarse_sun_information(
    sun: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    normal: Vec3,
    sensitivity: f64,
    variance: f64,
) -> Mat3 {
    let sun_norm = dot(sun, sun).sqrt();
    if sun_norm <= 0. {
        return [[0.; 3]; 3];
    }
    let inv = 1. / sun_norm;
    let sun_unit = [sun[0] * inv, sun[1] * inv, sun[2] * inv];
    let sb = rotate(attitude, sun_unit);
    let nb = mul3v(transpose(mounting(orientation, misalignment)), normal);
    let d = cross(nb, sb);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| sensitivity * sensitivity / variance * d[i] * d[j])
    })
}
pub fn fine_direction_available(
    direction: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    fov: [f64; 2],
    enabled: bool,
    visible: bool,
) -> bool {
    if !enabled || !visible {
        return false;
    }
    let s = mul3v(
        mounting(orientation, misalignment),
        rotate(attitude, direction),
    );
    s[0].atan2(s[2]).abs() <= fov[0] && s[1].atan2(s[2]).abs() <= fov[1]
}

/// One-sigma spread of the two predicted angles, to first order.
/// `attitude_covariance` is the 3x3 covariance of the body-frame rotation
/// vector error of `attitude` in rad^2.
pub fn fine_direction_angle_sigma(
    direction: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    attitude_covariance: Mat3,
) -> Vec2 {
    let mount = mounting(orientation, misalignment);
    let s = mul3v(mount, rotate(attitude, direction));
    let norm = dot(s, s).sqrt();
    if norm == 0. {
        return [f64::NAN; 2];
    }
    let s = s.map(|x| x / norm);
    // A body-frame rotation error e moves the sensor-frame direction by
    // s x (C e).
    let moved = matmul(skew(s), mount);
    let den = [s[0] * s[0] + s[2] * s[2], s[1] * s[1] + s[2] * s[2]];
    std::array::from_fn(|axis| {
        let row: Vec3 =
            std::array::from_fn(|j| (s[2] * moved[axis][j] - s[axis] * moved[2][j]) / den[axis]);
        dot(row, mul3v(attitude_covariance, row)).max(0.).sqrt()
    })
}

/// Whether the estimate puts the target inside the FOV by `margin_sigma`
/// sigma. When this is true and the sensor returns no reading, the silence
/// contradicts the estimate.
pub fn fine_direction_expected(
    direction: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    fov: [f64; 2],
    attitude_covariance: Mat3,
    margin_sigma: f64,
    enabled: bool,
    visible: bool,
) -> bool {
    if !enabled || !visible {
        return false;
    }
    let s = mul3v(
        mounting(orientation, misalignment),
        rotate(attitude, direction),
    );
    let sigma = fine_direction_angle_sigma(
        direction,
        attitude,
        orientation,
        misalignment,
        attitude_covariance,
    );
    s[0].atan2(s[2]).abs() + margin_sigma * sigma[0] <= fov[0]
        && s[1].atan2(s[2]).abs() + margin_sigma * sigma[1] <= fov[1]
}

/// Apply the scalar-first Hamilton rotation to v. For attitude q, v goes from GCRF to body.
pub fn rotate(q: [f64; 4], v: Vec3) -> Vec3 {
    mul3v(dcm(q), v)
}
pub fn skew_matrix(v: Vec3) -> Mat3 {
    [[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]]
}
pub fn attitude_vector_jacobian_quaternion(v: Vec3, delta: [f64; 4]) -> Mat3 {
    let q = normalize(delta);
    let r = rotate(q, v);
    let s = skew_matrix(r);
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let right = [
        [w + x * x / w, -z + y / w * x, y + x / w * z],
        [z + x / w * y, w + y * y / w, -x + z / w * y],
        [-y + x / w * z, x + y / w * z, w + z * z / w],
    ];
    matmul(s, right).map(|row| row.map(|x| -2. * x))
}
pub fn attitude_vector_jacobian_mrp(v: Vec3, d: Vec3) -> Mat3 {
    let square = dot(d, d);
    let den = 1. + square;
    let q = [
        (1. - square) / den,
        2. * d[0] / den,
        2. * d[1] / den,
        2. * d[2] / den,
    ];
    let r = rotate(q, v);
    let s = skew_matrix(r);
    let p = [
        [
            1. - square + 2. * d[0] * d[0],
            2. * (d[0] * d[1] - d[2]),
            2. * (d[0] * d[2] + d[1]),
        ],
        [
            2. * (d[1] * d[0] + d[2]),
            1. - square + 2. * d[1] * d[1],
            2. * (d[1] * d[2] - d[0]),
        ],
        [
            2. * (d[2] * d[0] - d[1]),
            2. * (d[2] * d[1] + d[0]),
            1. - square + 2. * d[2] * d[2],
        ],
    ];
    matmul(s, p).map(|row| row.map(|x| -4. * x / den.powi(2)))
}
pub fn attitude_vector_jacobian_angle(v: Vec3, d: Vec3) -> Mat3 {
    let t = dot(d, d).sqrt();
    let q = if t < 1e-14 {
        [1., 0., 0., 0.]
    } else {
        let h = (t / 2.).sin() / t;
        [(t / 2.).cos(), h * d[0], h * d[1], h * d[2]]
    };
    let s = skew_matrix(rotate(q, v));
    let cross = skew_matrix(d);
    let cross2 = matmul(cross, cross);
    let a = if t < 1e-5 {
        0.5 - t * t / 24.
    } else {
        (1. - t.cos()) / (t * t)
    };
    let b = if t < 1e-5 {
        1. / 6. - t * t / 120.
    } else {
        (t - t.sin()) / (t * t * t)
    };
    let j = std::array::from_fn(|i| {
        std::array::from_fn(|k| (if i == k { 1. } else { 0. }) + a * cross[i][k] + b * cross2[i][k])
    });
    matmul(s, j).map(|row| row.map(|x| -x))
}
pub fn mounting(o: [f64; 4], m: [f64; 4]) -> Mat3 {
    dcm(mul(m, o))
}
/// Mounting times a body-frame attitude Jacobian: the Jacobian of the mounted
/// reading `M R(delta) R(q) v` for a body-frame attitude error `delta`.
pub fn mounted_jacobian(orientation: [f64; 4], misalignment: [f64; 4], body_jacobian: Mat3) -> Mat3 {
    matmul(mounting(orientation, misalignment), body_jacobian)
}
pub fn rotate_inertial_to_sensor(
    v: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
) -> Vec3 {
    mul3v(mounting(orientation, misalignment), rotate(attitude, v))
}
pub fn rotate_body_to_sensor(v: Vec3, orientation: [f64; 4], misalignment: [f64; 4]) -> Vec3 {
    mul3v(mounting(orientation, misalignment), v)
}
fn add3(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + b[i])
}
fn add2(a: Vec2, b: Vec2) -> Vec2 {
    [a[0] + b[0], a[1] + b[1]]
}
fn mul2v(a: Mat2, v: Vec2) -> Vec2 {
    std::array::from_fn(|i| (0..2).map(|j| a[i][j] * v[j]).sum())
}
fn dot(a: Vec3, b: Vec3) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn addm(a: Mat3, b: Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}

/// Compute Hᵀ C⁻¹ H without forming a determinant or an inverse. The measurement
/// covariance includes the rotated field uncertainty for a magnetometer.
fn information_from_covariance(covariance: Mat3, design: Mat3) -> Mat3 {
    let c = nalgebra::Matrix3::from_fn(|i, j| covariance[i][j]);
    let h = nalgebra::Matrix3::from_fn(|i, j| design[i][j]);
    let solved = if let Some(factor) = c.cholesky() {
        factor.solve(&h)
    } else {
        // Low-level callers can supply a non-physical field covariance. Preserve
        // the general solve for invertible inputs and never panic on a singular one.
        let Some(solution) = c.lu().solve(&h) else {
            return [[f64::NAN; 3]; 3];
        };
        solution
    };
    let info = h.transpose() * solved;
    std::array::from_fn(|i| std::array::from_fn(|j| info[(i, j)]))
}
