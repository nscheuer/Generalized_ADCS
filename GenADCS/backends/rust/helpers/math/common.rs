// For attitude, a scalar-first Hamilton quaternion maps GCRF to body axes.
// See docs/source/CONVENTIONS.md.

pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn dot<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    (0..N).map(|i| a[i] * b[i]).sum()
}
pub fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + b[0] * a[1] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] + b[0] * a[2] + a[3] * b[1] - a[1] * b[3],
        a[0] * b[3] + b[0] * a[3] + a[1] * b[2] - a[2] * b[1],
    ]
}
pub fn qnorm(q: [f64; 4]) -> f64 {
    dot(&q, &q).sqrt()
}
pub fn qnormalize_native(q: [f64; 4]) -> Result<[f64; 4], &'static str> {
    let norm = qnorm(q);
    if norm == 0.0 {
        Err("quaternion must have nonzero norm")
    } else {
        Ok(q.map(|value| value / norm))
    }
}
/// Normalize without checking: a zero norm divides silently, yielding NaN or
/// infinite components, as the bare `q / |q|` sensors and filters did.
pub fn qnormalize_unchecked(q: [f64; 4]) -> [f64; 4] {
    let norm = qnorm(q);
    q.map(|value| value / norm)
}
/// Normalize, rejecting a zero or non-finite norm.
pub fn qnormalize_checked(q: [f64; 4]) -> Result<[f64; 4], &'static str> {
    let norm = qnorm(q);
    if norm == 0.0 || !norm.is_finite() {
        Err("quaternion must have nonzero finite norm")
    } else {
        Ok(q.map(|value| value / norm))
    }
}
/// Normalize to the identity quaternion `[1, 0, 0, 0]` on zero norm.
pub fn qnormalize_or_identity(q: [f64; 4]) -> [f64; 4] {
    qnormalize_native(q).unwrap_or([1.0, 0.0, 0.0, 0.0])
}
pub fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}
pub fn qinv_native(q: [f64; 4]) -> Result<[f64; 4], &'static str> {
    let norm_squared = dot(&q, &q);
    if norm_squared == 0.0 {
        Err("zero quaternion has no inverse")
    } else {
        Ok(qconj(q).map(|value| value / norm_squared))
    }
}
pub fn qrotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let c = cross3(u, v);
    let cc = cross3(u, c);
    [
        v[0] + 2.0 * (q[0] * c[0] + cc[0]),
        v[1] + 2.0 * (q[0] * c[1] + cc[1]),
        v[2] + 2.0 * (q[0] * c[2] + cc[2]),
    ]
}
pub fn qdcm(q: [f64; 4]) -> M {
    let [w, x, y, z] = q;
    M::from_row_slice(&[
        w * w + x * x - y * y - z * z,
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        w * w - x * x + y * y - z * z,
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        w * w - x * x - y * y + z * z,
    ])
}
pub fn mm(a: M, b: M) -> M {
    a * b
}
pub fn tr(a: M) -> M {
    a.transpose()
}
pub fn mv(a: M, b: [f64; 3]) -> [f64; 3] {
    let v = a * SVector::<f64, 3>::from_row_slice(&b);
    [v[0], v[1], v[2]]
}
/// Matrix-vector product for plain nested-array 3x3 matrices and vectors.
pub fn mv3(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| a[i][j] * v[j]).sum())
}
pub fn proper_dcm(m: M) -> bool {
    (m.transpose() * m - M::identity()).norm() <= 1e-8 && (m.determinant() - 1.0).abs() <= 1e-8
}

#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn matmul3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
#[inline]
pub fn transpose3(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}
/// Cross-product matrix: `skew3(a) b = a x b`.
#[inline]
pub fn skew3(v: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}
/// Rotation matrix of `q`, which is normalized first.
#[inline]
pub fn quat_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = qnormalize_unchecked(q);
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
/// Unit quaternion of a rotation vector in radians.
#[inline]
pub fn rotvec_to_quat(v: [f64; 3]) -> [f64; 4] {
    let angle = dot3(v, v).sqrt();
    if angle < 1e-12 {
        return qnormalize_unchecked([
            1.0 - angle * angle / 8.0,
            v[0] * 0.5,
            v[1] * 0.5,
            v[2] * 0.5,
        ]);
    }
    let scale = (angle * 0.5).sin() / angle;
    [(angle * 0.5).cos(), v[0] * scale, v[1] * scale, v[2] * scale]
}
/// Rotation vector of `q` in radians, at most pi long.
#[inline]
pub fn quat_to_rotvec(q: [f64; 4]) -> [f64; 3] {
    let mut q = qnormalize_unchecked(q);
    if q[0] < 0.0 {
        q = q.map(|x| -x);
    }
    let n = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n < 1e-12 {
        return [2.0 * q[1], 2.0 * q[2], 2.0 * q[3]];
    }
    let k = 2.0 * n.atan2(q[0]) / n;
    [q[1] * k, q[2] * k, q[3] * k]
}
/// SO(3) left Jacobian `I + a [v x] + b [v x]^2` with `a = (1 - cos t) / t^2`,
/// `b = (t - sin t) / t^3` and `t = |v|`. Below 1e-5 rad the series is used:
/// its error is under 1e-22, while `1 - cos t` would keep only about six
/// correct digits.
#[inline]
pub fn so3_left_jacobian(v: [f64; 3]) -> [[f64; 3]; 3] {
    let t = dot3(v, v).sqrt();
    let (a, b) = if t < 1e-5 {
        (0.5 - t * t / 24.0, 1.0 / 6.0 - t * t / 120.0)
    } else {
        ((1.0 - t.cos()) / (t * t), (t - t.sin()) / (t * t * t))
    };
    let k = skew3(v);
    let k2 = matmul3(k, k);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| (if i == j { 1.0 } else { 0.0 }) + a * k[i][j] + b * k2[i][j])
    })
}
/// Inverse of [`so3_left_jacobian`]: `I - [v x] / 2 + c [v x]^2` with
/// `c = 1 / t^2 - (1 + cos t) / (2 t sin t)` and `t = |v|`. It is the
/// derivative of `Log` under a left perturbation:
/// `Log(Exp(d) Exp(v)) = v + J_l(v)^-1 d` to first order; the right form is
/// `J_r(v)^-1 = J_l(-v)^-1`. Below 1e-2 rad the series
/// `1/12 + t^2/720 + t^4/30240` is used (next term under 1e-18), where the
/// closed form cancels. Finite up to pi, as far as `Log` goes.
#[inline]
pub fn so3_left_jacobian_inverse(v: [f64; 3]) -> [[f64; 3]; 3] {
    let t = dot3(v, v).sqrt();
    let c = if t < 1e-2 {
        let square = t * t;
        1.0 / 12.0 + square / 720.0 + square * square / 30240.0
    } else {
        1.0 / (t * t) - (1.0 + t.cos()) / (2.0 * t * t.sin())
    };
    let k = skew3(v);
    let k2 = matmul3(k, k);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| (if i == j { 1.0 } else { 0.0 }) - 0.5 * k[i][j] + c * k2[i][j])
    })
}
/// Left rotation vector of a change in the four raw components of `q`: the
/// 3x4 matrix `2 [-v | w I + [v x]] / |q|` of the unit quaternion
/// `(w, v) = q / |q|`. A change `dq` normalises to `Exp(e) q / |q|` with `e`
/// this matrix times `dq`, to first order. It annihilates `q`, so it includes
/// the normalisation.
#[inline]
pub fn quaternion_error_jacobian(q: [f64; 4]) -> [[f64; 4]; 3] {
    let norm = qnorm(q);
    let [w, x, y, z] = q.map(|c| c / norm);
    let scale = 2.0 / norm;
    [
        [-x * scale, w * scale, -z * scale, y * scale],
        [-y * scale, z * scale, w * scale, -x * scale],
        [-z * scale, -y * scale, x * scale, w * scale],
    ]
}
