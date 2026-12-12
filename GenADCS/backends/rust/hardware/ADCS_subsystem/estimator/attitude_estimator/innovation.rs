//! Innovation-covariance solve and singularity test shared by every attitude filter.
//!
//! Python (`innovation.py`) and C++ (`innovation.hpp`) implement the same functions with the
//! same loops, so all backends accept and reject the same innovation covariances.
//!
//! Singularity test: `S` is equilibrated, `S_hat = D S D` with `D = diag(S)^(-1/2)`, so the test
//! does not depend on the units of stacked measurements. `S_hat` has a unit diagonal and its
//! (unpivoted) Cholesky pivots lie in `(0, 1]`. `S` is singular when it is non-finite, has a
//! non-positive diagonal entry, or has a pivot at or below [`INNOVATION_PIVOT_TOLERANCE`]
//! (1e-12, about 4500 machine epsilons).
//!
//! Null-direction term: a width-3 direction reading (a magnetometer) cannot see a rotation about
//! the measured vector, so `H` has a left null vector `u`. With a precise sensor
//! `S = H P H^T + R` is then numerically singular along `u`. The gain on the observable axes does
//! not depend on the variance along `u` when `R` is isotropic (the QUEST measurement model of
//! Shuster and Oh 1981; Shuster 1990; Markley and Crassidis 2014), so the filters add `0.5 tr(H P H^T) u u^T` to the
//! `S` used for the gain and keep the true `R` in the covariance update.

pub(crate) const INNOVATION_PIVOT_TOLERANCE: f64 = 1e-12;
pub(crate) const NULL_DIRECTION_TOLERANCE: f64 = 1e-6;

/// Solve `S X = B` for the `n x n` matrix `S` and the `n x cols` matrix `B` (both row-major).
/// `B` is overwritten with `X`. Returns `None` (leaving `B` unspecified) when `S` fails the
/// shared singularity test.
pub(crate) fn innovation_solve(s: &[f64], n: usize, b: &mut [f64], cols: usize) -> Option<()> {
    if s[..n * n].iter().any(|x| !x.is_finite()) {
        return None;
    }
    let mut scale = vec![0.0; n];
    for i in 0..n {
        let d = s[i * n + i];
        if !(d > 0.0) {
            return None;
        }
        scale[i] = 1.0 / d.sqrt();
    }
    let mut lower = vec![0.0; n * n];
    for j in 0..n {
        let mut pivot = 1.0;
        for k in 0..j {
            pivot -= lower[j * n + k] * lower[j * n + k];
        }
        if !(pivot > INNOVATION_PIVOT_TOLERANCE) {
            return None;
        }
        lower[j * n + j] = pivot.sqrt();
        for i in (j + 1)..n {
            let mut value = 0.5 * (s[i * n + j] + s[j * n + i]) * scale[i] * scale[j];
            for k in 0..j {
                value -= lower[i * n + k] * lower[j * n + k];
            }
            lower[i * n + j] = value / lower[j * n + j];
        }
    }
    let mut y = vec![0.0; n];
    let mut x = vec![0.0; n];
    for c in 0..cols {
        for i in 0..n {
            let mut value = scale[i] * b[i * cols + c];
            for k in 0..i {
                value -= lower[i * n + k] * y[k];
            }
            y[i] = value / lower[i * n + i];
        }
        for i in (0..n).rev() {
            let mut value = y[i];
            for k in (i + 1)..n {
                value -= lower[k * n + i] * x[k];
            }
            x[i] = value / lower[i * n + i];
        }
        for i in 0..n {
            b[i * cols + c] = x[i] * scale[i];
        }
    }
    Some(())
}

/// Inverse of the leading `width x width` block of a 3x3 matrix, by [`innovation_solve`].
pub(crate) fn inverse_submatrix(a: [[f64; 3]; 3], width: usize) -> Option<[[f64; 3]; 3]> {
    let s: Vec<f64> = (0..width * width).map(|k| a[k / width][k % width]).collect();
    let mut b: Vec<f64> = (0..width * width)
        .map(|k| if k / width == k % width { 1.0 } else { 0.0 })
        .collect();
    innovation_solve(&s, width, &mut b, width)?;
    let mut out = [[0.0; 3]; 3];
    for i in 0..width {
        for j in 0..width {
            out[i][j] = b[i * width + j];
        }
    }
    Some(out)
}

/// `x^T S^-1 x` over the leading `width x width` block of `S`, or `None` when it fails the
/// shared singularity test.
pub(crate) fn innovation_nis(a: [[f64; 3]; 3], width: usize, x: [f64; 3]) -> Option<f64> {
    let s: Vec<f64> = (0..width * width).map(|k| a[k / width][k % width]).collect();
    let mut y = x[..width].to_vec();
    innovation_solve(&s, width, &mut y, 1)?;
    Some((0..width).map(|i| x[i] * y[i]).sum())
}

/// Shared test for `S = s_z s_z^T` given its lower-triangular factor `s_z` (`m x m`,
/// row-major): `s_z[i][i]^2 / S[i][i]` is the equilibrated pivot [`innovation_solve`] tests.
pub(crate) fn sqrt_factor_singular(s_z: &[f64], m: usize) -> bool {
    for i in 0..m {
        let mut diagonal = 0.0;
        for j in 0..=i {
            let v = s_z[i * m + j];
            if !v.is_finite() {
                return true;
            }
            diagonal += v * v;
        }
        if !(diagonal > 0.0) {
            return true;
        }
        let d = s_z[i * m + i];
        if !(d * d / diagonal > INNOVATION_PIVOT_TOLERANCE) {
            return true;
        }
    }
    false
}

/// Unit left null vector `u` of the 3 x `n` matrix `h` (row-major), if it has one: the
/// normalised largest cross product of two columns of `h`, counted only when
/// `|h^T u| <= NULL_DIRECTION_TOLERANCE |h|_F`.
pub(crate) fn null_direction(h: &[f64], n: usize) -> Option<[f64; 3]> {
    let col = |r: usize, j: usize| h[r * n + j];
    let mut best = 0.0;
    let mut u = [0.0; 3];
    for j in 0..n {
        for k in (j + 1)..n {
            let c0 = col(1, j) * col(2, k) - col(2, j) * col(1, k);
            let c1 = col(2, j) * col(0, k) - col(0, j) * col(2, k);
            let c2 = col(0, j) * col(1, k) - col(1, j) * col(0, k);
            let norm = (c0 * c0 + c1 * c1 + c2 * c2).sqrt();
            if norm > best {
                best = norm;
                u = [c0, c1, c2];
            }
        }
    }
    if !(best > 0.0) || !best.is_finite() {
        return None;
    }
    for v in u.iter_mut() {
        *v /= best;
    }
    let mut h_norm = 0.0;
    let mut projection = 0.0;
    for j in 0..n {
        let column = u[0] * col(0, j) + u[1] * col(1, j) + u[2] * col(2, j);
        projection += column * column;
        h_norm += col(0, j) * col(0, j) + col(1, j) * col(1, j) + col(2, j) * col(2, j);
    }
    if projection.sqrt() <= NULL_DIRECTION_TOLERANCE * h_norm.sqrt() {
        Some(u)
    } else {
        None
    }
}

/// Add `0.5 tr(H P H^T) u u^T` to the 3x3 `s` when the 3 x `n` Jacobian `h` (row-major) has a
/// left null vector `u` (see [`null_direction`]). `p` is `n x n` row-major.
pub(crate) fn add_null_direction(s: &mut [[f64; 3]; 3], h: &[f64], p: &[f64], n: usize) {
    let Some(u) = null_direction(h, n) else {
        return;
    };
    // tr(H P H^T) = sum_r h_r^T P h_r
    let mut trace = 0.0;
    for r in 0..3 {
        for a in 0..n {
            let mut ph = 0.0;
            for b in 0..n {
                ph += p[a * n + b] * h[r * n + b];
            }
            trace += h[r * n + a] * ph;
        }
    }
    let alpha = 0.5 * trace;
    for a in 0..3 {
        for b in 0..3 {
            s[a][b] += alpha * u[a] * u[b];
        }
    }
}
