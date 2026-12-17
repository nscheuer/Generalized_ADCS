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

pub(crate) const INNOVATION_PIVOT_TOLERANCE: f64 = 1e-12;

/// Only an unusable innovation can be skipped. A failed state covariance
/// downdate must still reach the estimator failure policy.
pub(crate) fn srukf_correction<T>(
    result: Result<T, &'static str>,
) -> Result<Option<T>, &'static str> {
    match result {
        Ok(correction) => Ok(Some(correction)),
        Err("innovation covariance is singular") => Ok(None),
        Err(reason) => Err(reason),
    }
}

/// Solve `S X = B` for the `n x n` matrix `S` and the `n x cols` matrix `B` (both row-major).
/// `B` is overwritten with `X`. Returns `None` (leaving `B` unspecified) when `S` fails the
/// shared singularity test.
pub(crate) fn innovation_solve(s: &[f64], n: usize, b: &mut [f64], cols: usize) -> Option<()> {
    innovation_solve_buffered(s, n, b, cols, &mut Vec::new())
}

/// Reuse the factor and solve vectors for variable-size sensor stacks. Small solves
/// (one sensor or the six-state prior) need at most 6*6 + 3*6 scratch entries.
pub(crate) fn innovation_solve_buffered(
    s: &[f64],
    n: usize,
    b: &mut [f64],
    cols: usize,
    storage: &mut Vec<f64>,
) -> Option<()> {
    if s[..n * n].iter().any(|x| !x.is_finite()) {
        return None;
    }
    let mut small = [0.0; 54];
    let scratch = if n <= 6 {
        &mut small[..]
    } else {
        storage.resize(n * n + 3 * n, 0.0);
        storage.as_mut_slice()
    };
    // Only the lower triangle is used. Every entry is written before it is read.
    let (lower, vectors) = scratch.split_at_mut(n * n);
    let (scale, rest) = vectors.split_at_mut(n);
    let (y, x) = rest.split_at_mut(n);

    for i in 0..n {
        let d = s[i * n + i];
        if !(d > 0.0) {
            return None;
        }
        scale[i] = 1.0 / d.sqrt();
    }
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
    let mut s = [0.0; 9];
    for i in 0..width {
        s[i * width..(i + 1) * width].copy_from_slice(&a[i][..width]);
    }
    let mut y = x;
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

/// Six-state NEES. Test relative pivots as for innovations, then whiten once.
pub(crate) fn attitude_nees(p: &[[f64; 6]; 6], error: &[f64; 6]) -> f64 {
    let mut lower = [[0.0; 6]; 6];
    let mut z = [0.0; 6];
    let mut score = 0.0;
    for i in 0..6 {
        if !p[i][i].is_finite() || p[i][i] <= 0.0 {
            return f64::NAN;
        }
        let mut value = error[i];
        for j in 0..=i {
            let mut pivot = if i == j { p[i][i] } else { 0.5 * p[i][j] + 0.5 * p[j][i] };
            for k in 0..j {
                pivot -= lower[i][k] * lower[j][k];
            }
            if i == j {
                if !(pivot / p[i][i] > INNOVATION_PIVOT_TOLERANCE) {
                    return f64::NAN;
                }
                lower[i][i] = pivot.sqrt();
            } else {
                lower[i][j] = pivot / lower[j][j];
                value -= lower[i][j] * z[j];
            }
        }
        z[i] = value / lower[i][i];
        score += z[i] * z[i];
    }
    score
}
