//! Matrix exponential and Van Loan discretization on row-major `n x n` slices.
//!
//! The exponential is the scaling-and-squaring Pade(13) method of Higham
//! (2005), "The Scaling and Squaring Method for the Matrix Exponential
//! Revisited", SIAM J. Matrix Anal. Appl. 26(4), 1179-1193,
//! doi:10.1137/04061101X. The discretizations follow Van Loan (1978),
//! "Computing Integrals Involving the Matrix Exponential", IEEE Trans.
//! Automatic Control 23(3), 395-404, doi:10.1109/TAC.1978.1101743, with the
//! block layout of v0.2.2 `process_noise.py`.

/// Pade(13) numerator coefficients `b_0..b_13` (Higham 2005).
const PADE13: [f64; 14] = [
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
];
/// Largest 1-norm for which unscaled Pade(13) meets double precision.
const THETA13: f64 = 5.371920351148152;

fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    out
}

/// Solve `A X = B` for square `A` (n x n) and `B` (n x n) by LU with partial pivoting.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Result<Vec<f64>, &'static str> {
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if a[row * n + col].abs() > a[pivot * n + col].abs() {
                pivot = row;
            }
        }
        if a[pivot * n + col] == 0.0 || !a[pivot * n + col].is_finite() {
            return Err("matrix exponential Pade denominator is singular");
        }
        if pivot != col {
            for j in 0..n {
                a.swap(col * n + j, pivot * n + j);
                b.swap(col * n + j, pivot * n + j);
            }
        }
        let d = a[col * n + col];
        for row in col + 1..n {
            let factor = a[row * n + col] / d;
            if factor == 0.0 {
                continue;
            }
            for j in col..n {
                a[row * n + j] -= factor * a[col * n + j];
            }
            for j in 0..n {
                b[row * n + j] -= factor * b[col * n + j];
            }
        }
    }
    for col in (0..n).rev() {
        let d = a[col * n + col];
        for j in 0..n {
            let mut v = b[col * n + j];
            for k in col + 1..n {
                v -= a[col * n + k] * b[k * n + j];
            }
            b[col * n + j] = v / d;
        }
    }
    Ok(b)
}

/// Return `exp(A)` for a row-major `n x n` matrix (Higham 2005, Pade(13)).
pub fn matrix_exponential(matrix: &[f64], n: usize) -> Result<Vec<f64>, &'static str> {
    if matrix.len() != n * n {
        return Err("matrix must be square");
    }
    if matrix.iter().any(|x| !x.is_finite()) {
        return Err("matrix must be finite");
    }
    let mut identity = vec![0.0; n * n];
    for i in 0..n {
        identity[i * n + i] = 1.0;
    }
    if n == 0 {
        return Ok(identity);
    }
    let mut norm1: f64 = 0.0;
    for j in 0..n {
        let column: f64 = (0..n).map(|i| matrix[i * n + j].abs()).sum();
        norm1 = norm1.max(column);
    }
    let squarings = if norm1 > THETA13 {
        (norm1 / THETA13).log2().ceil() as i32
    } else {
        0
    };
    let scale = 2.0_f64.powi(squarings);
    let a: Vec<f64> = matrix.iter().map(|x| x / scale).collect();
    let b = PADE13;
    let a2 = matmul(&a, &a, n);
    let a4 = matmul(&a2, &a2, n);
    let a6 = matmul(&a4, &a2, n);
    let inner_u: Vec<f64> = (0..n * n)
        .map(|k| b[13] * a6[k] + b[11] * a4[k] + b[9] * a2[k])
        .collect();
    let mut u_poly = matmul(&a6, &inner_u, n);
    for k in 0..n * n {
        u_poly[k] += b[7] * a6[k] + b[5] * a4[k] + b[3] * a2[k] + b[1] * identity[k];
    }
    let u = matmul(&a, &u_poly, n);
    let inner_v: Vec<f64> = (0..n * n)
        .map(|k| b[12] * a6[k] + b[10] * a4[k] + b[8] * a2[k])
        .collect();
    let mut v = matmul(&a6, &inner_v, n);
    for k in 0..n * n {
        v[k] += b[6] * a6[k] + b[4] * a4[k] + b[2] * a2[k] + b[0] * identity[k];
    }
    let denominator: Vec<f64> = (0..n * n).map(|k| v[k] - u[k]).collect();
    let numerator: Vec<f64> = (0..n * n).map(|k| v[k] + u[k]).collect();
    let mut result = solve(denominator, numerator, n)?;
    for _ in 0..squarings {
        result = matmul(&result, &result, n);
    }
    Ok(result)
}

/// Discretize `xdot = F x + w`, `E[w w^T] = Qc delta`, over `dt` (Van Loan 1978).
///
/// Returns `(Phi, Qd)` row-major, from `exp([[-F, Qc], [0, F^T]] dt)`:
/// `Phi = E22^T`, `Qd = Phi E12`, as v0.2.2 `van_loan_discretize`.
pub fn van_loan_discretize(
    transfer: &[f64],
    continuous_psd: &[f64],
    n: usize,
    dt: f64,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if transfer.len() != n * n || continuous_psd.len() != n * n {
        return Err("transfer and continuous_psd must be matching square matrices");
    }
    if !dt.is_finite() || dt < 0.0 {
        return Err("dt must be finite and nonnegative");
    }
    let m = 2 * n;
    let mut block = vec![0.0; m * m];
    for i in 0..n {
        for j in 0..n {
            block[i * m + j] = -transfer[i * n + j] * dt;
            block[i * m + n + j] = continuous_psd[i * n + j] * dt;
            block[(n + i) * m + n + j] = transfer[j * n + i] * dt;
        }
    }
    let e = matrix_exponential(&block, m)?;
    let mut phi = vec![0.0; n * n];
    let mut e12 = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            phi[i * n + j] = e[(n + j) * m + n + i];
            e12[i * n + j] = e[i * m + n + j];
        }
    }
    let qd = matmul(&phi, &e12, n);
    let mut sym = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            sym[i * n + j] = 0.5 * (qd[i * n + j] + qd[j * n + i]);
        }
    }
    Ok((phi, sym))
}

/// Covariance `Gamma Qu Gamma^T` of an input error held over `dt`.
///
/// `Gamma = int_0^dt exp(F s) B ds` is the top-right block of
/// `exp([[F, B], [0, 0]] dt)` (Van Loan 1978), as v0.2.2
/// `discretize_control_noise`. `input` is row-major `n x m`.
pub fn zero_order_hold_noise(
    transfer: &[f64],
    input: &[f64],
    input_covariance: &[f64],
    n: usize,
    m: usize,
    dt: f64,
) -> Result<Vec<f64>, &'static str> {
    if transfer.len() != n * n || input.len() != n * m || input_covariance.len() != m * m {
        return Err("input shapes do not match transfer");
    }
    if !dt.is_finite() || dt < 0.0 {
        return Err("dt must be finite and nonnegative");
    }
    if m == 0 || input_covariance.iter().all(|x| *x == 0.0) {
        return Ok(vec![0.0; n * n]);
    }
    let s = n + m;
    let mut block = vec![0.0; s * s];
    for i in 0..n {
        for j in 0..n {
            block[i * s + j] = transfer[i * n + j] * dt;
        }
        for j in 0..m {
            block[i * s + n + j] = input[i * m + j] * dt;
        }
    }
    let e = matrix_exponential(&block, s)?;
    let gamma: Vec<f64> = (0..n * m).map(|k| e[(k / m) * s + n + k % m]).collect();
    let mut gq = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            gq[i * m + j] = (0..m).map(|k| gamma[i * m + k] * input_covariance[k * m + j]).sum();
        }
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (0..m).map(|k| gq[i * m + k] * gamma[j * m + k]).sum();
        }
    }
    let mut sym = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            sym[i * n + j] = 0.5 * (out[i * n + j] + out[j * n + i]);
        }
    }
    Ok(sym)
}
