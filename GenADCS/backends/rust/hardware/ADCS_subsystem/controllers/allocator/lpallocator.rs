use nalgebra::{Dyn, Matrix, Storage};

use super::allocator::{scratch, Allocator, Scratch, ALLOC_LP, MAX_INLINE};

/// Enough constraint rows and tableau entries for both linear programs below.
const INLINE_ROWS: usize = MAX_INLINE + 4;
const INLINE_TABLEAU: usize = (MAX_INLINE + 4) * (3 * MAX_INLINE + 4);

fn pivot(
    tableau: &mut [f64],
    stride: usize,
    basis: &mut [usize],
    m: usize,
    n_active_cols: usize,
    rhs_col: usize,
    piv_r: usize,
    piv_c: usize,
) {
    let piv_val = tableau[piv_r * stride + piv_c];
    for c in 0..n_active_cols {
        tableau[piv_r * stride + c] /= piv_val;
    }
    tableau[piv_r * stride + rhs_col] /= piv_val;
    tableau[piv_r * stride + piv_c] = 1.0;

    for r in 0..=m {
        if r == piv_r {
            continue;
        }
        let factor = tableau[r * stride + piv_c];
        if factor.abs() <= 1e-15 {
            continue;
        }
        for c in 0..n_active_cols {
            let piv_rc = tableau[piv_r * stride + c];
            tableau[r * stride + c] -= factor * piv_rc;
        }
        let piv_rhs = tableau[piv_r * stride + rhs_col];
        tableau[r * stride + rhs_col] -= factor * piv_rhs;
        tableau[r * stride + piv_c] = 0.0;
    }

    basis[piv_r] = piv_c;
}

fn run_simplex(
    tableau: &mut [f64],
    stride: usize,
    basis: &mut [usize],
    m: usize,
    n_active_cols: usize,
    rhs_col: usize,
    art_start: Option<usize>,
    max_iter: usize,
) {
    let tol = 1e-11;
    for _ in 0..max_iter {
        let mut enter_c: Option<usize> = None;
        for c in 0..n_active_cols {
            if tableau[m * stride + c] < -tol {
                enter_c = Some(c);
                break;
            }
        }
        let Some(enter_c) = enter_c else {
            break;
        };

        let mut leave_r: Option<usize> = None;
        let mut best_ratio = 1e300_f64;
        let mut best_basis = usize::MAX;
        for r in 0..m {
            if let Some(a_start) = art_start {
                if basis[r] >= a_start {
                    continue;
                }
            }
            let a_rc = tableau[r * stride + enter_c];
            if a_rc > tol {
                let mut rhs_val = tableau[r * stride + rhs_col];
                if rhs_val < 0.0 {
                    rhs_val = 0.0;
                }
                let ratio = rhs_val / a_rc;
                if ratio < best_ratio - 1e-12
                    || ((ratio - best_ratio).abs() <= 1e-12 && basis[r] < best_basis)
                {
                    best_ratio = ratio;
                    leave_r = Some(r);
                    best_basis = basis[r];
                }
            }
        }
        let Some(leave_r) = leave_r else {
            break;
        };

        pivot(
            tableau,
            stride,
            basis,
            m,
            n_active_cols,
            rhs_col,
            leave_r,
            enter_c,
        );
    }
}

/// Minimizes `sum |y_k|` subject to `m_norm * y = b` and `|y_k| <= 1`, using
/// `y = p - q` with `p, q >= 0` and `p_k + q_k <= 1`. `m_norm[k]` is column `k`.
/// Returns `None` if Phase I finds no feasible point.
fn min_effort(m_norm: &[[f64; 3]], b: [f64; 3]) -> Option<Scratch<f64, MAX_INLINE>> {
    let n_a = m_norm.len();
    let mut y = scratch(0.0, n_a);

    // rows: 3 torque eqs + n_a bound eqs + 1 obj row
    // cols: p (n_a), q (n_a), bound slacks (n_a), 3 artificials, rhs
    let m = n_a + 3;
    let n_non_art = 3 * n_a;
    let n_all_vars = n_non_art + 3;
    let rhs_col = n_all_vars;
    let stride = rhs_col + 1;
    let mut tableau: Scratch<f64, INLINE_TABLEAU> = scratch(0.0, (m + 1) * stride);
    let mut basis: Scratch<usize, INLINE_ROWS> = scratch(0, m);

    for i in 0..3 {
        let sgn = if b[i] >= 0.0 { 1.0 } else { -1.0 };
        for (k, col) in m_norm.iter().enumerate() {
            tableau[i * stride + k] = sgn * col[i];
            tableau[i * stride + n_a + k] = -sgn * col[i];
        }
        tableau[i * stride + rhs_col] = sgn * b[i];
        let art_col = n_non_art + i;
        tableau[i * stride + art_col] = 1.0;
        basis[i] = art_col;
    }

    for k in 0..n_a {
        let r = 3 + k;
        tableau[r * stride + k] = 1.0;
        tableau[r * stride + n_a + k] = 1.0;
        let slack_col = 2 * n_a + k;
        tableau[r * stride + slack_col] = 1.0;
        tableau[r * stride + rhs_col] = 1.0;
        basis[r] = slack_col;
    }

    // Phase I objective: minimize sum of artificial variables
    for c in 0..n_non_art {
        tableau[m * stride + c] =
            -(tableau[c] + tableau[stride + c] + tableau[2 * stride + c]);
    }
    tableau[m * stride + rhs_col] =
        -(tableau[rhs_col] + tableau[stride + rhs_col] + tableau[2 * stride + rhs_col]);

    run_simplex(
        &mut tableau,
        stride,
        &mut basis,
        m,
        n_all_vars,
        rhs_col,
        None,
        250,
    );

    if tableau[m * stride + rhs_col] < -1e-9 {
        return None;
    }

    // Drive any zero-valued artificial variables out of the basis
    for r in 0..m {
        if basis[r] >= n_non_art {
            let mut piv_c = None;
            for c in 0..n_non_art {
                if tableau[r * stride + c].abs() > 1e-11 {
                    piv_c = Some(c);
                    break;
                }
            }
            if let Some(c) = piv_c {
                pivot(
                    &mut tableau,
                    stride,
                    &mut basis,
                    m,
                    n_non_art,
                    rhs_col,
                    r,
                    c,
                );
            }
        }
    }

    // Phase II objective: minimize sum(p + q)
    for c in 0..=rhs_col {
        tableau[m * stride + c] = 0.0;
    }
    for c in 0..2 * n_a {
        tableau[m * stride + c] = 1.0;
    }
    for r in 0..m {
        if basis[r] < 2 * n_a {
            for c in 0..n_non_art {
                tableau[m * stride + c] -= tableau[r * stride + c];
            }
            tableau[m * stride + rhs_col] -= tableau[r * stride + rhs_col];
        }
    }

    run_simplex(
        &mut tableau,
        stride,
        &mut basis,
        m,
        n_non_art,
        rhs_col,
        Some(n_non_art),
        250,
    );

    for r in 0..m {
        let j = basis[r];
        if j < n_a {
            y[j] += tableau[r * stride + rhs_col];
        } else if j < 2 * n_a {
            y[j - n_a] -= tableau[r * stride + rhs_col];
        }
    }
    for v in &mut y {
        *v = v.clamp(-1.0, 1.0);
    }
    Some(y)
}

/// Allocate reaction-wheel and magnetorquer commands via linear programming.
///
/// Maximizes `T in [0, ||tau_ref||]` subject to:
///   `[A_rw  -[B]_x A_mtq] [u_rw; u_mtq] = T * (tau_ref / ||tau_ref||)`
///   `|u_rw| <= rw_max_torque,  |u_mtq| <= mtq_max_dipole`
///
/// then, at that `T`, minimizes the normalized effort
/// `sum |u_rw| / rw_max_torque + sum |u_mtq| / mtq_max_dipole` so that
/// redundant actuators are not driven to their limits.
///
/// Returns `(u_rw, u_mtq)` and returns zeros if infeasible or `tau_ref == 0`.
pub fn allocate_lp(
    tau_ref: [f64; 3],
    a_rw: &Matrix<f64, Dyn, Dyn, impl Storage<f64, Dyn, Dyn>>,
    a_mtq: &Matrix<f64, Dyn, Dyn, impl Storage<f64, Dyn, Dyn>>,
    b_body: [f64; 3],
    rw_max_torque: &[f64],
    mtq_max_dipole: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n_rw = a_rw.ncols();
    let n_mtq = a_mtq.ncols();
    let mut u_rw = vec![0.0; n_rw];
    let mut u_mtq = vec![0.0; n_mtq];

    let tau_norm =
        (tau_ref[0] * tau_ref[0] + tau_ref[1] * tau_ref[1] + tau_ref[2] * tau_ref[2]).sqrt();
    if tau_norm <= 1e-15 || (n_rw == 0 && n_mtq == 0) {
        return (u_rw, u_mtq);
    }

    let n_u = n_rw + n_mtq;
    let mut m_scaled: Scratch<[f64; 3], MAX_INLINE> = scratch([0.0; 3], n_u);
    let mut u_max: Scratch<f64, MAX_INLINE> = scratch(0.0, n_u);

    for j in 0..n_rw {
        let lim = rw_max_torque[j];
        if lim > 0.0 {
            u_max[j] = lim;
            m_scaled[j] = [a_rw[(0, j)] * lim, a_rw[(1, j)] * lim, a_rw[(2, j)] * lim];
        }
    }

    let [bx, by, bz] = b_body;
    for j in 0..n_mtq {
        let lim = mtq_max_dipole[j];
        if lim > 0.0 {
            let col = n_rw + j;
            u_max[col] = lim;
            let ax = a_mtq[(0, j)];
            let ay = a_mtq[(1, j)];
            let az = a_mtq[(2, j)];
            // -[B]_x a = a x B
            m_scaled[col] = [
                (ay * bz - az * by) * lim,
                (az * bx - ax * bz) * lim,
                (ax * by - ay * bx) * lim,
            ];
        }
    }

    let mut max_m_abs = 0.0_f64;
    for col in &m_scaled {
        for &val in col {
            let a = val.abs();
            if a > max_m_abs {
                max_m_abs = a;
            }
        }
    }

    let scale = max_m_abs.max(tau_norm);
    if scale <= 1e-15 {
        return (u_rw, u_mtq);
    }

    let mut active_idx: Scratch<usize, MAX_INLINE> = Scratch::new();
    for j in 0..n_u {
        if u_max[j] > 0.0 {
            let col_max = m_scaled[j]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            if col_max > 1e-14 * scale {
                active_idx.push(j);
            }
        }
    }

    let n_a = active_idx.len();
    if n_a == 0 {
        return (u_rw, u_mtq);
    }

    // Tableau dimensions:
    // rows: 3 torque eqs + n_a upper-bound eqs for x + 1 upper-bound eq for T + 1 obj row
    let m = n_a + 4;
    let n_non_art = 2 * n_a + 2;
    let n_all_vars = n_non_art + 3;
    let rhs_col = n_all_vars;
    let stride = rhs_col + 1;
    let mut tableau: Scratch<f64, INLINE_TABLEAU> = scratch(0.0, (m + 1) * stride);
    let mut basis: Scratch<usize, INLINE_ROWS> = scratch(0, m);

    for i in 0..3 {
        let mut rhs_i = 0.0;
        for &idx in &active_idx {
            rhs_i += m_scaled[idx][i] / scale;
        }
        if rhs_i >= 0.0 {
            for (k, &idx) in active_idx.iter().enumerate() {
                tableau[i * stride + k] = m_scaled[idx][i] / scale;
            }
            tableau[i * stride + n_a] = -tau_ref[i] / scale;
            tableau[i * stride + rhs_col] = rhs_i;
        } else {
            for (k, &idx) in active_idx.iter().enumerate() {
                tableau[i * stride + k] = -m_scaled[idx][i] / scale;
            }
            tableau[i * stride + n_a] = tau_ref[i] / scale;
            tableau[i * stride + rhs_col] = -rhs_i;
        }
        let art_col = n_non_art + i;
        tableau[i * stride + art_col] = 1.0;
        basis[i] = art_col;
    }

    for k in 0..n_a {
        let r = 3 + k;
        tableau[r * stride + k] = 1.0;
        let slack_col = n_a + 1 + k;
        tableau[r * stride + slack_col] = 1.0;
        tableau[r * stride + rhs_col] = 2.0;
        basis[r] = slack_col;
    }

    let r_t = 3 + n_a;
    tableau[r_t * stride + n_a] = 1.0;
    let slack_t = 2 * n_a + 1;
    tableau[r_t * stride + slack_t] = 1.0;
    tableau[r_t * stride + rhs_col] = 1.0;
    basis[r_t] = slack_t;

    // Phase I objective: minimize sum of artificial variables
    for c in 0..n_non_art {
        tableau[m * stride + c] =
            -(tableau[c] + tableau[stride + c] + tableau[2 * stride + c]);
    }
    tableau[m * stride + rhs_col] =
        -(tableau[rhs_col] + tableau[stride + rhs_col] + tableau[2 * stride + rhs_col]);

    run_simplex(
        &mut tableau,
        stride,
        &mut basis,
        m,
        n_all_vars,
        rhs_col,
        None,
        250,
    );

    if tableau[m * stride + rhs_col] < -1e-9 {
        return (u_rw, u_mtq);
    }

    // Drive any zero-valued artificial variables out of the basis
    for r in 0..m {
        if basis[r] >= n_non_art {
            let mut piv_c = None;
            for c in 0..n_non_art {
                if tableau[r * stride + c].abs() > 1e-11 {
                    piv_c = Some(c);
                    break;
                }
            }
            if let Some(c) = piv_c {
                pivot(
                    &mut tableau,
                    stride,
                    &mut basis,
                    m,
                    n_non_art,
                    rhs_col,
                    r,
                    c,
                );
            }
        }
    }

    // Phase II objective: maximize T_tilde (minimize -T_tilde)
    for c in 0..=rhs_col {
        tableau[m * stride + c] = 0.0;
    }
    tableau[m * stride + n_a] = -1.0;
    for r in 0..m {
        if basis[r] == n_a {
            for c in 0..n_non_art {
                tableau[m * stride + c] += tableau[r * stride + c];
            }
            tableau[m * stride + rhs_col] += tableau[r * stride + rhs_col];
            break;
        }
    }

    run_simplex(
        &mut tableau,
        stride,
        &mut basis,
        m,
        n_non_art,
        rhs_col,
        Some(n_non_art),
        250,
    );

    let mut t_norm_val = 0.0;
    for r in 0..m {
        if basis[r] == n_a {
            t_norm_val = tableau[r * stride + rhs_col];
            break;
        }
    }

    if t_norm_val <= 1e-11 {
        return (u_rw, u_mtq);
    }

    // Secondary objective at the optimal T: minimum normalized effort
    let m_norm: Scratch<[f64; 3], MAX_INLINE> = active_idx
        .iter()
        .map(|&idx| {
            [
                m_scaled[idx][0] / scale,
                m_scaled[idx][1] / scale,
                m_scaled[idx][2] / scale,
            ]
        })
        .collect();
    let b_eff = [
        t_norm_val * tau_ref[0] / scale,
        t_norm_val * tau_ref[1] / scale,
        t_norm_val * tau_ref[2] / scale,
    ];
    let y_eff = min_effort(&m_norm, b_eff);

    for (k, &orig) in active_idx.iter().enumerate() {
        let y_k = match &y_eff {
            Some(y) => y[k],
            None => {
                let mut x_k = 0.0;
                for r in 0..m {
                    if basis[r] == k {
                        x_k = tableau[r * stride + rhs_col];
                        break;
                    }
                }
                x_k.clamp(0.0, 2.0) - 1.0
            }
        };
        let u_val = u_max[orig] * y_k;
        if orig < n_rw {
            u_rw[orig] = u_val;
        } else {
            u_mtq[orig - n_rw] = u_val;
        }
    }

    (u_rw, u_mtq)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LPAllocator;

impl Allocator for LPAllocator {
    fn kind(&self) -> i32 {
        ALLOC_LP
    }
}
