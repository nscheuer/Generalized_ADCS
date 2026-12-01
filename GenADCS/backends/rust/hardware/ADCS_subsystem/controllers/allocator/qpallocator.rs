use nalgebra::DMatrix;

use super::allocator::{Allocator, ALLOC_QP};

/// Solve an n x n linear system via Gaussian elimination with partial pivoting.
fn solve_spd(mat: &[f64], rhs: &[f64], n: usize) -> Vec<f64> {
    let stride = n + 1;
    let mut aug = vec![0.0; n * stride];
    for i in 0..n {
        for j in 0..n {
            aug[i * stride + j] = mat[i * n + j];
        }
        aug[i * stride + n] = rhs[i];
    }

    for col in 0..n {
        let mut piv_r = col;
        let mut piv_val = aug[col * stride + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * stride + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_r = r;
            }
        }
        if piv_r != col {
            for c in col..=n {
                aug.swap(col * stride + c, piv_r * stride + c);
            }
        }
        let mut diag = aug[col * stride + col];
        if diag.abs() <= 1e-15 {
            aug[col * stride + col] = 1e-15;
            diag = 1e-15;
        }
        for r in (col + 1)..n {
            let factor = aug[r * stride + col] / diag;
            if factor.abs() <= 1e-16 {
                continue;
            }
            for c in (col + 1)..=n {
                let piv_c = aug[col * stride + c];
                aug[r * stride + c] -= factor * piv_c;
            }
            aug[r * stride + col] = 0.0;
        }
    }

    let mut sol = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = aug[i * stride + n];
        for j in (i + 1)..n {
            s -= aug[i * stride + j] * sol[j];
        }
        sol[i] = s / aug[i * stride + i];
    }
    sol
}

/// Allocate reaction-wheel and magnetorquer commands via box-constrained QP.
///
/// Minimizes `||[A_rw  -[B]_x A_mtq] [u_rw; u_mtq] - tau_ref||_2^2` subject to:
///   `|u_rw| <= rw_max_torque,  |u_mtq| <= mtq_max_dipole`
///
/// Returns `(u_rw, u_mtq)`.
pub fn allocate_qp(
    tau_ref: [f64; 3],
    a_rw: &DMatrix<f64>,
    a_mtq: &DMatrix<f64>,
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
    let mut m_scaled = vec![[0.0; 3]; n_u];
    let mut u_max = vec![0.0; n_u];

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

    let mut active_idx = Vec::with_capacity(n_u);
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

    // Dimensionless A (3 x n_a) and b (3,)
    let mut a_mat = vec![[0.0; 3]; n_a];
    for (k, &orig) in active_idx.iter().enumerate() {
        a_mat[k] = [
            m_scaled[orig][0] / scale,
            m_scaled[orig][1] / scale,
            m_scaled[orig][2] / scale,
        ];
    }
    let b_vec = [tau_ref[0] / scale, tau_ref[1] / scale, tau_ref[2] / scale];

    // H = A^T A (n_a x n_a), g = A^T b (n_a,)
    let mut h_mat = vec![0.0; n_a * n_a];
    let mut g_vec = vec![0.0; n_a];
    for i in 0..n_a {
        g_vec[i] =
            a_mat[i][0] * b_vec[0] + a_mat[i][1] * b_vec[1] + a_mat[i][2] * b_vec[2];
        for j in i..n_a {
            let dot_ij = a_mat[i][0] * a_mat[j][0]
                + a_mat[i][1] * a_mat[j][1]
                + a_mat[i][2] * a_mat[j][2];
            h_mat[i * n_a + j] = dot_ij;
            h_mat[j * n_a + i] = dot_ij;
        }
    }

    // Primal Active-Set QP on [-1, 1]^n_a: min 0.5 u^T H u - g^T u
    let mut u = vec![0.0; n_a];
    let mut state = vec![0_i8; n_a]; // 0: free, +1: at +1, -1: at -1
    let mut free_idx = vec![0_usize; n_a];
    let mut grad = vec![0.0; n_a];
    let mut p_full = vec![0.0; n_a];

    let max_iter = 6 * n_a + 12;
    for _ in 0..max_iter {
        for i in 0..n_a {
            let mut s = -g_vec[i];
            for j in 0..n_a {
                s += h_mat[i * n_a + j] * u[j];
            }
            grad[i] = s;
        }

        let mut n_f = 0;
        for (i, &st) in state.iter().enumerate() {
            if st == 0 {
                free_idx[n_f] = i;
                n_f += 1;
            }
        }

        p_full.fill(0.0);

        let mut p_max = 0.0_f64;
        if n_f > 0 {
            let mut h_ff = vec![0.0; n_f * n_f];
            let mut rhs_f = vec![0.0; n_f];
            for a in 0..n_f {
                let ia = free_idx[a];
                rhs_f[a] = -grad[ia];
                for b in 0..n_f {
                    let ib = free_idx[b];
                    h_ff[a * n_f + b] = h_mat[ia * n_a + ib];
                }
                h_ff[a * n_f + a] += 1e-14;
            }
            let p_f = solve_spd(&h_ff, &rhs_f, n_f);
            for a in 0..n_f {
                let ia = free_idx[a];
                let val = p_f[a];
                p_full[ia] = val;
                let av = val.abs();
                if av > p_max {
                    p_max = av;
                }
            }
        }

        if p_max <= 1e-12 {
            // Check KKT multipliers on active bounds
            let mut best_i: Option<usize> = None;
            let mut best_viol = 1e-12_f64;
            for i in 0..n_a {
                if state[i] == 1 && grad[i] > best_viol {
                    best_viol = grad[i];
                    best_i = Some(i);
                } else if state[i] == -1 && -grad[i] > best_viol {
                    best_viol = -grad[i];
                    best_i = Some(i);
                }
            }
            let Some(bi) = best_i else {
                break;
            };
            state[bi] = 0;
        } else {
            let mut alpha = 1.0_f64;
            let mut block_i: Option<usize> = None;
            let mut block_bnd = 0_i8;
            for &ia in &free_idx[..n_f] {
                let pi = p_full[ia];
                if pi > 1e-14 {
                    let step_i = (1.0 - u[ia]) / pi;
                    if step_i < alpha {
                        alpha = step_i;
                        block_i = Some(ia);
                        block_bnd = 1;
                    }
                } else if pi < -1e-14 {
                    let step_i = (-1.0 - u[ia]) / pi;
                    if step_i < alpha {
                        alpha = step_i;
                        block_i = Some(ia);
                        block_bnd = -1;
                    }
                }
            }
            if alpha < 0.0 {
                alpha = 0.0;
            }
            for &ia in &free_idx[..n_f] {
                u[ia] = (u[ia] + alpha * p_full[ia]).clamp(-1.0, 1.0);
            }
            if let Some(bi) = block_i {
                u[bi] = f64::from(block_bnd);
                state[bi] = block_bnd;
            }
        }
    }

    for (k, &orig) in active_idx.iter().enumerate() {
        let u_val = u_max[orig] * u[k];
        if orig < n_rw {
            u_rw[orig] = u_val;
        } else {
            u_mtq[orig - n_rw] = u_val;
        }
    }

    (u_rw, u_mtq)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QPAllocator;

impl Allocator for QPAllocator {
    fn kind(&self) -> i32 {
        ALLOC_QP
    }
}
