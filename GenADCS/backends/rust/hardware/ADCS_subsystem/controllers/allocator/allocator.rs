use nalgebra::{DMatrix, Dyn, Matrix, Storage};
use smallvec::SmallVec;

/// Work array of an allocator: on the stack up to `N` entries, on the heap beyond.
pub(super) type Scratch<T, const N: usize> = SmallVec<[T; N]>;

/// Wheels plus magnetorquers up to which the allocators need no heap memory for their
/// work arrays. Larger sets give the same commands, only more slowly.
pub(super) const MAX_INLINE: usize = 8;

pub(super) fn scratch<T: Clone, const N: usize>(value: T, len: usize) -> Scratch<T, N> {
    SmallVec::from_elem(value, len)
}

pub const ALLOC_L2: i32 = 0;
pub const ALLOC_LINFINITY: i32 = 1;
pub const ALLOC_LP: i32 = 2;
pub const ALLOC_QP: i32 = 3;

/// Check that the null-space inputs match `n_w` wheels.
pub fn check_nullspace_sizes(
    n_w: usize,
    null_proj: &DMatrix<f64>,
    u_0: &[f64],
    max_torque: &[f64],
) -> Result<(), String> {
    if null_proj.nrows() != n_w {
        return Err("null_proj must have one row per wheel".to_string());
    }
    if null_proj.ncols() != u_0.len() {
        return Err("null_proj must have one column per entry of u_0".to_string());
    }
    if max_torque.len() != n_w {
        return Err("max_torque must have one entry per wheel".to_string());
    }
    Ok(())
}

/// Check that the LP/QP allocator inputs have matching sizes.
pub fn check_combined_sizes(
    a_rw: &DMatrix<f64>,
    a_mtq: &DMatrix<f64>,
    rw_max_torque: &[f64],
    mtq_max_dipole: &[f64],
) -> Result<(), String> {
    if a_rw.nrows() != 3 {
        return Err("a_rw must have 3 rows".to_string());
    }
    if a_mtq.nrows() != 3 {
        return Err("a_mtq must have 3 rows".to_string());
    }
    if rw_max_torque.len() != a_rw.ncols() {
        return Err("rw_max_torque must have one entry per column of a_rw".to_string());
    }
    if mtq_max_dipole.len() != a_mtq.ncols() {
        return Err("mtq_max_dipole must have one entry per column of a_mtq".to_string());
    }
    Ok(())
}

pub fn saturate_wheels(mut u_rw: Vec<f64>, max_torque: &[f64]) -> Vec<f64> {
    saturate_in_place(&mut u_rw, max_torque);
    u_rw
}

pub(super) fn saturate_in_place(u_rw: &mut [f64], max_torque: &[f64]) {
    for (u, &lim) in u_rw.iter_mut().zip(max_torque.iter()) {
        if *u > lim {
            *u = lim;
        } else if *u < -lim {
            *u = -lim;
        }
    }
}

pub fn apply_nullspace_desaturation(
    u_ctrl: &[f64],
    u_null: &[f64],
    max_torque: &[f64],
) -> Vec<f64> {
    let mut alpha = 1.0_f64;
    for i in 0..u_ctrl.len() {
        let lim = max_torque[i];
        let uc = u_ctrl[i];
        if uc.abs() > lim {
            alpha = 0.0;
            break;
        }
        let d = u_null[i];
        if d > 1e-15 {
            let bound = (lim - uc) / d;
            if bound < alpha {
                alpha = bound;
            }
        } else if d < -1e-15 {
            let bound = (lim + uc) / (-d);
            if bound < alpha {
                alpha = bound;
            }
        }
    }
    if alpha < 0.0 {
        alpha = 0.0;
    }
    let u_rw: Vec<f64> = u_ctrl
        .iter()
        .zip(u_null.iter())
        .map(|(&uc, &un)| uc + alpha * un)
        .collect();
    saturate_wheels(u_rw, max_torque)
}

pub fn desaturate_nullspace(
    mut u_rw: Vec<f64>,
    null_basis: &Matrix<f64, Dyn, Dyn, impl Storage<f64, Dyn, Dyn>>,
    null_proj: &DMatrix<f64>,
    u_0: &[f64],
    max_torque: &[f64],
) -> Vec<f64> {
    let n_rw = u_rw.len();
    let r = null_basis.ncols();
    if n_rw == 0 || r == 0 || u_0.is_empty() {
        return u_rw;
    }

    let mut u_null: Scratch<f64, MAX_INLINE> = scratch(0.0, n_rw);
    let mut max_u_null = 0.0_f64;
    for i in 0..n_rw {
        let mut s = 0.0;
        for j in 0..n_rw {
            s += null_proj[(i, j)] * u_0[j];
        }
        u_null[i] = s;
        let av = s.abs();
        if av > max_u_null {
            max_u_null = av;
        }
    }
    if max_u_null <= 1e-15 {
        return u_rw;
    }

    let mut within_bounds = true;
    for i in 0..n_rw {
        if (u_rw[i] + u_null[i]).abs() > max_torque[i] {
            within_bounds = false;
            break;
        }
    }
    if within_bounds {
        for (u, &d) in u_rw.iter_mut().zip(u_null.iter()) {
            *u += d;
        }
        return u_rw;
    }

    if r == 1 {
        let mut z_des = 0.0;
        for i in 0..n_rw {
            z_des += null_basis[(i, 0)] * u_0[i];
        }
        let mut z_lo = -1e300_f64;
        let mut z_hi = 1e300_f64;
        for i in 0..n_rw {
            let lim = max_torque[i];
            if lim <= 0.0 {
                continue;
            }
            let vi = null_basis[(i, 0)];
            if vi.abs() <= 1e-12 {
                continue;
            }
            let mut lo_i = (-lim - u_rw[i]) / vi;
            let mut hi_i = (lim - u_rw[i]) / vi;
            if lo_i > hi_i {
                std::mem::swap(&mut lo_i, &mut hi_i);
            }
            if lo_i > z_lo {
                z_lo = lo_i;
            }
            if hi_i < z_hi {
                z_hi = hi_i;
            }
        }
        if z_lo > 0.0 {
            z_lo = 0.0;
        }
        if z_hi < 0.0 {
            z_hi = 0.0;
        }
        let z_star = z_des.clamp(z_lo, z_hi);
        for i in 0..n_rw {
            u_rw[i] += z_star * null_basis[(i, 0)];
        }
        return saturate_wheels(u_rw, max_torque);
    }

    let mut alpha = 1.0_f64;
    for i in 0..n_rw {
        let lim = max_torque[i];
        if lim <= 0.0 {
            continue;
        }
        let ui = u_null[i];
        if ui > 1e-15 {
            let cand = ((lim - u_rw[i]) / ui).max(0.0);
            if cand < alpha {
                alpha = cand;
            }
        } else if ui < -1e-15 {
            let cand = ((-lim - u_rw[i]) / ui).max(0.0);
            if cand < alpha {
                alpha = cand;
            }
        }
    }
    for (u, &d) in u_rw.iter_mut().zip(u_null.iter()) {
        *u += alpha * d;
    }
    saturate_wheels(u_rw, max_torque)
}

pub trait Allocator: Send + Sync {
    fn kind(&self) -> i32;
}
