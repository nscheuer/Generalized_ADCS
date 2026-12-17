use nalgebra::{DMatrix, DVector, Dyn, Matrix, Storage};

use super::allocator::{
    apply_nullspace_desaturation, check_nullspace_sizes, saturate_wheels, scratch, Allocator,
    Scratch, ALLOC_LINFINITY, MAX_INLINE,
};

use super::lpallocator::allocate_lp;

// (A+)^T and A have the same null space. For a scaled command v,
// u_base.dot(v) = gain * ||u_base||^2, so the box bounds the gain.
fn recover_bounded(
    u: &mut [f64],
    u_base: &[f64],
    a_pinv: &DMatrix<f64>,
    null_proj: &DMatrix<f64>,
    max_torque: &[f64],
) {
    let base = DVector::from_column_slice(u_base);
    let norm_sq = base.norm_squared();
    let support: f64 = u_base
        .iter()
        .zip(max_torque)
        .map(|(v, limit)| v.abs() * limit)
        .sum();
    if norm_sq == 0.0 || support < norm_sq || !support.is_finite() {
        return;
    }
    let axes = a_pinv.transpose();
    let target = (&axes * &base) * (support / norm_sq);
    let (peak, _) = allocate_lp(
        [target[0], target[1], target[2]],
        &axes,
        &DMatrix::zeros(3, 0),
        [0.0; 3],
        max_torque,
        &[],
    );
    // Scaling the boundary point back minimizes peak fractional utilization.
    // Preserve the old saturation policy if the full request is infeasible.
    let peak = DVector::from_vec(peak);
    let gain = peak.dot(&base) / norm_sq;
    if gain >= 1.0 - 1e-12 {
        let trial = peak / gain.max(1.0);
        let delta = &trial - base;
        if (&delta - null_proj * &delta).norm() <= 1e-10 * norm_sq.sqrt() {
            u.copy_from_slice(trial.as_slice());
        }
    }
}

/// Check the `allocate_linfinity` input sizes; the kernel itself indexes unchecked.
pub fn check_linfinity_sizes(
    a_pinv: &DMatrix<f64>,
    null_basis: &DMatrix<f64>,
    null_proj: &DMatrix<f64>,
    u_0: &[f64],
    max_torque: &[f64],
) -> Result<(), String> {
    if a_pinv.ncols() != 3 {
        return Err("a_pinv must have 3 columns".to_string());
    }
    if null_basis.nrows() != a_pinv.nrows() {
        return Err("null_basis must have one row per wheel".to_string());
    }
    check_nullspace_sizes(a_pinv.nrows(), null_proj, u_0, max_torque)
}

pub fn allocate_linfinity(
    tau_c: [f64; 3],
    a_pinv: &DMatrix<f64>,
    null_basis: &Matrix<f64, Dyn, Dyn, impl Storage<f64, Dyn, Dyn>>,
    null_proj: &DMatrix<f64>,
    u_0: &[f64],
    max_torque: &[f64],
) -> Vec<f64> {
    let n_w = a_pinv.nrows();
    let mut u_base: Scratch<f64, MAX_INLINE> = scratch(0.0, n_w);
    for i in 0..n_w {
        u_base[i] =
            a_pinv[(i, 0)] * tau_c[0] + a_pinv[(i, 1)] * tau_c[1] + a_pinv[(i, 2)] * tau_c[2];
    }

    let r = null_basis.ncols();
    if r == 0 {
        return saturate_wheels(u_base.to_vec(), max_torque);
    }

    let mut u = if r == 1 {
        let mut best_u = u_base.clone();
        let mut best_max = best_u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        for i in 0..n_w {
            for j in (i + 1)..n_w {
                for sgn in [1.0, -1.0] {
                    let denom = null_basis[(i, 0)] - sgn * null_basis[(j, 0)];
                    if denom.abs() > 1e-12 {
                        let z = -(u_base[i] - sgn * u_base[j]) / denom;
                        let mut cand_max = 0.0_f64;
                        for k in 0..n_w {
                            let a = (u_base[k] + z * null_basis[(k, 0)]).abs();
                            if a > cand_max {
                                cand_max = a;
                            }
                        }
                        if cand_max < best_max {
                            best_max = cand_max;
                            for k in 0..n_w {
                                best_u[k] = u_base[k] + z * null_basis[(k, 0)];
                            }
                        }
                    }
                }
            }
        }
        best_u
    } else {
        let mut z: Scratch<f64, MAX_INLINE> = scratch(0.0, r);
        let mut u = u_base.clone();
        let mut best_u = u_base.clone();
        let mut best_max = best_u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let mut g: Scratch<f64, MAX_INLINE> = scratch(0.0, r);
        for it in 0..40 {
            let mut k_max = 0;
            let mut u_max = u[0].abs();
            for (i, &val) in u.iter().enumerate().skip(1) {
                let a = val.abs();
                if a > u_max {
                    u_max = a;
                    k_max = i;
                }
            }
            if u_max < best_max {
                best_max = u_max;
                best_u.copy_from_slice(&u);
            }
            let sgn = if u[k_max] >= 0.0 { 1.0 } else { -1.0 };
            let mut g_sq = 0.0;
            for c in 0..r {
                g[c] = sgn * null_basis[(k_max, c)];
                g_sq += g[c] * g[c];
            }
            let g_norm = g_sq.sqrt();
            if g_norm <= 1e-12 {
                break;
            }
            let step = (0.4 * best_max / ((it + 1) as f64).sqrt()) / g_norm;
            for c in 0..r {
                z[c] -= step * g[c];
            }
            for i in 0..n_w {
                let mut val = u_base[i];
                for c in 0..r {
                    val += null_basis[(i, c)] * z[c];
                }
                u[i] = val;
            }
        }
        best_u
    };

    if u.iter().zip(max_torque).any(|(v, limit)| v.abs() > *limit) {
        recover_bounded(&mut u, &u_base, a_pinv, null_proj, max_torque);
    }
    let mut u_null: Scratch<f64, MAX_INLINE> = scratch(0.0, n_w);
    for i in 0..n_w {
        let mut val = 0.0;
        for j in 0..u_0.len() {
            val += null_proj[(i, j)] * u_0[j];
        }
        u_null[i] = val;
    }
    apply_nullspace_desaturation(&u, &u_null, max_torque)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LInfinityAllocator;

impl Allocator for LInfinityAllocator {
    fn kind(&self) -> i32 {
        ALLOC_LINFINITY
    }
}
