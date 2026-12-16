use nalgebra::DMatrix;

use super::allocator::{apply_nullspace_desaturation, check_nullspace_sizes, Allocator, ALLOC_L2};

/// Check the `allocate_l2` input sizes; the kernel itself indexes unchecked.
pub fn check_l2_sizes(
    a_pinv: &DMatrix<f64>,
    null_proj: &DMatrix<f64>,
    u_0: &[f64],
    max_torque: &[f64],
) -> Result<(), String> {
    if a_pinv.ncols() != 3 {
        return Err("a_pinv must have 3 columns".to_string());
    }
    check_nullspace_sizes(a_pinv.nrows(), null_proj, u_0, max_torque)
}

fn control_torque(a_pinv: &DMatrix<f64>, tau_c: [f64; 3], i: usize) -> f64 {
    a_pinv[(i, 0)] * tau_c[0] + a_pinv[(i, 1)] * tau_c[1] + a_pinv[(i, 2)] * tau_c[2]
}

/// With no desaturation request the null-space correction is zero.
pub(crate) fn allocate_l2_control(
    tau_c: [f64; 3],
    a_pinv: &DMatrix<f64>,
    max_torque: &[f64],
    commands: &mut [f64],
) {
    assert_eq!(a_pinv.nrows(), commands.len());
    for (i, command) in commands.iter_mut().enumerate() {
        *command = control_torque(a_pinv, tau_c, i) + 0.0;
    }
    super::allocator::saturate_in_place(commands, max_torque);
}

pub fn allocate_l2(
    tau_c: [f64; 3],
    a_pinv: &DMatrix<f64>,
    null_proj: &DMatrix<f64>,
    u_0: &[f64],
    max_torque: &[f64],
) -> Vec<f64> {
    let n_w = a_pinv.nrows();
    let mut u_ctrl = vec![0.0; n_w];
    let mut u_null = vec![0.0; n_w];
    for i in 0..n_w {
        u_ctrl[i] = control_torque(a_pinv, tau_c, i);
        let mut null_val = 0.0;
        for j in 0..u_0.len() {
            null_val += null_proj[(i, j)] * u_0[j];
        }
        u_null[i] = null_val;
    }
    apply_nullspace_desaturation(&u_ctrl, &u_null, max_torque)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct L2Allocator;

impl Allocator for L2Allocator {
    fn kind(&self) -> i32 {
        ALLOC_L2
    }
}
