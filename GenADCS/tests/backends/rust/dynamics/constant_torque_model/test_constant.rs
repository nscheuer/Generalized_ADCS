// Constant-torque kernel: the noise-free value, the composition with the
// Philox draw, and the statistics of the per-step noise. No Python.
use crate::constant_torque_model::{constant_torque as kernel, DISTURBANCE_STREAM};

const ZERO: [[f64; 3]; 3] = [[0.; 3]; 3];

#[test]
fn noise_free_torque_is_returned_exactly() {
    let torque = [1e-6, -2e-6, 3e-6];
    assert_eq!(kernel(torque, ZERO, 7, 0, DISTURBANCE_STREAM), torque);
    assert_eq!(kernel(torque, ZERO, 7, 12345, DISTURBANCE_STREAM), torque);
    assert_eq!(DISTURBANCE_STREAM, 0x6000_0000);
}

#[test]
fn noisy_torque_adds_factor_times_philox_draw() {
    let torque = [1e-6, -2e-6, 3e-6];
    let factor = [[1e-7, 0., 0.], [2e-8, 3e-7, 0.], [-1e-8, 4e-8, 5e-7]];
    let z = philox_native::philox::standard_normals(42, 9, 0x6000_0000, 3);
    let mut expected = torque;
    for r in 0..3 {
        expected[r] += factor[r][0] * z[0] + factor[r][1] * z[1] + factor[r][2] * z[2];
    }
    assert_eq!(kernel(torque, factor, 42, 9, DISTURBANCE_STREAM), expected);
    assert_ne!(kernel(torque, factor, 42, 9, DISTURBANCE_STREAM + 1), expected);
    assert_ne!(kernel(torque, factor, 42, 10, DISTURBANCE_STREAM), expected);
    assert_ne!(kernel(torque, factor, 43, 9, DISTURBANCE_STREAM), expected);
}

#[test]
fn per_step_noise_statistics() {
    let sigma = 2e-6;
    let factor = [[sigma, 0., 0.], [0., sigma, 0.], [0., 0., sigma]];
    let n = 20_000usize;
    let draws: Vec<[f64; 3]> = (0..n as u64)
        .map(|tick| kernel([0.; 3], factor, 3, tick, DISTURBANCE_STREAM))
        .collect();
    let nf = n as f64;
    for axis in 0..3 {
        let mean = draws.iter().map(|d| d[axis]).sum::<f64>() / nf;
        let var = draws.iter().map(|d| (d[axis] - mean).powi(2)).sum::<f64>() / (nf - 1.);
        let lag = (1..n)
            .map(|i| (draws[i][axis] - mean) * (draws[i - 1][axis] - mean))
            .sum::<f64>()
            / ((nf - 1.) * var);
        assert!(mean.abs() < 4. * sigma / nf.sqrt());
        assert!((var.sqrt() / sigma - 1.).abs() < 4. / (2. * nf).sqrt());
        assert!(lag.abs() < 4. / nf.sqrt());
    }
}
