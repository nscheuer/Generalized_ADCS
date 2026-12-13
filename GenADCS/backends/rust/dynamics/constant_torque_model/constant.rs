//! Constant body-frame torque with optional per-step Gaussian noise.
//!
//! The torque enters Euler's equation. Reference: F. L. Markley and
//! J. L. Crassidis, Fundamentals of Spacecraft Attitude Determination and
//! Control, Springer, 2014, ch. 3, doi:10.1007/978-1-4939-0802-8.

/// First Philox stream of the constant-torque and body-fixed force models.
/// Model `k` (body-fixed forces first, then constant torques) uses
/// `DISTURBANCE_STREAM + k`.
pub const DISTURBANCE_STREAM: u32 = 0x6000_0000;

/// Return the constant torque plus its noise, held over plant step `tick`.
///
/// The result is `torque_b + L z` in body coordinates [N m], where `L` is
/// `noise_factor_b` and `z` three standard normals from Philox stream
/// `stream` at `tick`. A zero `L` returns `torque_b` without a draw.
pub fn constant_torque(
    torque_b: [f64; 3],
    noise_factor_b: [[f64; 3]; 3],
    seed: u64,
    tick: u64,
    stream: u32,
) -> [f64; 3] {
    if noise_factor_b.iter().flatten().all(|v| *v == 0.0) {
        return torque_b;
    }
    let z = philox_native::philox::standard_normals(seed, tick, stream, 3);
    let mut torque = torque_b;
    for (row, value) in torque.iter_mut().enumerate() {
        *value += noise_factor_b[row][0] * z[0]
            + noise_factor_b[row][1] * z[1]
            + noise_factor_b[row][2] * z[2];
    }
    torque
}
