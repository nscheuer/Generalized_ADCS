//! Uncommanded body-fixed force, such as a leak or outgassing.
//!
//! The torque about the center of mass is `r x F`. Reference: F. L. Markley
//! and J. L. Crassidis, Fundamentals of Spacecraft Attitude Determination and
//! Control, Springer, 2014, ch. 3, doi:10.1007/978-1-4939-0802-8.

/// Return the body-frame force plus its noise, held over plant step `tick`.
///
/// The result is `force_b + L z` [N], where `L` is `noise_factor_b` and `z`
/// three standard normals from Philox stream `stream` at `tick`. A zero `L`
/// returns `force_b` without a draw.
pub fn body_fixed_force_body(
    force_b: [f64; 3],
    noise_factor_b: [[f64; 3]; 3],
    seed: u64,
    tick: u64,
    stream: u32,
) -> [f64; 3] {
    if noise_factor_b.iter().flatten().all(|v| *v == 0.0) {
        return force_b;
    }
    let z = philox_native::philox::standard_normals(seed, tick, stream, 3);
    let mut force = force_b;
    for (row, value) in force.iter_mut().enumerate() {
        *value += noise_factor_b[row][0] * z[0]
            + noise_factor_b[row][1] * z[1]
            + noise_factor_b[row][2] * z[2];
    }
    force
}

/// Return the inertial force [N] and the body torque `arm_b x F` [N m].
///
/// `q_b_from_i` transforms inertial to body coordinates; `arm_b` is the point
/// of application minus the center of mass in body coordinates [m].
pub fn body_fixed_force(
    q_b_from_i: [f64; 4],
    force_b: [f64; 3],
    arm_b: [f64; 3],
    noise_factor_b: [[f64; 3]; 3],
    seed: u64,
    tick: u64,
    stream: u32,
) -> ([f64; 3], [f64; 3]) {
    let body = body_fixed_force_body(force_b, noise_factor_b, seed, tick, stream);
    let [w, x, y, z] = q_b_from_i;
    // Body-from-inertial rotation; its transpose maps body to inertial.
    let r = [
        [w * w + x * x - y * y - z * z, 2. * (x * y - w * z), 2. * (x * z + w * y)],
        [2. * (x * y + w * z), w * w - x * x + y * y - z * z, 2. * (y * z - w * x)],
        [2. * (x * z - w * y), 2. * (y * z + w * x), w * w - x * x - y * y + z * z],
    ];
    let inertial = [
        r[0][0] * body[0] + r[1][0] * body[1] + r[2][0] * body[2],
        r[0][1] * body[0] + r[1][1] * body[1] + r[2][1] * body[2],
        r[0][2] * body[0] + r[1][2] * body[1] + r[2][2] * body[2],
    ];
    let torque = [
        arm_b[1] * body[2] - arm_b[2] * body[1],
        arm_b[2] * body[0] - arm_b[0] * body[2],
        arm_b[0] * body[1] - arm_b[1] * body[0],
    ];
    (inertial, torque)
}
