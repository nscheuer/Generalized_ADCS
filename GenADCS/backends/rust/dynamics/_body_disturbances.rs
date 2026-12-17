//! Body-frame noise shared by standalone models and propagation.

/// Per-axis means, lower bounds and upper bounds, in that order.
pub type Profile = [[f64; 3]; 3];

/// Shift and clip the Gaussian perturbation before adding it to the load.
pub fn body_load(
    mut nominal: [f64; 3],
    factor: [[f64; 3]; 3],
    seed: u64,
    tick: u64,
    stream: u32,
    profile: Option<&Profile>,
) -> [f64; 3] {
    if factor.iter().flatten().all(|v| *v == 0.0) {
        return nominal;
    }
    let z = philox_native::philox::standard_normals(seed, tick, stream, 3);
    for (i, row) in factor.iter().enumerate() {
        let draw = row[0] * z[0] + row[1] * z[1] + row[2] * z[2];
        nominal[i] += match profile {
            Some([mean, lower, upper]) => (draw + mean[i]).max(lower[i]).min(upper[i]),
            None => draw,
        };
    }
    nominal
}
