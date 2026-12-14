// Allow roundoff in a step interval and its product with a tick index.
pub(crate) const GRID_RTOL: f64 = 4.0 * f64::EPSILON;

pub(crate) fn time_reached(now: f64, deadline: f64) -> bool {
    now >= deadline || deadline - now <= GRID_RTOL * now.abs()
}

// Keep the final tick when binary rounding puts tf / dt just below it.
#[allow(dead_code)] // The hardware crates include only the deadline check.
pub(crate) fn split_duration(tf: f64, dt: f64) -> (usize, f64) {
    let steps = tf / dt;
    let nearest = steps.round();
    if (tf - nearest * dt).abs() <= GRID_RTOL * tf {
        return (nearest as usize, 0.0);
    }
    let full = steps.floor() as usize;
    (full, tf - full as f64 * dt)
}
