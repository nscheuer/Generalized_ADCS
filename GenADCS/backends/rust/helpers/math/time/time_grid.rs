// Grid times are elapsed seconds from the start of the run.
// See docs/source/CONVENTIONS.md.

// Allow roundoff in a step interval and its product with a tick index.
pub(crate) const GRID_RTOL: f64 = 4.0 * f64::EPSILON;

pub(crate) fn time_reached(now: f64, deadline: f64) -> bool {
    now >= deadline || deadline - now <= GRID_RTOL * now.abs()
}

// Keep the final tick when binary rounding puts tf / dt just below it.
#[allow(dead_code)] // Only the solvers split a duration.
pub(crate) fn split_duration(tf: f64, dt: f64) -> (usize, f64) {
    let steps = tf / dt;
    let nearest = steps.round();
    if (tf - nearest * dt).abs() <= GRID_RTOL * tf {
        return (nearest as usize, 0.0);
    }
    let full = steps.floor() as usize;
    (full, tf - full as f64 * dt)
}

// Stable timeline sorts must treat -0.0 and +0.0 as the same instant.
// total_cmp alone would put a later -0.0 command ahead of an earlier +0.0.
#[allow(dead_code)] // Only the hardware crates sort mission timelines.
pub(crate) fn compare_times(a: f64, b: f64) -> std::cmp::Ordering {
    if a == b {
        std::cmp::Ordering::Equal
    } else {
        a.total_cmp(&b)
    }
}
