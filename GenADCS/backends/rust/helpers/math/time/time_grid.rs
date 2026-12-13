// Allow roundoff in a step interval and its product with a tick index.
pub(crate) const GRID_RTOL: f64 = 4.0 * f64::EPSILON;

pub(crate) fn time_reached(now: f64, deadline: f64) -> bool {
    now >= deadline || deadline - now <= GRID_RTOL * now.abs()
}
