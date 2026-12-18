use pyo3::prelude::*;

use super::censored_measurement;

/// Return (expected, variance, p_unclipped, p_low, p_high) of clip(u, lower, upper) for a normal u
/// with the given mean and variance. A limit may be infinite.
#[pyfunction]
fn censored_gaussian_moments(
    mean: f64,
    variance: f64,
    lower: f64,
    upper: f64,
) -> (f64, f64, f64, f64, f64) {
    let m = censored_measurement::censored_gaussian_moments(mean, variance, lower, upper);
    (m.expected, m.variance, m.p_unclipped, m.p_low, m.p_high)
}

/// Return the Kalman update terms (expected, slope, noise) for the reading y = clip(max(u, lower) +
/// v, floor, ceiling), where u is normal with the given mean and variance and v is sensor noise
/// with noise_variance. expected is the predicted reading, slope scales the measurement Jacobian
/// (between 0 and 1) and noise replaces the sensor noise variance. A limit may be infinite.
#[pyfunction]
fn censored_measurement_terms(
    mean: f64,
    variance: f64,
    noise_variance: f64,
    lower: f64,
    floor: f64,
    ceiling: f64,
) -> (f64, f64, f64) {
    let t = censored_measurement::censored_measurement_terms(
        mean,
        variance,
        noise_variance,
        lower,
        floor,
        ceiling,
    );
    (t.expected, t.slope, t.noise)
}

/// Return (expected, slope, noise) as censored_measurement_terms for one reading, with the step of
/// the prediction bounded. u lies between least and greatest, and a reading well inside the limits
/// moves the prediction no further than the unclipped Kalman step.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn censored_measurement_update(
    reading: f64,
    mean: f64,
    variance: f64,
    noise_variance: f64,
    lower: f64,
    floor: f64,
    ceiling: f64,
    least: f64,
    greatest: f64,
) -> (f64, f64, f64) {
    let t = censored_measurement::censored_measurement_update(
        reading,
        mean,
        variance,
        noise_variance,
        lower,
        floor,
        ceiling,
        least,
        greatest,
    );
    (t.expected, t.slope, t.noise)
}

/// Return the mean and variance of u given that u is at least lower, for a normal u with the given
/// mean and variance.
#[pyfunction]
fn truncated_gaussian_moments(mean: f64, variance: f64, lower: f64) -> (f64, f64) {
    let m = censored_measurement::truncated_gaussian_moments(mean, variance, lower);
    (m.expected, m.variance)
}

/// Return the mean and variance of u after a reading that did not arrive, when the sensor reports
/// only while u is below lower. u is normal with the given mean and variance; the returned variance
/// can exceed the input when lower is far above the mean.
#[pyfunction]
fn non_detection_moments(mean: f64, variance: f64, lower: f64) -> (f64, f64) {
    let m = censored_measurement::non_detection_moments(mean, variance, lower);
    (m.expected, m.variance)
}

pub fn register(module: &PyModule) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(censored_gaussian_moments, module)?)?;
    module.add_function(wrap_pyfunction!(censored_measurement_terms, module)?)?;
    module.add_function(wrap_pyfunction!(censored_measurement_update, module)?)?;
    module.add_function(wrap_pyfunction!(truncated_gaussian_moments, module)?)?;
    module.add_function(wrap_pyfunction!(non_detection_moments, module)?)
}
