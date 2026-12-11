use pyo3::prelude::*;

use super::censored_measurement;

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

#[pyfunction]
fn truncated_gaussian_moments(mean: f64, variance: f64, lower: f64) -> (f64, f64) {
    let m = censored_measurement::truncated_gaussian_moments(mean, variance, lower);
    (m.expected, m.variance)
}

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
