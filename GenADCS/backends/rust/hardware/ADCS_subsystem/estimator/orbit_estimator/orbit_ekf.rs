//! Six-state GCRF orbit EKF (the 0.2.2 Orbit_EKF). Prediction is one RK4 step
//! of point mass (+ J2 when gravity_degree is 2) with the exact RK4 state
//! transition matrix and a discrete process noise added once per tick; the
//! first tick only updates. GNSS readings are direct measurements of [r, v]
//! with the Joseph-form update.
use super::base::{Mat6, OrbitEstimator, ORBIT_EKF};

#[allow(clippy::too_many_arguments)]
pub fn orbit_ekf(
    position: [f64; 3],
    velocity: [f64; 3],
    covariance: Mat6,
    process_noise: Mat6,
    gravity_degree: i32,
    measurement_noise_frame: &str,
    record: Vec<String>,
) -> Result<OrbitEstimator, String> {
    OrbitEstimator::new(
        ORBIT_EKF,
        position,
        velocity,
        covariance,
        process_noise,
        gravity_degree,
        measurement_noise_frame,
        record,
        true,
    )
}
