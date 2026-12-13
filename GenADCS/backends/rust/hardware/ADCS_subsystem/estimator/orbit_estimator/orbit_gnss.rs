//! GNSS pass-through orbit estimator (the 0.2.2 Orbit_GPS): the estimate is
//! the first enabled receiver's finite reading with that receiver's
//! covariance, held until the next reading.
use super::base::{OrbitEstimator, ORBIT_GNSS};

pub fn orbit_gnss(
    measurement_noise_frame: &str,
    record: Vec<String>,
) -> Result<OrbitEstimator, String> {
    OrbitEstimator::new(
        ORBIT_GNSS,
        [f64::NAN; 3],
        [f64::NAN; 3],
        [[f64::NAN; 6]; 6],
        [[0.0; 6]; 6],
        0,
        measurement_noise_frame,
        record,
        false,
    )
}
