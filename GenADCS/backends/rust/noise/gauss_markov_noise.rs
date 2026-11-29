/// Configuration for first-order Gauss-Markov noise.
///
/// This mirrors the Python dataclass: it stores the standard deviation and
/// correlation time, while time evolution is performed by simulation code.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussMarkovNoise {
    /// Steady-state standard deviation.
    pub standard_deviation: f64,
    /// Correlation time constant in seconds.
    pub correlation_time: f64,
}

impl GaussMarkovNoise {
    /// Construct a `GaussMarkovNoise` configuration.
    pub fn new(standard_deviation: f64, correlation_time: f64) -> Self {
        Self {
            standard_deviation,
            correlation_time,
        }
    }
}
