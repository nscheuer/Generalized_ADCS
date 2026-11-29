/// Configuration for bounded-step quantization noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantizationNoise {
    /// Quantization step size.
    pub step_size: f64,
}

impl QuantizationNoise {
    /// Construct a `QuantizationNoise` configuration with a finite non-negative `step_size`.
    pub fn new(step_size: f64) -> Result<Self, &'static str> {
        if !step_size.is_finite() || step_size < 0.0 {
            return Err("step_size must be finite and non-negative");
        }
        Ok(Self { step_size })
    }
}
