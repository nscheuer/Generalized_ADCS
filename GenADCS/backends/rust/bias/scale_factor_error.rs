/// Multiplicative scale-factor error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleFactorError {
    pub fraction: f64,
}

impl ScaleFactorError {
    pub fn new(fraction: f64) -> Result<Self, &'static str> {
        if !fraction.is_finite() || !(fraction > -1.0) {
            return Err("scale-factor fraction must be finite and greater than -1");
        }
        Ok(Self { fraction })
    }

    /// The model record a `length`-output sensor owns: the sensor reads
    /// `(1 + fraction)` times the ideal value on every axis.
    pub fn to_bias(&self, length: usize) -> super::bias::Bias {
        super::bias::Bias::scalar(0.0, 0.0)
            .with_scale_factor_error(vec![self.fraction])
            .and_then(|model| model.broadcast_to(length, "sensor"))
            .expect("a scalar model broadcasts to any length")
    }

    pub fn apply(&self, values: &[f64]) -> Vec<f64> {
        values
            .iter()
            .map(|value| value * (1.0 + self.fraction))
            .collect()
    }
}
