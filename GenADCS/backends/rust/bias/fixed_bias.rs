/// Constant additive bias applied to a measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedBias {
    /// Constant scalar bias value.
    pub value: f64,
}

impl FixedBias {
    /// Construct a new `FixedBias`, returning an error if `value` is not finite.
    pub fn new(value: f64) -> Result<Self, &'static str> {
        if !value.is_finite() {
            return Err("fixed bias must be finite");
        }
        Ok(Self { value })
    }

    /// The model record a `length`-output sensor owns: a constant bias on every axis.
    pub fn to_bias(&self, length: usize) -> super::bias::Bias {
        super::bias::Bias::scalar(self.value, 0.0)
            .broadcast_to(length, "sensor")
            .expect("a scalar model broadcasts to any length")
    }

    /// Add the constant bias to each element of `values`.
    pub fn apply(&self, values: &[f64]) -> Vec<f64> {
        values.iter().map(|value| value + self.value).collect()
    }
}
