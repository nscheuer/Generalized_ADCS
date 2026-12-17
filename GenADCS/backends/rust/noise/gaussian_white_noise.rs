//! Rust-native independent Gaussian white noise.
use std::sync::atomic::{AtomicU64, Ordering};

/// Independent zero-mean Gaussian white noise model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianWhiteNoise {
    /// Standard deviation of each independent component.
    pub standard_deviation: f64,
}
impl GaussianWhiteNoise {
    /// Construct a `GaussianWhiteNoise` model with a finite non-negative `standard_deviation`.
    pub fn new(standard_deviation: f64) -> Result<Self, &'static str> {
        if !standard_deviation.is_finite() || standard_deviation < 0. {
            return Err("standard_deviation must be finite and non-negative");
        }
        Ok(Self { standard_deviation })
    }
    /// Apply white Gaussian noise to `value` using an explicit standard normal `draw`.
    pub fn apply_with_draw(&self, value: &[f64], draw: &[f64]) -> Result<Vec<f64>, &'static str> {
        if value.len() != draw.len() {
            return Err("draw length must match value length");
        }
        Ok(value
            .iter()
            .zip(draw)
            .map(|(v, z)| v + self.standard_deviation * z)
            .collect())
    }
    /// Apply independent Gaussian white noise to `value` using an internal tick counter.
    pub fn apply(&self, value: &[f64], _dt: f64) -> Vec<f64> {
        static TICK: AtomicU64 = AtomicU64::new(0);
        let tick = TICK.fetch_add(1, Ordering::Relaxed);
        // Use a distinct stream from Noise even at the same tick.
        let z = philox_native::philox::standard_normals(0, tick, 0x4000_0001, value.len());
        value
            .iter()
            .zip(z)
            .map(|(v, n)| v + self.standard_deviation * n)
            .collect()
    }
}
