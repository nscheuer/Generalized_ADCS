//! Rust-native independent Gaussian white noise.

/// Independent zero-mean Gaussian white noise model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianWhiteNoise {
    /// Standard deviation of each independent component.
    pub standard_deviation: f64,
    /// Seed of this object's standalone draws, zero by default as in Python.
    pub seed: u64,
    /// Number of standalone draws taken since the seed was set.
    pub tick: u64,
}
impl GaussianWhiteNoise {
    /// Construct a `GaussianWhiteNoise` model with a finite non-negative `standard_deviation`.
    pub fn new(standard_deviation: f64) -> Result<Self, &'static str> {
        if !standard_deviation.is_finite() || standard_deviation < 0. {
            return Err("standard_deviation must be finite and non-negative");
        }
        Ok(Self {
            standard_deviation,
            seed: 0,
            tick: 0,
        })
    }
    /// Set the seed and restart this object's standalone draws at tick zero.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.tick = 0;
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
    /// Apply independent Gaussian white noise to `value` and advance this object's draw counter.
    ///
    /// The draws are those of `Noise` with covariance `sigma^2 I` and the same seed.
    pub fn apply(&mut self, value: &[f64], _dt: f64) -> Vec<f64> {
        let z =
            philox_native::philox::standard_normals(self.seed, self.tick, 0x4000_0000, value.len());
        self.tick += 1;
        value
            .iter()
            .zip(z)
            .map(|(v, n)| v + self.standard_deviation * n)
            .collect()
    }
}
