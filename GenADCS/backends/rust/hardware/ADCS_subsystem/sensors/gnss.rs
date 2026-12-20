//! Rust-native six-channel inertial GNSS model.
use super::bias_model;
use super::kernels;
use super::kernels::MeasurementNoise;
use super::noise_stream::NoiseStream;
use bias_native::bias::Bias;

pub struct GNSS {
    pub(super) noise_stream: NoiseStream,
    pub noise: Vec<Vec<f64>>,
    pub noise_cholesky: [[f64; 6]; 6],
    pub bias: [f64; 6],
    pub bias_model: Bias,
    pub enabled: bool,
    pub estimate_bias: bool,
}

impl GNSS {
    /// Select the device seed and restart only the measurement counter.
    /// Use distinct seeds for independent streams. Simulation draws are unaffected.
    pub fn reset_noise_seed(&mut self, seed: u64) {
        self.noise_stream.reset(seed);
    }

    pub fn new(noise: &[Vec<f64>], bias: &[f64]) -> Result<Self, &'static str> {
        if noise.len() != 6 || noise.iter().any(|r| r.len() != 6) || bias.len() != 6 {
            return Err("noise must be 6x6 and bias must have 6 components");
        }
        kernels::require_symmetric(6, |i, j| noise[i][j])?;
        let mut l = [[0.; 6]; 6];
        for i in 0..6 {
            for j in 0..=i {
                let mut x = noise[i][j];
                for k in 0..j {
                    x -= l[i][k] * l[j][k]
                }
                if i == j {
                    if !x.is_finite() || x <= 0. {
                        return Err("noise covariance must be positive definite");
                    }
                    l[i][j] = x.sqrt()
                } else {
                    l[i][j] = x / l[j][j]
                }
            }
        }
        let bias: [f64; 6] = std::array::from_fn(|i| bias[i]);
        Ok(Self {
            noise_stream: NoiseStream::new(super::noise_stream::GNSS),
            noise: noise.to_vec(),
            noise_cholesky: l,
            bias,
            bias_model: bias_model::constant(bias),
            enabled: true,
            estimate_bias: false,
        })
    }
    /// Replace the constant bias by a model (drift, random walk, bounds, scale
    /// factor). A scalar model is repeated per axis; `bias` becomes its value.
    pub fn set_bias_model(&mut self, model: &Bias) -> Result<(), String> {
        let (owned, bias) = bias_model::adopt::<6>(model, "GNSS")?;
        self.bias_model = owned;
        self.bias = bias;
        Ok(())
    }
    /// Advance `bias` by the model over `elapsed_seconds`. Without a draw the
    /// sensor's Philox bias stream is used.
    pub fn advance_bias(
        &mut self,
        elapsed_seconds: f64,
        standard_normal_draw: Option<&[f64]>,
    ) -> Result<(), String> {
        let mut bias = self.bias;
        bias_model::advance_with_key(
            &mut self.bias_model,
            &mut bias,
            elapsed_seconds,
            standard_normal_draw,
            self.noise_stream.bias_key(),
        )?;
        self.bias = bias;
        Ok(())
    }
    /// Current bias plus the scale-factor error of the ideal position and velocity.
    fn effective_bias(&self, p: [f64; 3], v: [f64; 3]) -> Vec<f64> {
        bias_model::effective(&self.bias_model, self.bias, || {
            [p[0], p[1], p[2], v[0], v[1], v[2]]
        })
        .to_vec()
    }
    pub fn noiseless_biasfree_measurement(&self, p: [f64; 3], v: [f64; 3]) -> [f64; 6] {
        self.measure(p, v, false, MeasurementNoise::Off)
    }
    pub fn noiseless_biased_measurement(&self, p: [f64; 3], v: [f64; 3]) -> [f64; 6] {
        self.measure(p, v, true, MeasurementNoise::Off)
    }
    pub fn noisy_biasfree_measurement(&self, p: [f64; 3], v: [f64; 3]) -> [f64; 6] {
        self.measure(
            p,
            v,
            false,
            MeasurementNoise::Draw(self.noise_stream.next()),
        )
    }
    pub fn noisy_biased_measurement(&self, p: [f64; 3], v: [f64; 3]) -> [f64; 6] {
        self.measure(p, v, true, MeasurementNoise::Draw(self.noise_stream.next()))
    }
    fn measure(
        &self,
        p: [f64; 3],
        v: [f64; 3],
        bias: bool,
        noise: MeasurementNoise<[f64; 6]>,
    ) -> [f64; 6] {
        let out = kernels::gnss_measurement(
            p,
            v,
            self.effective_bias(p, v),
            self.noise_cholesky,
            bias,
            noise,
        );
        std::array::from_fn(|i| out[i])
    }
    pub fn jacobian_relative_quaternion(&self) -> [[f64; 3]; 6] {
        [[0.; 3]; 6]
    }
    pub fn jacobian_relative_mrp(&self) -> [[f64; 3]; 6] {
        [[0.; 3]; 6]
    }
    pub fn jacobian_relative_angle_vector(&self) -> [[f64; 3]; 6] {
        [[0.; 3]; 6]
    }
    pub fn jacobian_position(&self) -> [[f64; 3]; 6] {
        std::array::from_fn(|i| std::array::from_fn(|j| if i < 3 && i == j { 1. } else { 0. }))
    }
    pub fn jacobian_velocity(&self) -> [[f64; 3]; 6] {
        std::array::from_fn(|i| std::array::from_fn(|j| if i >= 3 && i - 3 == j { 1. } else { 0. }))
    }
    pub fn jacobian_bias(&self) -> [[f64; 6]; 6] {
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1. } else { 0. }))
    }
    pub fn availability(&self) -> bool {
        self.enabled
    }
}
