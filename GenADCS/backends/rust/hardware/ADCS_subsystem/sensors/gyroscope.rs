//! Native three-axis gyroscope.
use super::kernels::MeasurementNoise;
use super::noise_stream::NoiseStream;
use super::{bias_model, kernels as k, Sensor};

#[derive(Clone, Debug, PartialEq)]
pub struct Gyroscope {
    pub(super) noise_stream: NoiseStream,
    pub sensor: Sensor,
    pub noise_cholesky: k::Mat3,
}
impl Gyroscope {
    /// Select the device seed and restart only the measurement counter.
    /// Use distinct seeds for independent streams. Simulation draws are unaffected.
    pub fn reset_noise_seed(&mut self, seed: u64) {
        self.noise_stream.reset(seed);
    }

    pub fn new(
        position: &[f64],
        orientation: &[f64],
        misalignment: &[f64],
        saturation_value: f64,
        noise: &[Vec<f64>],
        bias: &[f64],
    ) -> Result<Self, &'static str> {
        let sensor = Sensor::new(
            position,
            orientation,
            misalignment,
            saturation_value,
            noise,
            bias,
        )?;
        let l = k::cholesky3(sensor.noise).ok_or("noise covariance must be positive definite")?;
        Ok(Self {
            noise_stream: NoiseStream::new(super::noise_stream::GYROSCOPE),
            sensor,
            noise_cholesky: l,
        })
    }
    /// Replace the constant bias by a model (drift, random walk, bounds, scale
    /// factor). A scalar model is repeated per axis; `bias` becomes its value.
    pub fn set_bias_model(&mut self, model: &bias_native::bias::Bias) -> Result<(), String> {
        self.sensor.set_bias_model(model, "Gyroscope")
    }
    /// Advance `bias` by the model over `elapsed_seconds`. Without a draw the
    /// sensor's Philox bias stream is used.
    pub fn advance_bias(
        &mut self,
        elapsed_seconds: f64,
        standard_normal_draw: Option<&[f64]>,
    ) -> Result<(), String> {
        bias_model::advance_with_key(
            &mut self.sensor.bias_model,
            &mut self.sensor.bias,
            elapsed_seconds,
            standard_normal_draw,
            self.noise_stream.bias_key(),
        )
    }
    pub fn noiseless_biasfree_measurement(&self, rate: [f64; 3]) -> [f64; 3] {
        self.measure(rate, false, MeasurementNoise::Off)
    }
    pub fn noiseless_biased_measurement(&self, rate: [f64; 3]) -> [f64; 3] {
        self.measure(rate, true, MeasurementNoise::Off)
    }
    pub fn noisy_biasfree_measurement(&self, rate: [f64; 3]) -> [f64; 3] {
        self.measure(
            rate,
            false,
            MeasurementNoise::Draw(self.noise_stream.next()),
        )
    }
    pub fn noisy_biased_measurement(&self, rate: [f64; 3]) -> [f64; 3] {
        self.measure(rate, true, MeasurementNoise::Draw(self.noise_stream.next()))
    }
    fn measure(
        &self,
        rate: [f64; 3],
        with_bias: bool,
        noise: MeasurementNoise<[f64; 3]>,
    ) -> [f64; 3] {
        let bias = if with_bias {
            bias_model::effective(&self.sensor.bias_model, self.sensor.bias, || {
                k::rate_measurement(
                    rate,
                    self.sensor.orientation,
                    self.sensor.misalignment,
                    self.sensor.bias,
                    self.noise_cholesky,
                    f64::INFINITY,
                    false,
                    MeasurementNoise::Off,
                )
            })
        } else {
            self.sensor.bias
        };
        k::rate_measurement(
            rate,
            self.sensor.orientation,
            self.sensor.misalignment,
            bias,
            self.noise_cholesky,
            self.sensor.saturation_value,
            with_bias,
            noise,
        )
    }
    /// Derivative of the ideal, unsaturated sensor rate with respect to body rate.
    pub fn jacobian_angular_velocity(&self) -> k::Mat3 {
        k::mounting(self.sensor.orientation, self.sensor.misalignment)
    }
    pub fn jacobian_bias(&self) -> k::Mat3 {
        identity3()
    }
    pub fn availability(&self) -> bool {
        self.sensor.availability()
    }
}
fn identity3() -> k::Mat3 {
    [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
}

