//! Native specific-force accelerometer.
use super::kernels::MeasurementNoise;
use super::noise_stream::NoiseStream;
use super::{bias_model, kernels as k, Sensor};

#[derive(Clone, Debug, PartialEq)]
pub struct Accelerometer {
    pub(super) noise_stream: NoiseStream,
    pub sensor: Sensor,
    pub noise_cholesky: k::Mat3,
}

impl Accelerometer {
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
            noise_stream: NoiseStream::new(super::noise_stream::ACCELEROMETER),
            sensor,
            noise_cholesky: l,
        })
    }
    /// Replace the constant bias by a model (drift, random walk, bounds, scale
    /// factor). A scalar model is repeated per axis; `bias` becomes its value.
    pub fn set_bias_model(&mut self, model: &bias_native::bias::Bias) -> Result<(), String> {
        self.sensor.set_bias_model(model, "Accelerometer")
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
    /// Specific force in body axes.
    fn force(&self, a: [f64; 3], g: [f64; 3], attitude: [f64; 4]) -> [f64; 3] {
        k::rotate(attitude, std::array::from_fn(|i| a[i] - g[i]))
    }
    /// Body-frame attitude-error Jacobian with the mounting applied.
    fn mounted(&self, body_jacobian: k::Mat3) -> k::Mat3 {
        k::mounted_jacobian(
            self.sensor.orientation,
            self.sensor.misalignment,
            body_jacobian,
        )
    }
    pub fn noiseless_biasfree_measurement(
        &self,
        a: [f64; 3],
        g: [f64; 3],
        attitude: [f64; 4],
    ) -> [f64; 3] {
        self.measure(a, g, attitude, false, MeasurementNoise::Off)
    }
    pub fn noiseless_biased_measurement(
        &self,
        a: [f64; 3],
        g: [f64; 3],
        attitude: [f64; 4],
    ) -> [f64; 3] {
        self.measure(a, g, attitude, true, MeasurementNoise::Off)
    }
    pub fn noisy_biasfree_measurement(
        &self,
        a: [f64; 3],
        g: [f64; 3],
        attitude: [f64; 4],
    ) -> [f64; 3] {
        self.measure(
            a,
            g,
            attitude,
            false,
            MeasurementNoise::Draw(self.noise_stream.next()),
        )
    }
    pub fn noisy_biased_measurement(
        &self,
        a: [f64; 3],
        g: [f64; 3],
        attitude: [f64; 4],
    ) -> [f64; 3] {
        self.measure(
            a,
            g,
            attitude,
            true,
            MeasurementNoise::Draw(self.noise_stream.next()),
        )
    }
    fn measure(
        &self,
        a: [f64; 3],
        g: [f64; 3],
        attitude: [f64; 4],
        with_bias: bool,
        noise: MeasurementNoise<[f64; 3]>,
    ) -> [f64; 3] {
        let v = std::array::from_fn(|i| a[i] - g[i]);
        let bias = if with_bias {
            bias_model::effective(&self.sensor.bias_model, self.sensor.bias, || {
                k::vector_measurement(
                    v,
                    attitude,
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
        k::vector_measurement(
            v,
            attitude,
            self.sensor.orientation,
            self.sensor.misalignment,
            bias,
            self.noise_cholesky,
            self.sensor.saturation_value,
            with_bias,
            noise,
        )
    }
    pub fn jacobian_relative_quaternion(
        &self,
        a: [f64; 3],
        g: [f64; 3],
        attitude: [f64; 4],
        delta: [f64; 4],
    ) -> k::Mat3 {
        self.mounted(k::attitude_vector_jacobian_quaternion(
            self.force(a, g, attitude),
            delta,
        ))
    }
    pub fn jacobian_relative_mrp(
        &self,
        a: [f64; 3],
        g: [f64; 3],
        attitude: [f64; 4],
        delta: [f64; 3],
    ) -> k::Mat3 {
        self.mounted(k::attitude_vector_jacobian_mrp(
            self.force(a, g, attitude),
            delta,
        ))
    }
    pub fn jacobian_relative_angle_vector(
        &self,
        a: [f64; 3],
        g: [f64; 3],
        attitude: [f64; 4],
        delta: [f64; 3],
    ) -> k::Mat3 {
        self.mounted(k::attitude_vector_jacobian_angle(
            self.force(a, g, attitude),
            delta,
        ))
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

