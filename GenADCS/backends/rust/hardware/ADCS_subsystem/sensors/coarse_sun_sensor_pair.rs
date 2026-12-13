//! Rust-native pair of opposed coarse Sun sensors (GenADCS 0.2.2's SunPair).

use super::bias_model;
use super::kernels::{self, Mat3, Vec3};
use bias_native::bias::Bias;

/// Two opposed photodiodes along one axis that give one signed reading
/// k (a . s) + b + noise, with k the gain of the lit hemisphere:
/// `sensitivity[0]` when a . s > 0, otherwise `sensitivity[1]`. Nothing is
/// clipped, there is no field of view and no saturation.
#[derive(Clone, Debug, PartialEq)]
pub struct CoarseSunSensorPair {
    pub position: Vec3,
    pub orientation: [f64; 4],
    pub misalignment: [f64; 4],
    pub axis: Vec3,
    pub sensitivity: [f64; 2],
    pub noise_variance: f64,
    pub noise_std: f64,
    pub bias: f64,
    pub bias_model: Bias,
    pub enabled: bool,
    pub estimate_bias: bool,
}

impl CoarseSunSensorPair {
    pub fn new(
        position: Vec3,
        orientation: [f64; 4],
        misalignment: [f64; 4],
        axis: Vec3,
        sensitivity: [f64; 2],
        noise_variance: f64,
        bias: f64,
    ) -> Result<Self, &'static str> {
        if sensitivity.iter().any(|&k| !k.is_finite() || k <= 0.) {
            return Err("sensitivity must be finite and positive");
        }
        if !noise_variance.is_finite() || noise_variance <= 0. {
            return Err("noise variance must be finite and positive");
        }
        Ok(Self {
            position,
            orientation: normalize(orientation)?,
            misalignment: normalize(misalignment)?,
            axis: normalize(axis)?,
            sensitivity,
            noise_variance,
            noise_std: noise_variance.sqrt(),
            bias,
            bias_model: bias_model::constant([bias]),
            enabled: true,
            estimate_bias: false,
        })
    }
    /// Replace the constant bias by a model (drift, random walk, bounds, scale
    /// factor); `bias` becomes its value.
    pub fn set_bias_model(&mut self, model: &Bias) -> Result<(), String> {
        let (owned, bias) = bias_model::adopt::<1>(model, "CoarseSunSensorPair")?;
        self.bias_model = owned;
        self.bias = bias[0];
        Ok(())
    }
    /// Advance `bias` by the model over `elapsed_seconds`. Without a draw the
    /// model's own Philox stream is used.
    pub fn advance_bias(
        &mut self,
        elapsed_seconds: f64,
        standard_normal_draw: Option<&[f64]>,
    ) -> Result<(), String> {
        let mut bias = [self.bias];
        bias_model::advance(
            &mut self.bias_model,
            &mut bias,
            elapsed_seconds,
            standard_normal_draw,
        )?;
        self.bias = bias[0];
        Ok(())
    }
    pub fn noiseless_biasfree_measurement(&self, sun: Vec3, attitude: [f64; 4]) -> f64 {
        self.measure(sun, attitude, false, false, None)
    }
    pub fn noiseless_biased_measurement(&self, sun: Vec3, attitude: [f64; 4]) -> f64 {
        self.measure(sun, attitude, true, false, None)
    }
    pub fn noisy_biasfree_measurement(&self, sun: Vec3, attitude: [f64; 4]) -> f64 {
        self.measure(sun, attitude, false, true, Some(next_noise()))
    }
    pub fn noisy_biased_measurement(&self, sun: Vec3, attitude: [f64; 4]) -> f64 {
        self.measure(sun, attitude, true, true, Some(next_noise()))
    }
    fn reading(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        bias: f64,
        noise: bool,
        draw: Option<f64>,
    ) -> f64 {
        kernels::sun_pair_measurement(
            sun,
            attitude,
            self.orientation,
            self.misalignment,
            self.axis,
            self.sensitivity[0],
            self.sensitivity[1],
            bias,
            self.noise_std,
            true,
            noise,
            draw,
        )
    }
    fn measure(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        bias: bool,
        noise: bool,
        draw: Option<f64>,
    ) -> f64 {
        let applied = if bias {
            bias_model::effective(&self.bias_model, [self.bias], || {
                [self.reading(sun, attitude, 0.0, false, None)]
            })[0]
        } else {
            0.0
        };
        self.reading(sun, attitude, applied, noise, draw)
    }
    pub fn jacobian_bias(&self) -> f64 {
        1.0
    }
    fn jacobian(&self, sun: Vec3, attitude: [f64; 4], delta: &[f64], kind: usize) -> Vec3 {
        kernels::sun_pair_attitude_jacobian(
            sun,
            attitude,
            self.orientation,
            self.misalignment,
            self.axis,
            self.sensitivity[0],
            self.sensitivity[1],
            delta,
            kind,
        )
    }
    pub fn jacobian_relative_quaternion(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        delta: [f64; 4],
    ) -> Vec3 {
        self.jacobian(sun, attitude, &delta, 0)
    }
    pub fn jacobian_relative_mrp(&self, sun: Vec3, attitude: [f64; 4], delta: Vec3) -> Vec3 {
        self.jacobian(sun, attitude, &delta, 1)
    }
    pub fn jacobian_relative_angle_vector(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        delta: Vec3,
    ) -> Vec3 {
        self.jacobian(sun, attitude, &delta, 2)
    }
    pub fn availability(&self, sun: Vec3, _attitude: [f64; 4], visible: bool) -> bool {
        kernels::sun_pair_available(sun, self.enabled, visible)
    }
    pub fn fisher_information_matrix(&self, sun: Vec3, attitude: [f64; 4], visible: bool) -> Mat3 {
        if !self.availability(sun, attitude, visible) {
            return [[0.; 3]; 3];
        }
        kernels::sun_pair_information(
            sun,
            attitude,
            self.orientation,
            self.misalignment,
            self.axis,
            self.sensitivity[0],
            self.sensitivity[1],
            self.noise_variance,
        )
    }
}

fn normalize<const N: usize>(v: [f64; N]) -> Result<[f64; N], &'static str> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !n.is_finite() || n == 0. {
        return Err("orientation, misalignment and axis must have nonzero finite norms");
    }
    Ok(v.map(|x| x / n))
}
fn next_noise() -> f64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TICK: AtomicU64 = AtomicU64::new(0);
    let tick = TICK.fetch_add(1, Ordering::Relaxed);
    philox_native::philox::standard_normals(0, tick, 0, 1)[0]
}
