//! Rust-native photodiode coarse Sun sensor.
//!
//! With `albedo` > 0 the reading also sees earthshine, a (R/|r|)^2
//! max(r_hat . s_hat_earth, 0) times the cosine law towards nadir: a
//! Lambertian Earth seen as a point at the sub-satellite point, as in
//! GenADCS 0.2.2 (full model: Bhanderi and Bak, AIAA GNC 2005,
//! doi:10.2514/6.2005-6465; global albedo about 0.3: Stephens et al., Rev.
//! Geophys. 2015, doi:10.1002/2014RG000449). The `*_at` methods take the
//! satellite position (inertial, m) and add it; `sun` must then be the full
//! satellite-to-Sun vector in metres. `albedo` = 0 (the default) is the
//! plain cosine law.

use super::bias_model;
use super::kernels::MeasurementNoise;
use super::kernels::{self, Mat3, Vec3};
use super::noise_stream::NoiseStream;
use bias_native::bias::Bias;
use math_native::{mv3 as mul3v, qnormalize_unchecked as normalize};
use math_native::{
    matmul3 as matmul, skew3 as skew, so3_left_jacobian as left_jacobian, transpose3 as transpose,
};

#[derive(Clone, Debug, PartialEq)]
pub struct CoarseSunSensor {
    pub(super) noise_stream: NoiseStream,
    pub position: Vec3,
    pub orientation: [f64; 4],
    pub misalignment: [f64; 4],
    pub normal: Vec3,
    pub sensitivity: f64,
    pub saturation_value: f64,
    pub noise_variance: f64,
    pub noise_std: f64,
    pub bias: f64,
    pub bias_model: Bias,
    pub fov_half_angle: f64,
    pub enabled: bool,
    pub estimate_bias: bool,
    /// Bond albedo of the Earth for the earthshine term; 0 turns it off.
    pub albedo: f64,
    /// Earth radius in metres for the earthshine term.
    pub earth_radius: f64,
}

/// WGS84 equatorial radius in metres, the Earth radius used across GenADCS.
pub const EARTH_RADIUS_M: f64 = crate::earth_constants::EARTH_EQUATORIAL_RADIUS_M;

impl CoarseSunSensor {
    /// Select the device seed and restart only the measurement counter.
    /// Use distinct seeds for independent streams. Simulation draws are unaffected.
    pub fn reset_noise_seed(&mut self, seed: u64) {
        self.noise_stream.reset(seed);
    }

    pub fn new(
        position: Vec3,
        orientation: [f64; 4],
        misalignment: [f64; 4],
        normal: Vec3,
        sensitivity: f64,
        saturation_value: f64,
        noise_variance: f64,
        bias: f64,
        fov_half_angle: f64,
    ) -> Result<Self, &'static str> {
        let norm = normal.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm == 0. {
            return Err("normal must be nonzero");
        }
        if sensitivity <= 0. {
            return Err("sensitivity must be positive");
        }
        if saturation_value <= 0. {
            return Err("saturation_value must be positive");
        }
        if noise_variance <= 0. {
            return Err("noise_variance must be positive");
        }
        if fov_half_angle <= 0. || fov_half_angle > std::f64::consts::FRAC_PI_2 {
            return Err("fov_half_angle must be in (0, pi/2]");
        }
        Ok(Self {
            noise_stream: NoiseStream::new(super::noise_stream::COARSE_SUN_SENSOR),
            position,
            orientation: normalize(orientation),
            misalignment: normalize(misalignment),
            normal: normal.map(|x| x / norm),
            sensitivity,
            saturation_value,
            noise_variance,
            noise_std: noise_variance.sqrt(),
            bias,
            bias_model: bias_model::constant([bias]),
            fov_half_angle,
            enabled: true,
            estimate_bias: false,
            albedo: 0.,
            earth_radius: EARTH_RADIUS_M,
        })
    }
    /// The sensor with earthshine: albedo finite and >= 0, earth_radius
    /// finite and > 0.
    pub fn with_earthshine(mut self, albedo: f64, earth_radius: f64) -> Result<Self, &'static str> {
        self.set_earthshine(albedo, earth_radius)?;
        Ok(self)
    }
    /// Validated setter for the earthshine parameters.
    pub fn set_earthshine(&mut self, albedo: f64, earth_radius: f64) -> Result<(), &'static str> {
        if !albedo.is_finite() || albedo < 0. {
            return Err("albedo must be finite and non-negative");
        }
        if !earth_radius.is_finite() || earth_radius <= 0. {
            return Err("earth_radius must be finite and positive");
        }
        self.albedo = albedo;
        self.earth_radius = earth_radius;
        Ok(())
    }
    fn sun_from_earth(&self, sun: Vec3, position: Vec3) -> Result<Vec3, &'static str> {
        if dot(sun, sun) <= dot(position, position) {
            return Err("with position, sun must be the satellite-to-Sun vector in metres");
        }
        Ok([
            sun[0] + position[0],
            sun[1] + position[1],
            sun[2] + position[2],
        ])
    }
    /// Bias- and noise-free earthshine term alone, ignoring eclipse.
    pub fn earthshine_measurement(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        position: Vec3,
    ) -> Result<f64, &'static str> {
        if self.albedo == 0. {
            return Ok(0.);
        }
        Ok(kernels::earthshine_measurement_in_cone(
            self.sun_from_earth(sun, position)?,
            position,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.albedo,
            self.earth_radius,
            self.fov_half_angle,
        ))
    }
    pub fn noiseless_biasfree_measurement_at(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        position: Vec3,
    ) -> Result<f64, &'static str> {
        let e = self.earthshine_measurement(sun, attitude, position)?;
        Ok(self.measure_with(sun, attitude, false, MeasurementNoise::Off, e))
    }
    pub fn noiseless_biased_measurement_at(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        position: Vec3,
    ) -> Result<f64, &'static str> {
        let e = self.earthshine_measurement(sun, attitude, position)?;
        Ok(self.measure_with(sun, attitude, true, MeasurementNoise::Off, e))
    }
    pub fn noisy_biasfree_measurement_at(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        position: Vec3,
    ) -> Result<f64, &'static str> {
        let e = self.earthshine_measurement(sun, attitude, position)?;
        Ok(self.measure_with(
            sun,
            attitude,
            false,
            MeasurementNoise::Draw(self.noise_stream.next::<1>()[0]),
            e,
        ))
    }
    pub fn noisy_biased_measurement_at(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        position: Vec3,
    ) -> Result<f64, &'static str> {
        let e = self.earthshine_measurement(sun, attitude, position)?;
        Ok(self.measure_with(
            sun,
            attitude,
            true,
            MeasurementNoise::Draw(self.noise_stream.next::<1>()[0]),
            e,
        ))
    }
    pub fn jacobian_relative_quaternion_at(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        delta: [f64; 4],
        position: Vec3,
    ) -> Result<Vec3, &'static str> {
        self.jacobian_at(sun, attitude, Parameter::Quaternion(delta), position)
    }
    pub fn jacobian_relative_mrp_at(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        delta: Vec3,
        position: Vec3,
    ) -> Result<Vec3, &'static str> {
        self.jacobian_at(sun, attitude, Parameter::Mrp(delta), position)
    }
    pub fn jacobian_relative_angle_vector_at(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        delta: Vec3,
        position: Vec3,
    ) -> Result<Vec3, &'static str> {
        self.jacobian_at(sun, attitude, Parameter::Angle(delta), position)
    }
    /// Cosine-law Jacobian plus the earthshine term through the nadir
    /// direction, which is the only attitude-dependent part; zero unless the
    /// sensor faces the Earth.
    fn jacobian_at(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        param: Parameter,
        position: Vec3,
    ) -> Result<Vec3, &'static str> {
        let mut row = coarse_attitude_jacobian(
            sun,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            param,
            self.fov_half_angle,
            false,
        );
        if self.albedo == 0. {
            return Ok(row);
        }
        let extra = earthshine_attitude_jacobian(
            self.sun_from_earth(sun, position)?,
            position,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.albedo,
            self.earth_radius,
            self.fov_half_angle,
            param,
        );
        for i in 0..3 {
            row[i] += extra[i];
        }
        Ok(row)
    }
    /// Replace the constant bias by a model (drift, random walk, bounds, scale
    /// factor). A scalar model is repeated per axis; `bias` becomes its value.
    pub fn set_bias_model(&mut self, model: &Bias) -> Result<(), String> {
        let (owned, bias) = bias_model::adopt::<1>(model, "CoarseSunSensor")?;
        self.bias_model = owned;
        self.bias = bias[0];
        Ok(())
    }
    /// Advance `bias` by the model over `elapsed_seconds`. Without a draw the
    /// sensor's Philox bias stream is used.
    pub fn advance_bias(
        &mut self,
        elapsed_seconds: f64,
        standard_normal_draw: Option<&[f64]>,
    ) -> Result<(), String> {
        let mut bias = [self.bias];
        bias_model::advance_with_key(
            &mut self.bias_model,
            &mut bias,
            elapsed_seconds,
            standard_normal_draw,
            self.noise_stream.bias_key(),
        )?;
        self.bias = bias[0];
        Ok(())
    }
    pub fn noiseless_biasfree_measurement(&self, sun: Vec3, attitude: [f64; 4]) -> f64 {
        self.measure(sun, attitude, false, MeasurementNoise::Off)
    }
    pub fn noiseless_biased_measurement(&self, sun: Vec3, attitude: [f64; 4]) -> f64 {
        self.measure(sun, attitude, true, MeasurementNoise::Off)
    }
    pub fn noisy_biasfree_measurement(&self, sun: Vec3, attitude: [f64; 4]) -> f64 {
        self.measure(
            sun,
            attitude,
            false,
            MeasurementNoise::Draw(self.noise_stream.next::<1>()[0]),
        )
    }
    pub fn noisy_biased_measurement(&self, sun: Vec3, attitude: [f64; 4]) -> f64 {
        self.measure(
            sun,
            attitude,
            true,
            MeasurementNoise::Draw(self.noise_stream.next::<1>()[0]),
        )
    }
    fn measure(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        bias: bool,
        noise: MeasurementNoise<f64>,
    ) -> f64 {
        self.measure_with(sun, attitude, bias, noise, 0.)
    }
    fn measure_with(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        bias: bool,
        noise: MeasurementNoise<f64>,
        earthshine: f64,
    ) -> f64 {
        let applied = if bias {
            bias_model::effective(&self.bias_model, [self.bias], || {
                [kernels::scalar_sun_measurement_with_earthshine_in_cone(
                    sun,
                    attitude,
                    self.orientation,
                    self.misalignment,
                    self.normal,
                    self.sensitivity,
                    self.bias,
                    self.noise_std,
                    f64::INFINITY,
                    false,
                    MeasurementNoise::Off,
                    earthshine,
                    self.fov_half_angle,
                )]
            })[0]
        } else {
            self.bias
        };
        kernels::scalar_sun_measurement_with_earthshine_in_cone(
            sun,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            applied,
            self.noise_std,
            self.saturation_value,
            bias,
            noise,
            earthshine,
            self.fov_half_angle,
        )
    }
    pub fn jacobian_bias(&self) -> f64 {
        1.0
    }
    pub fn jacobian_relative_quaternion(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        delta: [f64; 4],
    ) -> Vec3 {
        coarse_attitude_jacobian(
            sun,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            Parameter::Quaternion(delta),
            self.fov_half_angle,
            false,
        )
    }
    pub fn jacobian_relative_mrp(&self, sun: Vec3, attitude: [f64; 4], delta: Vec3) -> Vec3 {
        coarse_attitude_jacobian(
            sun,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            Parameter::Mrp(delta),
            self.fov_half_angle,
            false,
        )
    }
    pub fn jacobian_relative_angle_vector(
        &self,
        sun: Vec3,
        attitude: [f64; 4],
        delta: Vec3,
    ) -> Vec3 {
        coarse_attitude_jacobian(
            sun,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            Parameter::Angle(delta),
            self.fov_half_angle,
            false,
        )
    }
    pub fn availability(&self, sun: Vec3, attitude: [f64; 4], visible: bool) -> bool {
        kernels::coarse_sun_available(
            sun,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.fov_half_angle,
            self.enabled,
            visible,
        )
    }
    pub fn fisher_information_matrix(&self, sun: Vec3, attitude: [f64; 4], visible: bool) -> Mat3 {
        if !self.availability(sun, attitude, visible) {
            return [[0.; 3]; 3];
        }
        kernels::coarse_sun_information(
            sun,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.noise_variance,
        )
    }
}

#[derive(Clone, Copy)]
enum Parameter {
    Quaternion([f64; 4]),
    Mrp(Vec3),
    Angle(Vec3),
}

/// Attitude Jacobian of `kernels::earthshine_measurement`: the factor times
/// the cosine-law Jacobian towards nadir (only the nadir direction depends on
/// attitude); zero unless the sensor faces the Earth.
#[allow(clippy::too_many_arguments)]
fn earthshine_attitude_jacobian(
    sun_from_earth: Vec3,
    position: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    normal: Vec3,
    sensitivity: f64,
    albedo: f64,
    earth_radius: f64,
    half_angle: f64,
    param: Parameter,
) -> Vec3 {
    let factor = kernels::earthshine_scale(sun_from_earth, position, albedo, earth_radius);
    let nadir = position.map(|x| -x);
    if factor == 0. {
        return [0.; 3];
    }
    coarse_attitude_jacobian(
        nadir,
        attitude,
        orientation,
        misalignment,
        normal,
        sensitivity,
        param,
        half_angle,
        true,
    )
    .map(|x| factor * x)
}
#[allow(clippy::too_many_arguments)]
fn coarse_attitude_jacobian(
    sun: Vec3,
    attitude: [f64; 4],
    orientation: [f64; 4],
    misalignment: [f64; 4],
    normal: Vec3,
    sensitivity: f64,
    param: Parameter,
    half_angle: f64,
    zero_at_grazing: bool,
) -> Vec3 {
    let sun_norm = dot(sun, sun).sqrt();
    if sun_norm <= 0. {
        return [0.; 3];
    }
    let inv = 1. / sun_norm;
    let sun_unit = [sun[0] * inv, sun[1] * inv, sun[2] * inv];
    let body = kernels::rotate(attitude, sun_unit);
    let mount = kernels::mounting(orientation, misalignment);
    let nb = mul3v(transpose(mount), normal);
    let (rot, derivative) = match param {
        Parameter::Quaternion(raw) => {
            let q = normalize(raw);
            let p = kernels::rotate(q, body);
            let v = [q[1], q[2], q[3]];
            let m = add3(
                scale(identity(), q[0]),
                add3(skew(v), scale(outer(v, v), 1. / q[0])),
            );
            (p, scale(matmul(skew(p), m), -2.))
        }
        Parameter::Mrp(d) => {
            let s = dot(d, d);
            let den = 1. + s;
            let q = [
                (1. - s) / den,
                2. * d[0] / den,
                2. * d[1] / den,
                2. * d[2] / den,
            ];
            let p = kernels::rotate(q, body);
            let m = add3(
                scale(identity(), 1. - s),
                add3(scale(skew(d), 2.), scale(outer(d, d), 2.)),
            );
            (p, scale(matmul(skew(p), m), -4. / den.powi(2)))
        }
        Parameter::Angle(d) => {
            let t = dot(d, d).sqrt();
            let q = if t < 1e-15 {
                [1., 0., 0., 0.]
            } else {
                let h = (t / 2.).sin() / t;
                [(t / 2.).cos(), h * d[0], h * d[1], h * d[2]]
            };
            let p = kernels::rotate(q, body);
            let j = left_jacobian(d);
            (p, scale(matmul(skew(p), j), -1.))
        }
    };
    // Test each positive part at the perturbed attitude. At grazing
    // incidence only direct Sun retains its illuminated-side slope.
    let incidence = dot(nb, rot);
    if incidence < 0.
        || (zero_at_grazing && incidence == 0.)
        || kernels::outside_coarse_cone(incidence, half_angle)
    {
        return [0.; 3];
    }
    let mut out = [0.; 3];
    for j in 0..3 {
        out[j] = sensitivity * (0..3).map(|i| nb[i] * derivative[i][j]).sum::<f64>();
    }
    out
}
fn dot(a: Vec3, b: Vec3) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn add3(a: Mat3, b: Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}
fn scale(a: Mat3, s: f64) -> Mat3 {
    a.map(|r| r.map(|x| x * s))
}
fn identity() -> Mat3 {
    [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
}
fn outer(a: Vec3, b: Vec3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i] * b[j]))
}
