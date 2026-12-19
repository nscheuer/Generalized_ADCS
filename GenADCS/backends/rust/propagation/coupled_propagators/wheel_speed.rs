//! Signed rotor speed relative to the spacecraft. One independent encoder
//! sample per wheel per ADCS tick, shared by the onboard consumers.

use bias_native::bias::{advance_bias, BIAS_STREAM};
use philox_native::philox::standard_normals_into;

const ENCODER_STREAM: u32 = 0x2000_0000;

struct Encoder {
    inertia: f64,
    enabled: bool,
    bias: f64,
    drift: f64,
    walk: f64,
    noise: f64,
    resolution: f64,
    scale: f64,
    lower: f64,
    upper: f64,
}

impl From<[f64; 10]> for Encoder {
    fn from(row: [f64; 10]) -> Self {
        let [inertia, enabled, bias, drift, walk, noise, resolution, scale, lower, upper] = row;
        Self {
            inertia,
            enabled: enabled != 0.0,
            bias,
            drift,
            walk,
            noise,
            resolution,
            scale,
            lower,
            upper,
        }
    }
}

impl Encoder {
    fn read(
        &mut self,
        momentum: f64,
        dt: f64,
        seed: u64,
        tick: u64,
        stream: u32,
    ) -> Result<f64, String> {
        let mut draw = [0.0];
        if tick > 0 && (self.drift != 0.0 || self.walk != 0.0) {
            if self.walk != 0.0 {
                standard_normals_into(seed, tick, BIAS_STREAM | stream, &mut draw);
            }
            advance_bias(
                std::slice::from_mut(&mut self.bias),
                &[self.drift],
                &[self.walk],
                &[self.lower],
                &[self.upper],
                dt,
                &draw,
            )?;
        }
        if !self.enabled {
            return Ok(f64::NAN);
        }
        let mut speed = (1.0 + self.scale) * (momentum / self.inertia) + self.bias;
        if self.noise != 0.0 {
            standard_normals_into(seed, tick, stream, &mut draw);
            speed += self.noise * draw[0];
        }
        if self.resolution > 0.0 {
            // Above 2^52 counts the encoder step is below floating-point
            // resolution. Do not replace finite speeds with infinite counts.
            let counts = speed / self.resolution;
            if counts.abs() < (1_u64 << 52) as f64 {
                speed = counts.round() * self.resolution;
            }
        }
        if !speed.is_finite() {
            return Err("non-finite wheel speed reading".into());
        }
        Ok(speed)
    }
}

pub(super) struct WheelSpeedSampler {
    encoders: Vec<Encoder>,
    dt: f64,
    pub speed: Vec<f64>,
    /// Last sample available at any interior thruster change during this
    /// interval. A filter selected at the next tick supplies its own inertia.
    pub previous_speed: Vec<f64>,
    pub controller_momentum: Vec<f64>,
}

impl WheelSpeedSampler {
    pub fn new(rows: Vec<[f64; 10]>, dt: f64) -> Self {
        let count = rows.len();
        Self {
            encoders: rows.into_iter().map(Encoder::from).collect(),
            dt,
            speed: vec![f64::NAN; count],
            previous_speed: vec![f64::NAN; count],
            controller_momentum: vec![f64::NAN; count],
        }
    }

    /// Motor masks affect applied torque, not tachometer availability.
    pub fn sample(
        &mut self,
        momentum: &[f64],
        controller_inertia: &[f64],
        seed: u64,
        tick: u64,
    ) -> Result<(), String> {
        if momentum.len() != self.encoders.len() || controller_inertia.len() != self.encoders.len()
        {
            return Err("wheel encoder count must match the wheel layout".into());
        }
        std::mem::swap(&mut self.previous_speed, &mut self.speed);
        for (i, encoder) in self.encoders.iter_mut().enumerate() {
            let stream = ENCODER_STREAM + i as u32;
            let reading = encoder.read(momentum[i], self.dt, seed, tick, stream)?;
            self.speed[i] = reading;
            self.controller_momentum[i] = controller_inertia[i] * reading;
        }
        Ok(())
    }
}
