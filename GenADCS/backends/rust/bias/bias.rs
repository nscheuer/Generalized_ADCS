//! Native implementation of the sensor bias model: initial value, linear
//! drift, bounded random walk and scale-factor error.
//!
//! Values are stored in row-major flattened form. `shape` records the broadcast
//! dimensions for callers that need to preserve them.

const CENTURY_SECONDS: f64 = 100.0 * 365.25 * 24.0 * 3600.0;
/// Philox stream of the bias random walk; measurement noise uses other streams.
pub const BIAS_STREAM: u32 = 0x8000_0000;
const DEFAULT_SEED: u64 = 0;

/// Advance a drifting, bounded random-walk bias by `dt_seconds`:
/// `clamp(b + drift_rate * dt + standard_deviation * sqrt(dt) * draw)`.
pub fn advance_bias(
    current: &[f64],
    drift_rate: &[f64],
    standard_deviation: &[f64],
    lower: &[f64],
    upper: &[f64],
    dt_seconds: f64,
    standard_normals: &[f64],
) -> Result<Vec<f64>, String> {
    if !dt_seconds.is_finite() || dt_seconds < 0.0 {
        return Err("elapsed time must be finite and non-negative".into());
    }
    let size = current.len();
    if drift_rate.len() != size
        || standard_deviation.len() != size
        || lower.len() != size
        || upper.len() != size
        || standard_normals.len() != size
    {
        return Err("one standard-normal variate is required per bias component".into());
    }
    let scale = dt_seconds.sqrt();
    Ok((0..size)
        .map(|i| {
            let candidate = current[i]
                + drift_rate[i] * dt_seconds
                + standard_deviation[i] * scale * standard_normals[i];
            candidate.max(lower[i]).min(upper[i])
        })
        .collect())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bias {
    pub bias: Vec<f64>,
    pub std_bias: Vec<f64>,
    pub estimated_std_bias: Vec<f64>,
    pub last_bias_time: f64,
    pub lower_bound: Vec<f64>,
    pub upper_bound: Vec<f64>,
    /// Linear drift rate per second.
    pub drift_rate: Vec<f64>,
    /// Fractional scale-factor (gain) error `f`: a sensor reads `(1 + f) h + b`.
    pub scale_factor_error: Vec<f64>,
    pub shape: Vec<usize>,
    pub random_tick: u64,
}

impl Bias {
    /// Construct a bias from already broadcast, equally sized flattened data.
    pub fn new(
        bias: Vec<f64>,
        std_bias: Vec<f64>,
        lower_bound: Vec<f64>,
        upper_bound: Vec<f64>,
        shape: Vec<usize>,
    ) -> Result<Self, String> {
        let size = bias.len();
        if size == 0
            || std_bias.len() != size
            || lower_bound.len() != size
            || upper_bound.len() != size
            || shape.iter().product::<usize>() != size
        {
            return Err("bias arrays must have the same nonzero size and match shape".into());
        }
        if lower_bound
            .iter()
            .zip(&upper_bound)
            .any(|(lower, upper)| lower > upper)
        {
            return Err("Each lower bound must be <= the corresponding upper bound.".into());
        }
        Ok(Self {
            estimated_std_bias: vec![0.0; size],
            drift_rate: vec![0.0; size],
            scale_factor_error: vec![0.0; size],
            bias,
            std_bias,
            last_bias_time: f64::NAN,
            lower_bound,
            upper_bound,
            shape,
            random_tick: 0,
        })
    }

    fn expand(&self, values: Vec<f64>, name: &str) -> Result<Vec<f64>, String> {
        if values.len() == self.bias.len() {
            Ok(values)
        } else if values.len() == 1 {
            Ok(vec![values[0]; self.bias.len()])
        } else {
            Err(format!("{name} must be scalar or match the bias length"))
        }
    }

    /// Set the linear drift rate per second (a single value is repeated).
    pub fn with_drift_rate(mut self, drift_rate: Vec<f64>) -> Result<Self, String> {
        if drift_rate.iter().any(|rate| !rate.is_finite()) {
            return Err("drift_rate must be finite".into());
        }
        self.drift_rate = self.expand(drift_rate, "drift_rate")?;
        Ok(self)
    }

    /// Set the fractional scale-factor error (a single value is repeated).
    /// The gain `1 + fraction` must be positive, as in 0.2.2.
    pub fn with_scale_factor_error(mut self, fraction: Vec<f64>) -> Result<Self, String> {
        if fraction
            .iter()
            .any(|value| !value.is_finite() || !(*value > -1.0))
        {
            return Err("scale_factor_error must be finite and greater than -1".into());
        }
        self.scale_factor_error = self.expand(fraction, "scale_factor_error")?;
        Ok(self)
    }

    /// Construct a scalar bias model with unbounded `[-\infty, +\infty]` limits.
    pub fn scalar(bias: f64, std_bias: f64) -> Self {
        Self::new(
            vec![bias],
            vec![std_bias],
            vec![f64::NEG_INFINITY],
            vec![f64::INFINITY],
            vec![1],
        )
        .expect("scalar bias has valid dimensions")
    }

    /// Return `true` when any bias, diffusion, drift or scale-factor entry is non-zero.
    pub fn is_active(&self) -> bool {
        self.bias.iter().any(|value| *value != 0.0)
            || self.scale_factor_error.iter().any(|value| *value != 0.0)
            || self.varies()
    }

    /// Return `true` when the bias changes with time (drift or random walk).
    pub fn varies(&self) -> bool {
        self.std_bias.iter().any(|value| *value != 0.0)
            || self.drift_rate.iter().any(|value| *value != 0.0)
    }

    /// Return an independent clone of this bias model.
    pub fn copy(&self) -> Self {
        self.clone()
    }

    /// Broadcast a 1-element bias model to `length` elements.
    pub fn broadcast_to(&self, length: usize, owner: &str) -> Result<Self, String> {
        if self.std_bias.len() == length {
            return Ok(self.clone());
        }
        if self.std_bias.len() != 1 {
            return Err(format!(
                "{owner} bias model has {} entries for a {length}-output sensor",
                self.std_bias.len()
            ));
        }
        let repeat = |values: &[f64]| {
            if values.len() == 1 {
                vec![values[0]; length]
            } else {
                values.to_vec()
            }
        };
        Self::new(
            repeat(&self.bias),
            repeat(&self.std_bias),
            repeat(&self.lower_bound),
            repeat(&self.upper_bound),
            vec![length],
        )?
        .with_drift_rate(repeat(&self.drift_rate))?
        .with_scale_factor_error(repeat(&self.scale_factor_error))
    }

    /// Compute the diagonal continuous-time process noise PSD matrix.
    pub fn process_psd(&self) -> Vec<Vec<f64>> {
        let n = self.std_bias.len();
        let mut result = vec![vec![0.0; n]; n];
        for (i, std) in self.std_bias.iter().enumerate() {
            result[i][i] = std * std;
        }
        result
    }

    /// Compute the discrete-time process noise covariance matrix `Q = PSD * dt`.
    pub fn process_covariance(&self, dt: f64) -> Result<Vec<Vec<f64>>, String> {
        if !dt.is_finite() || dt < 0.0 {
            return Err("dt must be finite and non-negative".into());
        }
        Ok(self
            .process_psd()
            .into_iter()
            .map(|row| row.into_iter().map(|value| value * dt).collect())
            .collect())
    }

    /// Advance with the native counter-based random stream.
    pub fn update_bias(&mut self, j2000: f64, seed: u64, stream: u32) -> Result<(), String> {
        if !j2000.is_finite() {
            return Err("j2000 must be finite".into());
        }
        if self.last_bias_time.is_nan() {
            self.last_bias_time = j2000;
            return Ok(());
        }
        let elapsed_centuries = j2000 - self.last_bias_time;
        if elapsed_centuries <= 0.0 {
            return Ok(());
        }
        let normals = philox_native::philox::standard_normals(
            seed,
            self.random_tick,
            stream,
            self.bias.len(),
        );
        self.update_with_normals(j2000, elapsed_centuries, &normals, true)
    }

    /// Advance using variates supplied by an external random source.
    pub fn update_bias_with_normals(
        &mut self,
        j2000: f64,
        standard_normals: &[f64],
    ) -> Result<(), String> {
        if !j2000.is_finite() {
            return Err("j2000 must be finite".into());
        }
        if self.last_bias_time.is_nan() {
            self.last_bias_time = j2000;
            return Ok(());
        }
        let elapsed_centuries = j2000 - self.last_bias_time;
        if elapsed_centuries <= 0.0 {
            return Ok(());
        }
        self.update_with_normals(j2000, elapsed_centuries, standard_normals, false)
    }

    fn update_with_normals(
        &mut self,
        j2000: f64,
        elapsed_centuries: f64,
        standard_normals: &[f64],
        advance_random_tick: bool,
    ) -> Result<(), String> {
        self.advance(elapsed_centuries * CENTURY_SECONDS, standard_normals)?;
        self.last_bias_time = j2000;
        if advance_random_tick {
            self.random_tick = self.random_tick.wrapping_add(1);
        }
        Ok(())
    }

    /// Advance by `elapsed_seconds` of drift and random walk, then clamp.
    /// Nothing happens for elapsed times `<= 0`.
    pub fn advance(
        &mut self,
        elapsed_seconds: f64,
        standard_normals: &[f64],
    ) -> Result<(), String> {
        if standard_normals.len() != self.bias.len() {
            return Err("one standard-normal variate is required per bias component".into());
        }
        if !(elapsed_seconds > 0.0) {
            return Ok(());
        }
        self.bias = advance_bias(
            &self.bias,
            &self.drift_rate,
            &self.std_bias,
            &self.lower_bound,
            &self.upper_bound,
            elapsed_seconds,
            standard_normals,
        )?;
        Ok(())
    }

    /// Advance with a Philox draw keyed by `(seed, internal tick, stream)`.
    pub fn advance_seeded(
        &mut self,
        elapsed_seconds: f64,
        seed: u64,
        stream: u32,
    ) -> Result<(), String> {
        if !(elapsed_seconds > 0.0) {
            return Ok(());
        }
        let normals = philox_native::philox::standard_normals(
            seed,
            self.random_tick,
            stream,
            self.bias.len(),
        );
        self.random_tick = self.random_tick.wrapping_add(1);
        self.advance(elapsed_seconds, &normals)
    }

    /// Advance using the default seed and bias-specific stream.
    pub fn update_bias_default(&mut self, j2000: f64) -> Result<(), String> {
        self.update_bias(j2000, DEFAULT_SEED, BIAS_STREAM)
    }

    /// Return a slice view of the current bias vector.
    pub fn get_bias(&self, _j2000: f64) -> &[f64] {
        &self.bias
    }

    /// Apply the model to `value`: `(1 + scale_factor_error) * value + bias`.
    pub fn apply(&self, value: &[f64]) -> Result<Vec<f64>, String> {
        if value.len() != self.bias.len() {
            return Err("value and bias must have matching shapes".into());
        }
        Ok((0..value.len())
            .map(|i| {
                if self.scale_factor_error[i] != 0.0 {
                    value[i] + (self.bias[i] + self.scale_factor_error[i] * value[i])
                } else {
                    value[i] + self.bias[i]
                }
            })
            .collect())
    }
}
