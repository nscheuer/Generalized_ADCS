//! Rust-native common configuration for three-axis sensors.
use super::bias_model;
use bias_native::bias::Bias;
use math_native::qnormalize_checked as normalize;

#[derive(Clone, Debug, PartialEq)]
pub struct Sensor {
    pub position: [f64; 3],
    pub orientation: [f64; 4],
    pub misalignment: [f64; 4],
    pub saturation_value: f64,
    pub noise: [[f64; 3]; 3],
    pub bias: [f64; 3],
    pub bias_model: Bias,
    pub enabled: bool,
    pub estimate_bias: bool,
}

impl Sensor {
    /// Construct a sensor, validating the same dimensions and saturation limit
    /// as the Python implementation. Quaternions are stored normalized.
    pub fn new(
        position: &[f64],
        orientation: &[f64],
        misalignment: &[f64],
        saturation_value: f64,
        noise: &[Vec<f64>],
        bias: &[f64],
    ) -> Result<Self, &'static str> {
        if position.len() != 3 {
            return Err("position must have 3 components");
        }
        if orientation.len() != 4 {
            return Err("orientation must have 4 components");
        }
        if misalignment.len() != 4 {
            return Err("misalignment must have 4 components");
        }
        if noise.len() != 3 || noise.iter().any(|row| row.len() != 3) {
            return Err("noise must be a 3x3 covariance");
        }
        if bias.len() != 3 {
            return Err("bias must have 3 components");
        }
        if saturation_value.is_nan() || saturation_value <= 0.0 {
            return Err("saturation_value must be positive");
        }
        if noise.iter().flatten().any(|value| !value.is_finite()) {
            return Err("noise covariance must be finite");
        }
        super::kernels::require_symmetric(3, |i, j| noise[i][j])?;
        let position = [position[0], position[1], position[2]];
        let orientation = normalize([
            orientation[0],
            orientation[1],
            orientation[2],
            orientation[3],
        ])?;
        let misalignment = normalize([
            misalignment[0],
            misalignment[1],
            misalignment[2],
            misalignment[3],
        ])?;
        let noise = std::array::from_fn(|i| std::array::from_fn(|j| noise[i][j]));
        let bias = [bias[0], bias[1], bias[2]];
        Ok(Self {
            position,
            orientation,
            misalignment,
            saturation_value,
            noise,
            bias,
            bias_model: bias_model::constant(bias),
            enabled: true,
            estimate_bias: false,
        })
    }

    /// Replace the constant bias by a model (drift, random walk, bounds, scale
    /// factor). A scalar model is repeated per axis; `bias` becomes its value.
    /// `owner` names the sensor in a size-mismatch error.
    pub fn set_bias_model(&mut self, model: &Bias, owner: &str) -> Result<(), String> {
        let (owned, bias) = bias_model::adopt(model, owner)?;
        self.bias_model = owned;
        self.bias = bias;
        Ok(())
    }

    /// Advance `bias` by the model over `elapsed_seconds`. Without a draw the
    /// model's own Philox stream is used.
    pub fn advance_bias(
        &mut self,
        elapsed_seconds: f64,
        standard_normal_draw: Option<&[f64]>,
    ) -> Result<(), String> {
        bias_model::advance(
            &mut self.bias_model,
            &mut self.bias,
            elapsed_seconds,
            standard_normal_draw,
        )
    }

    pub fn availability(&self) -> bool {
        self.enabled
    }
}
