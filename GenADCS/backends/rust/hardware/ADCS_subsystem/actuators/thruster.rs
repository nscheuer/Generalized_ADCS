/// Rust-native thruster configuration and validation.
#[derive(Clone, Debug, PartialEq)]
pub struct ThrusterData {
    pub position: [f64; 3],
    pub orientation: [f64; 3],
    pub thrust: f64,
    pub isp: f64,
    pub misalignment: [f64; 3],
    pub noise: f64,
    pub bias: f64,
    pub enabled: bool,
    pub name: Option<String>,
}

impl ThrusterData {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        position: [f64; 3],
        orientation: [f64; 3],
        thrust: f64,
        isp: f64,
        misalignment: [f64; 3],
        noise: f64,
        bias: f64,
        enabled: bool,
        name: Option<String>,
    ) -> Result<Self, &'static str> {
        if position
            .iter()
            .chain(orientation.iter())
            .chain(misalignment.iter())
            .chain([thrust, isp, noise, bias].iter())
            .any(|v| !v.is_finite())
        {
            return Err("thruster values must be finite");
        }
        let norm_sq = orientation[0] * orientation[0]
            + orientation[1] * orientation[1]
            + orientation[2] * orientation[2];
        if norm_sq <= 0.0 {
            return Err("thruster orientation must be a nonzero finite vector");
        }
        if thrust < 0.0 {
            return Err("thrust must be finite and nonnegative");
        }
        if isp <= 0.0 {
            return Err("isp must be finite and positive");
        }
        if noise < 0.0 {
            return Err("noise must be finite and nonnegative");
        }
        Ok(Self {
            position,
            orientation,
            thrust,
            isp,
            misalignment,
            noise,
            bias,
            enabled,
            name,
        })
    }
}
