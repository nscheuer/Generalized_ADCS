/// Rust-native reaction wheel configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct ReactionWheelData {
    pub position: Vec<f64>,
    pub orientation: Vec<f64>,
    pub rotational_inertia: f64,
    pub max_torque: f64,
    pub max_momentum: f64,
    pub misalignment: Vec<f64>,
    pub noise: f64,
    pub bias: f64,
    pub enabled: bool,
}

impl ReactionWheelData {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        position: Vec<f64>,
        orientation: Vec<f64>,
        rotational_inertia: f64,
        max_torque: f64,
        max_momentum: f64,
        misalignment: Vec<f64>,
        noise: f64,
        bias: f64,
        enabled: bool,
    ) -> Result<Self, &'static str> {
        validate_wheel_limit(rotational_inertia, "rotational_inertia must be finite and positive")?;
        validate_wheel_limit(max_torque, "max_torque must be finite and positive")?;
        validate_wheel_limit(max_momentum, "max_momentum must be finite and positive")?;
        if position
            .iter()
            .chain(orientation.iter())
            .chain(misalignment.iter())
            .chain([rotational_inertia, max_torque, max_momentum, noise, bias].iter())
            .any(|value| !value.is_finite())
        {
            return Err("reaction wheel values must be finite");
        }
        if noise < 0.0 {
            return Err("noise must be nonnegative");
        }
        Ok(Self {
            position,
            orientation,
            rotational_inertia,
            max_torque,
            max_momentum,
            misalignment,
            noise,
            bias,
            enabled,
        })
    }
}

/// Accept a rotor inertia or wheel limit only if it is finite and positive.
pub fn validate_wheel_limit(value: f64, message: &'static str) -> Result<(), &'static str> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(message)
    }
}

/// Unit spin axis of a wheel orientation; an error if it is zero or not finite.
pub fn reaction_wheel_axis(orientation: [f64; 3]) -> Result<[f64; 3], &'static str> {
    let norm = (orientation[0] * orientation[0]
        + orientation[1] * orientation[1]
        + orientation[2] * orientation[2])
        .sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Err("reaction wheel orientation must be a nonzero finite vector");
    }
    Ok([orientation[0] / norm, orientation[1] / norm, orientation[2] / norm])
}
