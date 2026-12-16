#[derive(Clone, Copy)]
enum WheelVector {
    Position,
    Orientation,
    Misalignment,
}

impl WheelVector {
    fn error(self) -> &'static str {
        match self {
            Self::Position => "reaction wheel position must contain 3 finite values",
            Self::Orientation => "reaction wheel orientation must be a nonzero finite vector",
            Self::Misalignment => "reaction wheel misalignment must contain 3 finite values",
        }
    }

    fn validate(self, values: &[f64]) -> Result<(), &'static str> {
        let xyz: [f64; 3] = values.try_into().map_err(|_| self.error())?;
        if matches!(self, Self::Orientation) {
            // Check the axis without changing the caller's original magnitude.
            reaction_wheel_axis(xyz)?;
        } else if !xyz.iter().all(|v| v.is_finite()) {
            return Err(self.error());
        }
        Ok(())
    }
}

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
        WheelVector::Position.validate(&position)?;
        WheelVector::Orientation.validate(&orientation)?;
        WheelVector::Misalignment.validate(&misalignment)?;
        if !noise.is_finite() || !bias.is_finite() {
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
        return Err(WheelVector::Orientation.error());
    }
    Ok([orientation[0] / norm, orientation[1] / norm, orientation[2] / norm])
}
