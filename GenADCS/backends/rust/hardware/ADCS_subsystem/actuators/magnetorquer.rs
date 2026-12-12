// Rust-native magnetorquer configuration and validation.

/// Native magnetorquer geometry, dipole limit, noise, and bias.
#[derive(Clone, Debug, PartialEq)]
pub struct MagnetorquerConfig {
    pub position: [f64; 3],
    pub orientation: [f64; 3],
    pub max_dipole: f64,
    pub misalignment: [f64; 3],
    pub noise: f64,
    pub bias: f64,
    pub enabled: bool,
}

impl MagnetorquerConfig {
    /// Construct a magnetorquer after validating all finite values and limits.
    pub fn new(
        position: [f64; 3],
        orientation: [f64; 3],
        max_dipole: f64,
        misalignment: [f64; 3],
        noise: f64,
        bias: f64,
        enabled: bool,
    ) -> Result<Self, &'static str> {
        validate_max_dipole(max_dipole)?;
        if !position
            .iter()
            .chain(orientation.iter())
            .chain(misalignment.iter())
            .all(|v| v.is_finite())
            || !max_dipole.is_finite()
            || !noise.is_finite()
            || !bias.is_finite()
        {
            return Err("magnetorquer values must be finite");
        }
        if noise < 0. {
            return Err("noise must be non-negative");
        }
        if orientation.iter().all(|v| *v == 0.) {
            return Err("orientation must be non-zero");
        }
        Ok(Self {
            position,
            orientation,
            max_dipole,
            misalignment,
            noise,
            bias,
            enabled,
        })
    }
}

/// Accept a dipole limit only if it is finite and positive.
pub fn validate_max_dipole(max_dipole: f64) -> Result<(), &'static str> {
    if max_dipole.is_finite() && max_dipole > 0. {
        Ok(())
    } else {
        Err("max_dipole must be finite and positive")
    }
}

/// Unit dipole axis of a magnetorquer orientation; an error if it is zero or not finite.
pub fn magnetorquer_axis(orientation: [f64; 3]) -> Result<[f64; 3], &'static str> {
    let norm = (orientation[0] * orientation[0]
        + orientation[1] * orientation[1]
        + orientation[2] * orientation[2])
        .sqrt();
    if !norm.is_finite() || norm <= 0. {
        return Err("magnetorquer orientation must be a nonzero finite vector");
    }
    Ok([orientation[0] / norm, orientation[1] / norm, orientation[2] / norm])
}
