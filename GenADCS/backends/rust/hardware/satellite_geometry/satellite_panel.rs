/// Rust-native surface panel used by satellite force and torque models.
#[derive(Clone, Debug, PartialEq)]
pub struct SatellitePanel {
    /// Panel center position in the body frame (m).
    pub position: [f64; 3],
    /// Extrinsic XYZ Euler angles `(roll, pitch, yaw)` in radians rotating local `+Z` `[0, 0, 1]` to the outward panel normal in the body frame via `Rz(yaw) * Ry(pitch) * Rx(roll)`.
    pub orientation: [f64; 3],
    /// Panel width and height (m).
    pub dimensions: [f64; 2],
    /// Specular reflectivity coefficient.
    pub eta_s: f64,
    /// Diffuse reflectivity coefficient.
    pub eta_d: f64,
    /// Absorptivity coefficient.
    pub eta_a: f64,
    /// Aerodynamic drag coefficient.
    pub cd: f64,
}

impl SatellitePanel {
    /// Construct a `SatellitePanel` with default optical and drag coefficients.
    pub fn new(position: [f64; 3], orientation: [f64; 3], dimensions: [f64; 2]) -> Self {
        Self {
            position,
            orientation,
            dimensions,
            eta_s: 0.0,
            eta_d: 0.0,
            eta_a: 1.0,
            cd: 2.2,
        }
    }
}
