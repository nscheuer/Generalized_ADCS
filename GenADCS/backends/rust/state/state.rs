use crate::attitude_state::AttitudeState;
use crate::internal_state::InternalState;
use crate::orbital_state::OrbitalState;

/// Composite spacecraft state combining attitude, orbital, and internal states.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    /// Spacecraft attitude state.
    pub attitude: AttitudeState,
    /// Spacecraft orbital state.
    pub orbit: OrbitalState,
    /// Internal actuator state.
    pub internal: InternalState,
}

impl State {
    /// Construct a composite `State` from attitude, orbital, and internal states.
    pub fn new(attitude: AttitudeState, orbit: OrbitalState, internal: InternalState) -> Self {
        Self {
            attitude,
            orbit,
            internal,
        }
    }

    /// Validate that the internal wheel momentum vector matches `wheel_count`.
    pub fn validate_wheel_count(&self, wheel_count: usize) -> Result<(), String> {
        if wheel_count != self.internal.wheel_momentum.len() {
            return Err(format!(
                "expected {wheel_count} reaction wheel momenta, got {}",
                self.internal.wheel_momentum.len()
            ));
        }
        Ok(())
    }

    /// Return the normalized attitude Hamilton quaternion `[w, x, y, z]`.
    pub fn normalized_quaternion(&self) -> Result<[f64; 4], &'static str> {
        self.attitude.normalized_quaternion()
    }

    /// Return the Cartesian `(position, velocity)` vectors of the orbital state.
    pub fn cartesian_orbit(&self) -> Result<([f64; 3], [f64; 3]), &'static str> {
        self.orbit.cartesian()
    }
}
