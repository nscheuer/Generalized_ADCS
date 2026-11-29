/// Internal actuator state storing reaction wheel angular momenta.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InternalState {
    /// Reaction wheel angular momenta in N*m*s.
    pub wheel_momentum: Vec<f64>,
}

impl InternalState {
    /// Construct a validated `InternalState` from reaction wheel angular momenta.
    pub fn new(wheel_momentum: Vec<f64>) -> Result<Self, &'static str> {
        if wheel_momentum.iter().any(|value| !value.is_finite()) {
            return Err("wheel_momentum must contain only finite values");
        }
        Ok(Self { wheel_momentum })
    }
}
