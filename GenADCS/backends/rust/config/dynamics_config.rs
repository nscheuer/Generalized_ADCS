/// Native summary of configured force and torque model kinds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DynamicsConfigCore {
    /// Names of configured force model kinds.
    pub force_model_kinds: Vec<String>,
    /// Names of configured torque model kinds.
    pub torque_model_kinds: Vec<String>,
}

impl DynamicsConfigCore {
    /// Create a new `DynamicsConfigCore` from force and torque model kind lists.
    pub fn new(force_model_kinds: Vec<String>, torque_model_kinds: Vec<String>) -> Self {
        Self {
            force_model_kinds,
            torque_model_kinds,
        }
    }
}
