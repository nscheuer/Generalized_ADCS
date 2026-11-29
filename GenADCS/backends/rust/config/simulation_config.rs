/// Backend selection for simulation execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimulationBackend {
    Python,
    C,
    Rust,
    Jax,
}

impl SimulationBackend {
    /// Parse a backend identifier string into a `SimulationBackend`.
    pub fn parse(value: &str) -> Result<Self, &'static str> {
        match value {
            "Python" => Ok(Self::Python),
            "C" => Ok(Self::C),
            "Rust" => Ok(Self::Rust),
            "JAX" => Ok(Self::Jax),
            _ => Err("backend must be Python, C, Rust, or JAX"),
        }
    }

    /// Return the canonical string representation of the backend.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Python => "Python",
            Self::C => "C",
            Self::Rust => "Rust",
            Self::Jax => "JAX",
        }
    }
}

/// Top-level simulation configuration specifying the backend and epoch.
#[derive(Clone, Debug, PartialEq)]
pub struct SimulationConfig {
    /// Canonical execution backend name.
    pub backend: String,
    /// Initial simulation epoch as a Julian date.
    pub julian_date: f64,
}

impl SimulationConfig {
    /// Create a new `SimulationConfig`, validating the backend identifier.
    pub fn new(backend: &str, julian_date: f64) -> Result<Self, &'static str> {
        Ok(Self {
            backend: SimulationBackend::parse(backend)?.as_str().to_owned(),
            julian_date,
        })
    }
}
