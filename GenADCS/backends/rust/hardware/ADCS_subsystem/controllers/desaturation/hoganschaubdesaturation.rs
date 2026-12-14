//! Hogan & Schaub continuous momentum management, JGCD 38(10) 1865-1871, 2015,
//! doi:10.2514/1.G000812. Targets are per wheel: `u_0 = k (h - h*)`.

use nalgebra::DMatrix;

use super::super::controller::{allocate_dipoles, read_first_sensor_body, SensorConfig};
use super::desaturation::{Desaturation, DESAT_HOGAN_SCHAUB};

/// `u_0 = k (h - h*)` with one target per wheel.
pub fn hogan_schaub_u0(wheel_momenta: &[f64], gain: f64, target_momenta: &[f64]) -> Vec<f64> {
    assert_eq!(
        wheel_momenta.len(),
        target_momenta.len(),
        "hogan_schaub_u0: target_momenta must have one entry per wheel"
    );
    wheel_momenta
        .iter()
        .zip(target_momenta)
        .map(|(&h, &t)| gain * (h - t))
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub fn hogan_schaub_mtq_dump(
    wheel_momenta: &[f64],
    wheel_axes: &[[f64; 3]],
    mtq_gain: f64,
    target_momenta: &[f64],
    readings: &[f64],
    sensor_config: &SensorConfig,
    mtq_pinv: &DMatrix<f64>,
    mtq_max_dipole: &[f64],
    dipole_commands: &mut [f64],
) {
    if mtq_gain <= 0.0 || dipole_commands.is_empty() {
        dipole_commands.fill(0.0);
        return;
    }
    let (ok_mag, b_body) = read_first_sensor_body(1, readings, sensor_config);
    if !ok_mag {
        dipole_commands.fill(0.0);
        return;
    }
    let b_sq = b_body[0] * b_body[0] + b_body[1] * b_body[1] + b_body[2] * b_body[2];
    if b_sq <= 1e-18 {
        dipole_commands.fill(0.0);
        return;
    }
    let mut h_err_body = [0.0; 3];
    for (w, &h) in wheel_momenta.iter().enumerate() {
        let diff = h - target_momenta[w];
        h_err_body[0] += wheel_axes[w][0] * diff;
        h_err_body[1] += wheel_axes[w][1] * diff;
        h_err_body[2] += wheel_axes[w][2] * diff;
    }
    let scale = mtq_gain / b_sq;
    let dipole_body = [
        scale * (h_err_body[1] * b_body[2] - h_err_body[2] * b_body[1]),
        scale * (h_err_body[2] * b_body[0] - h_err_body[0] * b_body[2]),
        scale * (h_err_body[0] * b_body[1] - h_err_body[1] * b_body[0]),
    ];
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
}

/// Desaturation momentum target: one value for every wheel, or one per wheel.
#[derive(Clone, Debug, PartialEq)]
pub enum DesatTarget {
    Scalar(f64),
    PerWheel(Vec<f64>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct HoganSchaubManagement {
    pub gain: f64,
    pub target: DesatTarget,
    pub mtq_gain: f64,
}

impl HoganSchaubManagement {
    /// Scalar target, broadcast to every wheel.
    pub fn new(gain: f64, target_momentum: f64, mtq_gain: f64) -> Result<Self, String> {
        Self::with_target(gain, DesatTarget::Scalar(target_momentum), mtq_gain)
    }

    /// One target per reaction wheel.
    pub fn new_per_wheel(
        gain: f64,
        target_momenta: Vec<f64>,
        mtq_gain: f64,
    ) -> Result<Self, String> {
        if target_momenta.is_empty() {
            return Err(
                "target_momentum must be a scalar or a non-empty per-wheel vector".into(),
            );
        }
        Self::with_target(gain, DesatTarget::PerWheel(target_momenta), mtq_gain)
    }

    fn with_target(gain: f64, target: DesatTarget, mtq_gain: f64) -> Result<Self, String> {
        if !gain.is_finite() || gain <= 0.0 {
            return Err("HoganSchaubManagement gain must be finite and positive".into());
        }
        let finite = match &target {
            DesatTarget::Scalar(t) => t.is_finite(),
            DesatTarget::PerWheel(v) => v.iter().all(|t| t.is_finite()),
        };
        if !finite {
            return Err("target_momentum must be finite".into());
        }
        if !mtq_gain.is_finite() || mtq_gain < 0.0 {
            return Err("mtq_gain must be finite and nonnegative".into());
        }
        Ok(Self {
            gain,
            target,
            mtq_gain,
        })
    }

    /// The scalar target, or `None` for per-wheel targets.
    pub fn target_momentum(&self) -> Option<f64> {
        match self.target {
            DesatTarget::Scalar(t) => Some(t),
            DesatTarget::PerWheel(_) => None,
        }
    }
}

impl Desaturation for HoganSchaubManagement {
    fn kind(&self) -> i32 {
        DESAT_HOGAN_SCHAUB
    }

    /// `[gain, target, mtq_gain]`; the target slot is NaN for per-wheel targets.
    fn to_params(&self) -> Vec<f64> {
        vec![
            self.gain,
            self.target_momentum().unwrap_or(f64::NAN),
            self.mtq_gain,
        ]
    }

    fn target_vector(&self, n_wheels: usize) -> Result<Vec<f64>, String> {
        match &self.target {
            DesatTarget::Scalar(t) => Ok(vec![*t; n_wheels]),
            DesatTarget::PerWheel(v) if v.len() == n_wheels => Ok(v.clone()),
            DesatTarget::PerWheel(v) => Err(format!(
                "target_momentum has {} entries but the satellite has {} reaction wheels",
                v.len(),
                n_wheels
            )),
        }
    }
}
