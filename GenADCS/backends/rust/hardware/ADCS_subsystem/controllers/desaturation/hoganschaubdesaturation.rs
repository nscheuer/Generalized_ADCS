//! Hogan & Schaub continuous momentum management, JGCD 38(10) 1865-1871, 2015,
//! doi:10.2514/1.G000812. Targets are per wheel: `u_0 = k (h - h*)`.

use nalgebra::DMatrix;

use super::super::controller::{allocate_dipoles, cross3, read_first_sensor_body, SensorConfig};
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

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Dump wheel momentum with the capacity an LP or QP allocation left over.
///
/// Adds equal and opposite wheel and magnetorquer torques to the commands, with
/// one factor in `[0, 1]` that keeps every actuator within its limit. One or two
/// wheels generally cannot cancel the magnetic torque and leave a net torque.
#[allow(clippy::too_many_arguments)]
pub fn add_leftover_mtq_dump(
    wheel_commands: &mut [f64],
    dipole_commands: &mut [f64],
    wheel_momenta: &[f64],
    wheel_axes: &[[f64; 3]],
    a_pinv: &DMatrix<f64>,
    mtq_gain: f64,
    target_momenta: &[f64],
    b_body: [f64; 3],
    mtq_axes: &[[f64; 3]],
    wheel_max_torque: &[f64],
    mtq_max_dipole: &[f64],
) {
    let b_sq = dot3(b_body, b_body);
    if mtq_gain <= 0.0 || wheel_commands.is_empty() || b_sq <= 1e-18 {
        return;
    }
    let mut h_err = [0.0; 3];
    for ((axis, &h), &target) in wheel_axes.iter().zip(wheel_momenta).zip(target_momenta) {
        for (total, &a) in h_err.iter_mut().zip(axis) {
            *total += a * (h - target);
        }
    }
    let b_hat = b_body.map(|b| b / b_sq.sqrt());
    let along = dot3(h_err, b_hat);
    let tau_mtq: [f64; 3] = std::array::from_fn(|i| -mtq_gain * (h_err[i] - along * b_hat[i]));

    // Least-squares dipoles for tau_mtq = sum_j u_j (a_j x B). Every torque is
    // perpendicular to B, so solve the 2x2 system in that plane.
    let mut k = 0;
    for i in 1..3 {
        if b_hat[i].abs() < b_hat[k].abs() {
            k = i;
        }
    }
    let mut axis = [0.0; 3];
    axis[k] = 1.0;
    let raw = cross3(b_hat, axis);
    let e1 = raw.map(|v| v / dot3(raw, raw).sqrt());
    let e2 = cross3(b_hat, e1);
    let g: Vec<[f64; 2]> = mtq_axes
        .iter()
        .zip(mtq_max_dipole)
        .map(|(&axis, &limit)| {
            if limit <= 0.0 {
                return [0.0; 2];
            }
            let column = cross3(axis, b_body);
            [dot3(e1, column), dot3(e2, column)]
        })
        .collect();
    let (mut s11, mut s12, mut s22) = (0.0, 0.0, 0.0);
    for c in &g {
        s11 += c[0] * c[0];
        s12 += c[0] * c[1];
        s22 += c[1] * c[1];
    }
    let largest = 0.5 * (s11 + s22) + (0.5 * (s11 - s22)).hypot(s12);
    if largest <= 0.0 {
        return;
    }
    let (t1, t2) = (dot3(e1, tau_mtq), dot3(e2, tau_mtq));
    let det = s11 * s22 - s12 * s12;
    let x = if det > 1e-12 * largest * largest {
        [(s22 * t1 - s12 * t2) / det, (s11 * t2 - s12 * t1) / det]
    } else {
        // The magnetorquers produce torque along one line only.
        let scale = largest * largest;
        [(s11 * t1 + s12 * t2) / scale, (s12 * t1 + s22 * t2) / scale]
    };
    let d_mtq: Vec<f64> = g.iter().map(|c| c[0] * x[0] + c[1] * x[1]).collect();
    let d_rw: Vec<f64> = (0..wheel_commands.len())
        .map(|i| -(0..3).map(|c| a_pinv[(i, c)] * tau_mtq[c]).sum::<f64>())
        .collect();

    let mut scale = 1.0_f64;
    for (commands, deltas, limits) in [
        (&*wheel_commands, &d_rw, wheel_max_torque),
        (&*dipole_commands, &d_mtq, mtq_max_dipole),
    ] {
        for ((&command, &delta), &limit) in commands.iter().zip(deltas).zip(limits) {
            if delta != 0.0 {
                scale = scale.min((limit.copysign(delta) - command) / delta);
            }
        }
    }
    if scale <= 0.0 {
        return;
    }
    for (commands, deltas, limits) in [
        (wheel_commands, &d_rw, wheel_max_torque),
        (dipole_commands, &d_mtq, mtq_max_dipole),
    ] {
        for ((command, &delta), &limit) in commands.iter_mut().zip(deltas).zip(limits) {
            *command = (*command + scale * delta).max(-limit).min(limit);
        }
    }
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
