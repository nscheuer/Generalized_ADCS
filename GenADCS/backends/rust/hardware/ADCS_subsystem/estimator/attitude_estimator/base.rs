//! Validated initial state shared by attitude estimators.

use super::process_model::PropagationOptions;
use math_native::qnorm as norm4;

pub type Mat6 = [[f64; 6]; 6];
pub type Mat3 = [[f64; 3]; 3];

pub const DIAGNOSTIC_FIELDS: &[&str] = &[
    "estimated_attitude",
    "estimated_rate",
    "estimated_covariance",
    "estimated_attitude_covariance",
    "estimated_rate_covariance",
    "measurement_innovation",
    "measurement_innovation_covariance",
    "normalized_innovation_squared",
    "normalized_estimation_error_squared",
    "measurement_residual",
    "kalman_gain",
    "expected_reading_missing",
    "skipped_measurements",
];

#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeEstimator {
    pub quaternion: [f64; 4],
    pub rate: [f64; 3],
    pub covariance: Mat6,
    pub acceleration_psd: Mat3,
    pub record: Vec<String>,
    /// Mean propagation of the plain filters (default: rigid-body dynamics).
    pub options: PropagationOptions,
}

impl AttitudeEstimator {
    pub fn new(
        quaternion: [f64; 4],
        rate: [f64; 3],
        covariance: Mat6,
        acceleration_psd: Mat3,
        record: Vec<String>,
    ) -> Result<Self, &'static str> {
        if !quaternion.iter().all(|x| x.is_finite()) {
            return Err("quaternion must be a finite nonzero Hamilton 4-vector");
        }
        let qnorm = norm4(quaternion);
        if qnorm == 0.0 {
            return Err("quaternion must be a finite nonzero Hamilton 4-vector");
        }
        if !rate.iter().all(|x| x.is_finite()) {
            return Err("rate must be a finite 3-vector");
        }
        if !is_psd(&covariance) {
            return Err("covariance must be finite, symmetric and positive semidefinite");
        }
        if !is_psd(&acceleration_psd) {
            return Err("acceleration_psd must be finite, symmetric and positive semidefinite");
        }
        if record
            .iter()
            .any(|name| !DIAGNOSTIC_FIELDS.contains(&name.as_str()))
        {
            return Err("unknown estimator diagnostic field");
        }
        Ok(Self {
            quaternion: quaternion.map(|x| x / qnorm),
            rate,
            covariance,
            acceleration_psd,
            record,
            options: PropagationOptions::default(),
        })
    }

    /// Set the propagation options of a plain filter.
    pub fn with_options(mut self, options: PropagationOptions) -> Self {
        self.options = options;
        self
    }

    pub fn prepare(&self) -> ([f64; 4], [f64; 3], Mat6, Mat3) {
        (
            self.quaternion,
            self.rate,
            self.covariance,
            self.acceleration_psd,
        )
    }
}

pub(crate) fn symmetric3(a: Mat3) -> bool {
    (0..3).all(|i| (0..3).all(|j| close(a[i][j], a[j][i])))
}
pub(crate) fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-8 + 1e-5 * b.abs()
}

// Scale by the standard deviations before testing symmetry and PSD.
// Constructors have checked the shape. A zero variance forces its row and column to zero.
pub(crate) fn is_psd<Row: AsRef<[f64]>>(rows: &[Row]) -> bool {
    let n = rows.len();
    let tol = 64.0 * n as f64 * f64::EPSILON;
    let scale: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, row)| row.as_ref()[i].sqrt())
        .collect();
    if !scale.iter().all(|x| x.is_finite()) {
        return false;
    }
    let mut corr = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let value = rows[i].as_ref()[j];
            if scale[i] == 0.0 || scale[j] == 0.0 {
                if value != 0.0 {
                    return false;
                }
            } else {
                let c = value / scale[i] / scale[j];
                if !c.is_finite() || c.abs() > 1.0 + tol {
                    return false;
                }
                corr[i][j] = c;
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            if (corr[i][j] - corr[j][i]).abs() > tol {
                return false;
            }
            let mean = (corr[i][j] + corr[j][i]) * 0.5;
            corr[i][j] = mean;
            corr[j][i] = mean;
        }
    }
    min_eigenvalue(corr) >= -tol
}

// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
pub(crate) fn min_eigenvalue(mut a: Vec<Vec<f64>>) -> f64 {
    let n = a.len();
    for _ in 0..(64 * n * n) {
        let mut p = 0;
        let mut q = 1;
        let mut largest = 0.0_f64;
        for i in 0..n {
            for j in i + 1..n {
                if a[i][j].abs() > largest {
                    largest = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if largest < 1e-15 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..n {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
    }
    (0..n).map(|i| a[i][i]).fold(f64::INFINITY, f64::min)
}
