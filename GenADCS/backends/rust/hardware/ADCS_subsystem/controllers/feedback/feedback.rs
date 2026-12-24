use nalgebra::{Matrix3, SymmetricEigen};

pub const FB_MRP_FEEDBACK_LINEARIZED: i32 = 1;
pub const FB_QUATERNION_PD: i32 = 2;

pub type Mat3 = [[f64; 3]; 3];

#[derive(Clone, Copy, Debug)]
pub enum GainInput {
    Scalar(f64),
    Vector([f64; 3]),
    Matrix(Mat3),
}

impl From<f64> for GainInput {
    fn from(value: f64) -> Self {
        Self::Scalar(value)
    }
}

impl From<[f64; 3]> for GainInput {
    fn from(value: [f64; 3]) -> Self {
        Self::Vector(value)
    }
}

impl From<Mat3> for GainInput {
    fn from(value: Mat3) -> Self {
        Self::Matrix(value)
    }
}

pub(crate) fn finite_gain_matrix(value: GainInput, name: &str) -> Result<Mat3, String> {
    let mat = match value {
        GainInput::Scalar(s) => [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]],
        GainInput::Vector(v) => [[v[0], 0.0, 0.0], [0.0, v[1], 0.0], [0.0, 0.0, v[2]]],
        GainInput::Matrix(m) => m,
    };

    if !mat.iter().flatten().all(|v| v.is_finite()) {
        return Err(format!("{name} must be finite"));
    }
    Ok(mat)
}

/// Explicit symmetric positive definite (true) or semidefinite (false) check.
pub fn to_gain_matrix(value: GainInput, name: &str, require_spd: bool) -> Result<Mat3, String> {
    let mat = finite_gain_matrix(value, name)?;
    let scale = mat.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);

    // Normalize only for the explicit definiteness check, leaving the input intact.
    let scaled = Matrix3::from_fn(|i, j| mat[i][j] / if scale > 0.0 { scale } else { 1.0 });
    if (scaled - scaled.transpose()).norm() > 1e-8 * scaled.norm() {
        return Err(format!("{name} must be symmetric"));
    }
    let sym = 0.5 * (scaled + scaled.transpose());
    let eig = SymmetricEigen::new(sym);
    let min_eig = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if require_spd && min_eig <= 0.0 {
        return Err(format!("{name} must be positive definite"));
    }
    // Allow roundoff in a damping null direction, relative to the gain scale.
    if !require_spd && min_eig < -1e-12 {
        return Err(format!("{name} must be positive semidefinite"));
    }
    Ok(mat)
}

pub trait Feedback: Send + Sync {
    fn kind(&self) -> i32;
    fn to_matrices(&self) -> (Mat3, Mat3);
}

#[cfg(test)]
mod tests {
    use super::{to_gain_matrix, GainInput};

    fn diag(a: f64, b: f64, c: f64) -> GainInput {
        GainInput::Matrix([
            [a, 0.0, 0.0],
            [0.0, b, 0.0],
            [0.0, 0.0, c],
        ])
    }

    #[test]
    fn singular_gain_is_semidefinite_but_not_definite() {
        let singular = diag(1.0, 2.0, 0.0);
        assert!(to_gain_matrix(singular, "kp", true).is_err());
        assert!(to_gain_matrix(singular, "kp", false).is_ok());
    }

    #[test]
    fn zero_gain_is_semidefinite_but_not_definite() {
        assert!(to_gain_matrix(diag(0.0, 0.0, 0.0), "kp", true).is_err());
        assert!(to_gain_matrix(diag(0.0, 0.0, 0.0), "kp", false).is_ok());
    }

    #[test]
    fn negative_eigenvalue_is_neither() {
        assert!(to_gain_matrix(diag(1.0, -1.0, 1.0), "kp", true).is_err());
        assert!(to_gain_matrix(diag(1.0, -1.0, 1.0), "kp", false).is_err());
    }

    #[test]
    fn positive_definite_gain_passes_both_checks() {
        assert!(to_gain_matrix(diag(1.0, 2.0, 3.0), "kp", true).is_ok());
        assert!(to_gain_matrix(diag(1.0, 2.0, 3.0), "kp", false).is_ok());
    }

    #[test]
    fn nonsymmetric_gain_is_rejected() {
        let skewed = GainInput::Matrix([
            [1.0, 0.5, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        assert!(to_gain_matrix(skewed, "kp", false).is_err());
    }
}
