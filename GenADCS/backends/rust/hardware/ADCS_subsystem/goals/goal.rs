use crate::state_layout::BASE_SIZE;

use std::sync::Arc;

use math_native::{dcm_to_quaternion_native, quaternion_to_dcm_native};
use nalgebra::{Matrix3, RowVector3};

use super::bfield_goal_base::GoalFieldModel;

/// Default Earth gravitational parameter (m^3 / s^2).
pub const DEFAULT_MU: f64 = crate::earth_constants::EARTH_MU_M3_S2;

/// Result of evaluating an attitude-reference goal: `(quaternion, body_rate)`.
pub type GoalReference = (Option<[f64; 4]>, Option<[f64; 3]>);

/// Contract for pure-Rust attitude-reference goals.
pub trait Goal {
    /// Require navigation unless the reference is independent of position and velocity.
    fn requires_orbit(&self) -> bool {
        true
    }

    /// Is there an attitude target for feedback, in addition to any rate target?
    fn requires_attitude_feedback(&self) -> bool {
        true
    }

    /// Does the body-frame reference rate depend on the current attitude?
    fn rate_requires_attitude(&self) -> bool {
        false
    }

    /// Body axis aligned with the primary inertial direction by reference().
    fn pointing_axis(&self) -> [f64; 3] {
        [0.0, 0.0, 1.0]
    }

    /// Return desired `(q_body_from_inertial, omega_body)`; `None` means unset.
    fn reference(&self, state: &[f64], epoch_jd: f64, mu: f64) -> Result<GoalReference, String>;

    /// Attach the simulation's magnetic field model; a no-op for goals that
    /// do not use one.
    fn bind_magnetic_field(&self, _field: &Arc<dyn GoalFieldModel>) {}

    /// Whether `reference` needs a bound magnetic field model.
    fn requires_magnetic_field(&self) -> bool {
        false
    }
}

/// Validate that `state` has a finite 13-element prefix with nonzero quaternion.
pub fn validate_reference_state(state: &[f64]) -> Result<(), String> {
    if state.len() < BASE_SIZE || !state.iter().all(|v| v.is_finite()) {
        return Err("goal state must have a finite 13-element spacecraft-state prefix".into());
    }
    let q_norm_sq =
        state[0] * state[0] + state[1] * state[1] + state[2] * state[2] + state[3] * state[3];
    if q_norm_sq == 0.0 {
        return Err("goal state quaternion must be nonzero".into());
    }
    Ok(())
}

/// Validate and normalize a scalar-first Hamilton quaternion.
pub fn validate_quaternion(quaternion: [f64; 4]) -> Result<[f64; 4], String> {
    if !quaternion.iter().all(|v| v.is_finite()) {
        return Err("quaternion must be a finite 4-element vector".into());
    }
    let norm = (quaternion[0] * quaternion[0]
        + quaternion[1] * quaternion[1]
        + quaternion[2] * quaternion[2]
        + quaternion[3] * quaternion[3])
        .sqrt();
    if norm == 0.0 {
        return Err("quaternion must be nonzero".into());
    }
    Ok([
        quaternion[0] / norm,
        quaternion[1] / norm,
        quaternion[2] / norm,
        quaternion[3] / norm,
    ])
}

/// Validate and normalize a finite nonzero 3-vector.
pub fn validate_vector(vector: [f64; 3], name: &str) -> Result<[f64; 3], String> {
    if !vector.iter().all(|v| v.is_finite()) {
        return Err(format!("{name} must be a finite 3-element vector"));
    }
    let norm = vec_norm(vector);
    if norm == 0.0 {
        return Err(format!("{name} must be nonzero"));
    }
    Ok([vector[0] / norm, vector[1] / norm, vector[2] / norm])
}

#[inline]
pub(crate) fn vec_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn vec_norm(a: [f64; 3]) -> f64 {
    vec_dot(a, a).sqrt()
}

#[inline]
pub(crate) fn vec_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn vec_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn vec_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn vec_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn dcm_from_rows(row0: [f64; 3], row1: [f64; 3], row2: [f64; 3]) -> Matrix3<f64> {
    Matrix3::from_rows(&[
        RowVector3::from(row0),
        RowVector3::from(row1),
        RowVector3::from(row2),
    ])
}

/// Build right-handed triads from `(primary, secondary)` in inertial and body frames
/// and return `dcm_to_quaternion(body_basis * inertial_basis.T)`.
pub(crate) fn triad_quaternion(
    inertial_primary: [f64; 3],
    inertial_secondary: [f64; 3],
    body_primary: [f64; 3],
    body_secondary: [f64; 3],
) -> Result<[f64; 4], String> {
    let i0 = inertial_primary;
    let i1_raw = vec_sub(
        inertial_secondary,
        vec_scale(i0, vec_dot(inertial_secondary, i0)),
    );
    let i1_norm = vec_norm(i1_raw);
    let i1 = vec_scale(i1_raw, 1.0 / i1_norm);
    let i2 = vec_cross(i0, i1);

    let b0 = body_primary;
    let b1_raw = vec_sub(body_secondary, vec_scale(b0, vec_dot(body_secondary, b0)));
    let b1_norm = vec_norm(b1_raw);
    let b1 = vec_scale(b1_raw, 1.0 / b1_norm);
    let b2 = vec_cross(b0, b1);

    // basis = [v0 | v1 | v2] (columns), so body_basis * inertial_basis.T
    let inertial_basis = Matrix3::from_columns(&[i0.into(), i1.into(), i2.into()]);
    let body_basis = Matrix3::from_columns(&[b0.into(), b1.into(), b2.into()]);
    let dcm = body_basis * inertial_basis.transpose();
    dcm_to_quaternion_native(dcm).map_err(|e| e.to_string())
}

/// Return shortest-arc inertial-to-body quaternion aligning `body_dir` to `inertial_dir`.
pub(crate) fn shortest_arc_goal_quaternion(
    q_cur: [f64; 4],
    inertial_dir: [f64; 3],
    body_dir: [f64; 3],
) -> [f64; 4] {
    let q_norm =
        (q_cur[0] * q_cur[0] + q_cur[1] * q_cur[1] + q_cur[2] * q_cur[2] + q_cur[3] * q_cur[3])
            .sqrt();
    let q = [
        q_cur[0] / q_norm,
        q_cur[1] / q_norm,
        q_cur[2] / q_norm,
        q_cur[3] / q_norm,
    ];
    let dcm_cur = quaternion_to_dcm_native(q);
    let mut u_b = [
        dcm_cur[(0, 0)] * inertial_dir[0]
            + dcm_cur[(0, 1)] * inertial_dir[1]
            + dcm_cur[(0, 2)] * inertial_dir[2],
        dcm_cur[(1, 0)] * inertial_dir[0]
            + dcm_cur[(1, 1)] * inertial_dir[1]
            + dcm_cur[(1, 2)] * inertial_dir[2],
        dcm_cur[(2, 0)] * inertial_dir[0]
            + dcm_cur[(2, 1)] * inertial_dir[1]
            + dcm_cur[(2, 2)] * inertial_dir[2],
    ];
    let u_b_norm = vec_norm(u_b);
    if u_b_norm > 0.0 {
        u_b = vec_scale(u_b, 1.0 / u_b_norm);
    }

    let c = vec_dot(u_b, body_dir);
    let v_raw = vec_cross(u_b, body_dir);
    // Near opposition the cross product is mostly rounding error; its part
    // along the boresight tilts the slew. Keep only the perpendicular part.
    let v = vec_sub(v_raw, vec_scale(body_dir, vec_dot(v_raw, body_dir)));
    let sin2 = vec_dot(v, v);
    // Near opposition 1 + cos(theta) can round to zero while the axis
    // is still well resolved. Use sin²(theta) / (1 - cos(theta)) instead.
    let tol = 4.0 * f64::EPSILON;
    let dq = if c < 0.0 && sin2 <= tol * tol {
        let e = if body_dir[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let k_raw = vec_cross(body_dir, e);
        let k = vec_scale(k_raw, 1.0 / vec_norm(k_raw));
        [0.0, k[0], k[1], k[2]]
    } else {
        let scalar = if c < 0.0 { sin2 / (1.0 - c) } else { 1.0 + c };
        let raw = [scalar, v[0], v[1], v[2]];
        let n = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]).sqrt();
        [raw[0] / n, raw[1] / n, raw[2] / n, raw[3] / n]
    };

    let q_goal = [
        dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2] - dq[3] * q[3],
        dq[0] * q[1] + dq[1] * q[0] + dq[2] * q[3] - dq[3] * q[2],
        dq[0] * q[2] - dq[1] * q[3] + dq[2] * q[0] + dq[3] * q[1],
        dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1] + dq[3] * q[0],
    ];
    let n = (q_goal[0] * q_goal[0]
        + q_goal[1] * q_goal[1]
        + q_goal[2] * q_goal[2]
        + q_goal[3] * q_goal[3])
        .sqrt();
    [q_goal[0] / n, q_goal[1] / n, q_goal[2] / n, q_goal[3] / n]
}
