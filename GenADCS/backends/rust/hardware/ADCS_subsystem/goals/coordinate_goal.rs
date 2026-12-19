use crate::state_layout::{POSITION, VELOCITY};

use frames_native::gcrf_to_ecef_matrix_and_rate_native;
use nalgebra::Vector3;

use super::goal::{
    validate_reference_state, validate_vector, vec_dot, vec_norm, vec_scale, vec_sub, Goal,
    GoalReference,
};
use super::orbit_goal_base::{frame_reference, pointing_reference, unit_rate};

/// Exact reference: the line of sight differentiates the target through the
/// complete Earth-orientation matrix (GMST, precession, nutation) and the
/// spacecraft along its two-body orbit. With `constrain_roll` body +X follows
/// the velocity projected normal to the line of sight (the radial direction
/// when they are parallel), and the rate is the exact rate of that frame.
fn coordinate_reference(
    state: &[f64],
    epoch_jd: f64,
    mu: f64,
    target_ecef: [f64; 3],
    boresight: [f64; 3],
    constrain_roll: bool,
) -> Result<GoalReference, String> {
    let position = [state[POSITION], state[POSITION + 1], state[POSITION + 2]];
    let velocity = [state[VELOCITY], state[VELOCITY + 1], state[VELOCITY + 2]];
    let radius = vec_norm(position);
    if radius == 0.0 {
        return Err("coordinate goal is undefined at zero position".into());
    }
    let (rotation, rotation_rate) =
        gcrf_to_ecef_matrix_and_rate_native(epoch_jd, epoch_jd, 0.0, 0.0);
    let target_vector = Vector3::new(target_ecef[0], target_ecef[1], target_ecef[2]);
    let target = rotation.transpose() * target_vector;
    let target_rate = rotation_rate.transpose() * target_vector;
    let relative = vec_sub([target[0], target[1], target[2]], position);
    if vec_norm(relative) == 0.0 {
        return Err("spacecraft position coincides with coordinate target".into());
    }
    let (z_axis, z_dot) = unit_rate(
        relative,
        vec_sub([target_rate[0], target_rate[1], target_rate[2]], velocity),
    )?;
    if !constrain_roll {
        // Free roll uses no roll axis.
        let unused = [0.0; 3];
        return pointing_reference(state, z_axis, z_dot, unused, unused, boresight, false);
    }
    let mut x_raw = velocity;
    let mut x_dot_raw = vec_scale(position, -mu / radius.powi(3));
    if vec_norm(vec_sub(x_raw, vec_scale(z_axis, vec_dot(x_raw, z_axis)))) < 1e-12 {
        (x_raw, x_dot_raw) = unit_rate(position, velocity)?;
        if vec_norm(vec_sub(x_raw, vec_scale(z_axis, vec_dot(x_raw, z_axis)))) < 1e-12 {
            return Err("coordinate goal roll reference is degenerate".into());
        }
    }
    frame_reference(z_axis, z_dot, x_raw, x_dot_raw, boresight)
}

/// Track a fixed WGS84 latitude/longitude/altitude coordinate.
///
/// The body boresight (default +Z) points at the coordinate. A boresight
/// other than +Z rotates the +Z pointing frame by the minimal rotation taking
/// +Z to the boresight, as the orbit-relative goals do.
///
/// Roll is free by default: the shortest-arc rotation from the current
/// attitude, with the rate of the line of sight alone. With `constrain_roll`
/// body +X follows the velocity projected normal to the line of sight.
#[derive(Debug, Clone, Copy)]
pub struct CoordinateGoal {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub alt_km: f64,
    pub target_ecef_m: [f64; 3],
    boresight: [f64; 3],
    constrain_roll: bool,
}

impl CoordinateGoal {
    /// Leave roll free unless asked, as the orbit-relative goals do.
    pub const DEFAULT_CONSTRAIN_ROLL: bool = false;

    pub fn new(lat: f64, lon: f64, alt_km: Option<f64>) -> Result<Self, String> {
        let alt_km = alt_km.unwrap_or(0.0);
        if !lat.is_finite() || !lon.is_finite() || !alt_km.is_finite() {
            return Err("latitude, longitude, and altitude must be finite".into());
        }
        if !(-90.0..=90.0).contains(&lat) {
            return Err("latitude must be between -90 and 90 degrees".into());
        }
        if !(-180.0..=180.0).contains(&lon) {
            return Err("longitude must be between -180 and 180 degrees".into());
        }
        if alt_km < -crate::earth_constants::EARTH_EQUATORIAL_RADIUS_M / 1000.0 {
            return Err("altitude is below the WGS84 ellipsoid center".into());
        }
        let target_ecef_m = Self::geodetic_to_ecef(lat, lon, alt_km);
        Ok(Self {
            lat_deg: lat,
            lon_deg: lon,
            alt_km,
            target_ecef_m,
            boresight: [0.0, 0.0, 1.0],
            constrain_roll: Self::DEFAULT_CONSTRAIN_ROLL,
        })
    }

    /// Fix roll with the projected velocity (`true`) or leave it free (`false`).
    pub fn with_constrain_roll(mut self, constrain_roll: bool) -> Self {
        self.constrain_roll = constrain_roll;
        self
    }

    /// Whether the goal fixes roll.
    pub fn constrain_roll(&self) -> bool {
        self.constrain_roll
    }

    /// Point `boresight` (body frame, normalized; `None` keeps +Z) at the coordinate.
    pub fn with_boresight(mut self, boresight: Option<[f64; 3]>) -> Result<Self, String> {
        if let Some(b) = boresight {
            self.boresight = validate_vector(b, "boresight")?;
        }
        Ok(self)
    }

    /// Unit body boresight pointed at the coordinate.
    pub fn boresight(&self) -> [f64; 3] {
        self.boresight
    }

    pub fn geodetic_to_ecef(lat_deg: f64, lon_deg: f64, alt_km: f64) -> [f64; 3] {
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let semi_major = crate::earth_constants::EARTH_EQUATORIAL_RADIUS_M;
        let flattening = 1.0 / crate::earth_constants::WGS84_INVERSE_FLATTENING;
        let eccentricity_sq = flattening * (2.0 - flattening);
        let altitude_m = alt_km * 1000.0;
        let sin_lat = lat.sin();
        let cos_lat = lat.cos();
        let prime_vertical = semi_major / (1.0 - eccentricity_sq * sin_lat * sin_lat).sqrt();
        [
            (prime_vertical + altitude_m) * cos_lat * lon.cos(),
            (prime_vertical + altitude_m) * cos_lat * lon.sin(),
            (prime_vertical * (1.0 - eccentricity_sq) + altitude_m) * sin_lat,
        ]
    }
}

impl Goal for CoordinateGoal {
    fn rate_requires_attitude(&self) -> bool {
        !self.constrain_roll()
    }

    fn pointing_axis(&self) -> [f64; 3] {
        self.boresight()
    }

    fn reference(&self, state: &[f64], epoch_jd: f64, mu: f64) -> Result<GoalReference, String> {
        validate_reference_state(state)?;
        if !epoch_jd.is_finite() {
            return Err("epoch_jd must be finite".into());
        }
        coordinate_reference(
            state,
            epoch_jd,
            mu,
            self.target_ecef_m,
            self.boresight,
            self.constrain_roll,
        )
    }
}
