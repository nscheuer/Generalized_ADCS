use frames_native::ecef_to_gcrf_matrix_native;
use math_native::dcm_to_quaternion_native;
use nalgebra::{Matrix3, Vector3};

use super::coordinate_goal::{finish_dcm, CoordinateGoal};
use super::goal::{
    validate_reference_state, vec_add, vec_cross, vec_dot, vec_norm, vec_scale, vec_sub, Goal,
    GoalReference,
};
use super::kepler::keplerian_step_native;
use super::orbit_goal_base::pointing_reference;

/// Earth rotation rate relative to inertial space, as in the atmosphere model.
const EARTH_RATE: f64 = frames_native::EARTH_ROTATION_RATE_RAD_S;
const WGS84_SEMI_MAJOR_M: f64 = crate::earth_constants::EARTH_EQUATORIAL_RADIUS_M;
const WGS84_SEMI_MINOR_M: f64 =
    WGS84_SEMI_MAJOR_M * (1.0 - 1.0 / crate::earth_constants::WGS84_INVERSE_FLATTENING);
/// Limb margin: the spacecraft is at least 1 degree above the horizon as seen
/// from the aim point (sin(1 deg)).
const MIN_SIN_ELEVATION: f64 = 0.01745240643728351;
const NEWTON_ITERATIONS: usize = 20;
const NEWTON_TOLERANCE_S: f64 = 1e-9;

fn rotate_about_z(vector: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    [
        c * vector[0] - s * vector[1],
        s * vector[0] + c * vector[1],
        vector[2],
    ]
}

/// Multiply by D = diag(1, 1, a²/b²) for the WGS84 quadric.
fn wgs84_metric(v: [f64; 3]) -> [f64; 3] {
    let ratio = WGS84_SEMI_MAJOR_M / WGS84_SEMI_MINOR_M;
    [v[0], v[1], v[2] * (ratio * ratio)]
}

/// Radial WGS84 intercept and its two time derivatives in inertial axes.
fn ground_kinematics(r: [f64; 3], v: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    // Project p = a r / sqrt(r.Dr). The radial Kepler acceleration cancels.
    let dr = wgs84_metric(r);
    let rr = vec_dot(r, dr);
    let scale = WGS84_SEMI_MAJOR_M / rr.sqrt();
    let alpha = vec_dot(v, dr) / rr;
    let beta = vec_dot(v, wgs84_metric(v)) / rr;
    let rate = vec_sub(v, vec_scale(r, alpha));
    let acceleration = vec_sub(
        vec_scale(r, 3.0 * alpha * alpha - beta),
        vec_scale(v, 2.0 * alpha),
    );
    (
        vec_scale(r, scale),
        vec_scale(rate, scale),
        vec_scale(acceleration, scale),
    )
}

fn unit(vector: [f64; 3]) -> [f64; 3] {
    vec_scale(vector, 1.0 / vec_norm(vector))
}

/// Frame with body +Z on `z_axis` and +X along the projected velocity.
fn line_of_sight_dcm(
    position: [f64; 3],
    velocity: [f64; 3],
    z_axis: [f64; 3],
) -> Result<Matrix3<f64>, String> {
    let mut x_raw = vec_sub(velocity, vec_scale(z_axis, vec_dot(velocity, z_axis)));
    let mut x_norm = vec_norm(x_raw);
    if x_norm < 1e-12 {
        let radial = unit(position);
        x_raw = vec_sub(radial, vec_scale(z_axis, vec_dot(radial, z_axis)));
        x_norm = vec_norm(x_raw);
    }
    if x_norm < 1e-12 {
        return Err("coordinate FMC roll reference is degenerate".into());
    }
    Ok(finish_dcm(z_axis, x_raw, x_norm))
}

#[derive(Clone, Copy)]
struct LineOfSight {
    valid: bool,
    direction: [f64; 3],
    cos_off_nadir: f64,
    sin_elevation: f64,
    closest_offset: f64,
}

/// Forward-motion-compensation line of sight for one orbit state.
///
/// `position` and `velocity` are in an inertial frame whose axes coincide with
/// the Earth-fixed axes when `earth_angle` is zero; an Earth-fixed vector `p`
/// sits at `Rz(earth_angle + rate * s) p` after `s` seconds. The orbit is
/// moved to other times with a two-body Kepler step.
fn fmc_line_of_sight(
    position: [f64; 3],
    velocity: [f64; 3],
    earth_angle: f64,
    target_ground: [f64; 3],
    height_m: f64,
    mu: f64,
    fmc_level: f64,
    offset_guess: f64,
) -> Result<LineOfSight, String> {
    let mut result = LineOfSight {
        valid: false,
        direction: [0.0; 3],
        cos_off_nadir: 0.0,
        sin_elevation: 0.0,
        closest_offset: offset_guess,
    };
    // 1. Newton on the squared chord between two WGS84 surface points.
    let mut offset = offset_guess;
    let mut converged = false;
    for _ in 0..NEWTON_ITERATIONS {
        let (closest_position, closest_velocity) =
            keplerian_step_native(position, velocity, mu, offset)?;
        let target = rotate_about_z(target_ground, earth_angle + EARTH_RATE * offset);
        let target_velocity = [-EARTH_RATE * target[1], EARTH_RATE * target[0], 0.0];
        let target_acceleration = [
            -EARTH_RATE * target_velocity[1],
            EARTH_RATE * target_velocity[0],
            0.0,
        ];
        let (ground, rate, acceleration) = ground_kinematics(closest_position, closest_velocity);
        let separation = vec_sub(ground, target);
        let separation_rate = vec_sub(rate, target_velocity);
        let slope = vec_dot(separation_rate, separation_rate)
            + vec_dot(separation, vec_sub(acceleration, target_acceleration));
        if !(slope > 0.0) {
            result.closest_offset = offset;
            return Ok(result);
        }
        let change = vec_dot(separation, separation_rate) / slope;
        offset -= change;
        if change.abs() <= NEWTON_TOLERANCE_S {
            converged = true;
            break;
        }
    }
    result.closest_offset = offset;
    if !converged {
        return Ok(result);
    }

    // 2. Earth-fixed sub-satellite directions at closest approach and at the
    //    slowed time tau = t_c + (t - t_c) / n, i.e. (1 - 1/n) of the way from
    //    now to closest approach.
    let (closest_position, _) = keplerian_step_native(position, velocity, mu, offset)?;
    let sub_closest = unit(rotate_about_z(
        closest_position,
        -(earth_angle + EARTH_RATE * offset),
    ));
    let slowed_offset = offset * (1.0 - 1.0 / fmc_level);
    let (slowed_position, _) = keplerian_step_native(position, velocity, mu, slowed_offset)?;
    let sub_slowed = unit(rotate_about_z(
        slowed_position,
        -(earth_angle + EARTH_RATE * slowed_offset),
    ));

    // 3. Carry the target along the ground track by the rotation that takes the
    //    closest-approach sub-point to the slowed sub-point.
    let target_unit = unit(target_ground);
    let axis = vec_cross(sub_closest, sub_slowed);
    let cos_arc = vec_dot(sub_closest, sub_slowed);
    let aim_unit = unit(vec_add(
        vec_add(
            vec_scale(target_unit, cos_arc),
            vec_cross(axis, target_unit),
        ),
        vec_scale(axis, vec_dot(axis, target_unit) / (1.0 + cos_arc)),
    ));
    // Add geodetic height along the local vertical at the new surface point.
    let gradient = wgs84_metric(aim_unit);
    let radius = WGS84_SEMI_MAJOR_M / vec_dot(aim_unit, gradient).sqrt();
    let normal = unit(gradient);
    let aim = vec_add(vec_scale(aim_unit, radius), vec_scale(normal, height_m));

    // 4. Line of sight, off-nadir angle and elevation at the aim point.
    let position_fixed = rotate_about_z(position, -earth_angle);
    let relative = vec_sub(aim, position_fixed);
    let distance = vec_norm(relative);
    if distance == 0.0 {
        return Ok(result);
    }
    result.cos_off_nadir = -vec_dot(relative, position_fixed) / (distance * vec_norm(position));
    result.sin_elevation = -vec_dot(relative, normal) / distance;
    result.direction = rotate_about_z(vec_scale(relative, 1.0 / distance), earth_angle);
    result.valid = true;
    Ok(result)
}

/// Forward-motion compensation over a geodetic coordinate.
///
/// With `t_c` the closest WGS84 ground-track approach, body +Z points at
/// the ground point that the target's along-track position had at the slowed
/// time `tau = t_c + (t - t_c) / fmc_level`. The footprint follows the ground
/// track at `1 / fmc_level` of the ground speed and crosses the target at
/// `t_c`. Outside the pass window (target above the horizon, line of sight
/// within `max_off_nadir_deg` of nadir and at least 1 degree inside the limb)
/// the goal returns nadir pointing. Body +X follows the velocity projected
/// normal to the line of sight; `with_constrain_roll(false)` leaves roll free,
/// as in [`CoordinateGoal`].
#[derive(Debug, Clone, Copy)]
pub struct CoordinateFMCGoal {
    pub coordinate: CoordinateGoal,
    pub fmc_level: f64,
    pub max_off_nadir_deg: f64,
}

impl CoordinateFMCGoal {
    /// Imagers need the footprint motion along a known body axis (+X).
    pub const DEFAULT_CONSTRAIN_ROLL: bool = true;

    pub fn new(
        lat: f64,
        lon: f64,
        alt_km: Option<f64>,
        fmc_level: Option<f64>,
        max_off_nadir_deg: Option<f64>,
    ) -> Result<Self, String> {
        let coordinate = CoordinateGoal::new(lat, lon, alt_km)?
            .with_constrain_roll(Self::DEFAULT_CONSTRAIN_ROLL);
        let fmc_level = fmc_level.unwrap_or(1.0);
        if !fmc_level.is_finite() || fmc_level < 1.0 {
            return Err("fmc_level must be a finite number of at least 1".into());
        }
        let max_off_nadir_deg = max_off_nadir_deg.unwrap_or(45.0);
        if !(max_off_nadir_deg > 0.0 && max_off_nadir_deg < 90.0) {
            return Err("max_off_nadir_deg must be greater than 0 and less than 90".into());
        }
        Ok(Self {
            coordinate,
            fmc_level,
            max_off_nadir_deg,
        })
    }

    /// Fix roll with the projected velocity (`true`) or leave it free (`false`).
    pub fn with_constrain_roll(mut self, constrain_roll: bool) -> Self {
        self.coordinate = self.coordinate.with_constrain_roll(constrain_roll);
        self
    }

    /// Whether the goal fixes roll.
    pub fn constrain_roll(&self) -> bool {
        self.coordinate.constrain_roll()
    }
}

impl Goal for CoordinateFMCGoal {
    fn rate_requires_attitude(&self) -> bool {
        !self.constrain_roll()
    }

    fn reference(&self, state: &[f64], epoch_jd: f64, mu: f64) -> Result<GoalReference, String> {
        validate_reference_state(state)?;
        if !epoch_jd.is_finite() {
            return Err("epoch_jd must be finite".into());
        }
        let position_gcrf = Vector3::new(state[7], state[8], state[9]);
        let velocity_gcrf = Vector3::new(state[10], state[11], state[12]);
        if position_gcrf.norm() == 0.0 {
            return Err("coordinate FMC goal is undefined at zero position".into());
        }
        // Work in the inertial frame that coincides with the Earth-fixed frame now.
        let gcrf_to_frame = ecef_to_gcrf_matrix_native(epoch_jd, epoch_jd, 0.0, 0.0).transpose();
        let p = gcrf_to_frame * position_gcrf;
        let v = gcrf_to_frame * velocity_gcrf;
        let position = [p[0], p[1], p[2]];
        let velocity = [v[0], v[1], v[2]];
        let target_ground =
            CoordinateGoal::geodetic_to_ecef(self.coordinate.lat_deg, self.coordinate.lon_deg, 0.0);
        let height_m = self.coordinate.alt_km * 1000.0;

        // Half-width of the central difference that gives the reference rate.
        let step = 0.25;
        let (plus_position, plus_velocity) = keplerian_step_native(position, velocity, mu, step)?;
        let (minus_position, minus_velocity) =
            keplerian_step_native(position, velocity, mu, -step)?;

        let mut in_pass = false;
        let mut z_axis = [0.0; 3];
        let mut z_plus = [0.0; 3];
        let mut z_minus = [0.0; 3];
        // Use the WGS84 tangent plane at the specified target.
        let up = wgs84_metric(target_ground);
        if vec_dot(vec_sub(position, target_ground), up) >= height_m * vec_norm(up) {
            let now = fmc_line_of_sight(
                position,
                velocity,
                0.0,
                target_ground,
                height_m,
                mu,
                self.fmc_level,
                0.0,
            )?;
            if now.valid
                && now.cos_off_nadir >= self.max_off_nadir_deg.to_radians().cos()
                && now.sin_elevation >= MIN_SIN_ELEVATION
            {
                let plus = fmc_line_of_sight(
                    plus_position,
                    plus_velocity,
                    EARTH_RATE * step,
                    target_ground,
                    height_m,
                    mu,
                    self.fmc_level,
                    now.closest_offset - step,
                )?;
                let minus = fmc_line_of_sight(
                    minus_position,
                    minus_velocity,
                    -EARTH_RATE * step,
                    target_ground,
                    height_m,
                    mu,
                    self.fmc_level,
                    now.closest_offset + step,
                )?;
                in_pass = plus.valid && minus.valid;
                z_axis = now.direction;
                z_plus = plus.direction;
                z_minus = minus.direction;
            }
        }
        if !in_pass {
            z_axis = vec_scale(unit(position), -1.0);
            z_plus = vec_scale(unit(plus_position), -1.0);
            z_minus = vec_scale(unit(minus_position), -1.0);
        }

        if !self.constrain_roll() {
            let frame_to_gcrf = gcrf_to_frame.transpose();
            let z = frame_to_gcrf * Vector3::from(z_axis);
            let z_dot =
                frame_to_gcrf * Vector3::from(vec_scale(vec_sub(z_plus, z_minus), 1.0 / (2.0 * step)));
            // Free roll uses no roll axis.
            let unused = [0.0; 3];
            return pointing_reference(
                state,
                z.into(),
                z_dot.into(),
                unused,
                unused,
                self.coordinate.boresight(),
                false,
            );
        }

        let dcm = line_of_sight_dcm(position, velocity, z_axis)?;
        let dcm_plus = line_of_sight_dcm(plus_position, plus_velocity, z_plus)?;
        let dcm_minus = line_of_sight_dcm(minus_position, minus_velocity, z_minus)?;
        let dcm_dot = (dcm_plus - dcm_minus) / (2.0 * step);
        let omega_skew_body = -dcm_dot * dcm.transpose();
        let body_rate = [
            0.5 * (omega_skew_body[(2, 1)] - omega_skew_body[(1, 2)]),
            0.5 * (omega_skew_body[(0, 2)] - omega_skew_body[(2, 0)]),
            0.5 * (omega_skew_body[(1, 0)] - omega_skew_body[(0, 1)]),
        ];
        let quaternion =
            dcm_to_quaternion_native(dcm * gcrf_to_frame).map_err(|e| e.to_string())?;
        Ok((Some(quaternion), Some(body_rate)))
    }
}
