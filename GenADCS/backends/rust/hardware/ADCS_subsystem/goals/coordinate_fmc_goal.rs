use crate::state_layout::{BASE_SIZE, POSITION, VELOCITY};

use frames_native::ecef_to_gcrf_matrix_native;
use nalgebra::Vector3;

use super::coordinate_goal::CoordinateGoal;
use super::goal::{
    validate_reference_state, vec_add, vec_cross, vec_dot, vec_norm, vec_scale, vec_sub, Goal,
    GoalReference,
};
use super::kepler::keplerian_step_native;
use super::orbit_goal_base::{frame_reference, pointing_reference, unit_rate};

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

#[derive(Clone, Copy, Default)]
struct LineOfSight {
    valid: bool,
    direction: [f64; 3],
    rate: [f64; 3],
    cos_off_nadir: f64,
    sin_elevation: f64,
}

/// Convert a moving Earth-fixed aim direction into a sightline and its inertial rate.
fn fmc_aim(
    position: [f64; 3],
    velocity: [f64; 3],
    aim_unit: [f64; 3],
    aim_unit_dot: [f64; 3],
    height_m: f64,
) -> Result<LineOfSight, String> {
    let earth_rate = [0.0, 0.0, EARTH_RATE];
    let mut result = LineOfSight::default();
    // Add geodetic height along the local vertical at the new surface point.
    let gradient = wgs84_metric(aim_unit);
    let gradient_dot = wgs84_metric(aim_unit_dot);
    let quadric = vec_dot(aim_unit, gradient);
    let radius = WGS84_SEMI_MAJOR_M / quadric.sqrt();
    let radius_dot = -radius * vec_dot(aim_unit_dot, gradient) / quadric;
    let (normal, normal_dot) = unit_rate(gradient, gradient_dot)?;
    let aim = vec_add(vec_scale(aim_unit, radius), vec_scale(normal, height_m));
    let aim_dot = vec_add(
        vec_add(
            vec_scale(aim_unit, radius_dot),
            vec_scale(aim_unit_dot, radius),
        ),
        vec_scale(normal_dot, height_m),
    );

    // Line of sight, off-nadir angle and elevation at the aim point. The
    //    spacecraft moves at v - w x r in Earth-fixed axes, and the Earth-fixed
    //    line of sight turns with the Earth in the inertial frame.
    let relative = vec_sub(aim, position);
    let distance = vec_norm(relative);
    if distance == 0.0 {
        return Ok(result);
    }
    result.cos_off_nadir = -vec_dot(relative, position) / (distance * vec_norm(position));
    result.sin_elevation = -vec_dot(relative, normal) / distance;
    let (direction, fixed_rate) = unit_rate(
        relative,
        vec_add(vec_sub(aim_dot, velocity), vec_cross(earth_rate, position)),
    )?;
    result.direction = direction;
    result.rate = vec_add(fixed_rate, vec_cross(earth_rate, direction));
    result.valid = true;
    Ok(result)
}

/// Forward-motion-compensation line of sight and its rate for one state.
///
/// `position` and `velocity` are in an inertial frame whose axes coincide with
/// the Earth-fixed axes now; an Earth-fixed vector `p` sits at
/// `Rz(rate * s) p` after `s` seconds. The orbit is moved to other times with
/// a two-body Kepler step.
///
/// The rate is the exact time derivative along the two-body orbit. The
/// closest-approach time `t_c` solves `F(x(t), t_c) = 0` on the Kepler flow,
/// which is invariant under the flow, so by the implicit-function theorem
/// `d(t_c - t)/dt = -1`: `t_c` and the closest-approach sub-point stay fixed
/// and only the slowed time `t_c + (t - t_c) / n` moves, at `1 / n`.
fn fmc_line_of_sight(
    position: [f64; 3],
    velocity: [f64; 3],
    target_ground: [f64; 3],
    height_m: f64,
    mu: f64,
    fmc_level: f64,
    offset_guess: f64,
) -> Result<LineOfSight, String> {
    let result = LineOfSight::default();
    // The ground longitude of a circular equatorial orbit drifts uniformly.
    // Avoid subtracting two large phase advances near synchronous motion.
    let radius = vec_norm(position);
    let tol = 32.0 * f64::EPSILON;
    if position[2].abs() <= tol * radius {
        let motion = (mu / radius.powi(3))
            .sqrt()
            .copysign(vec_cross(position, velocity)[2]);
        let circular = vec_scale([-position[1], position[0], 0.0], motion);
        if vec_norm(vec_sub(velocity, circular)) <= tol * motion.abs() * radius {
            let drift = motion - EARTH_RATE;
            if drift.abs() <= tol * EARTH_RATE {
                return Ok(result); // A stationary ground track has no unique closest pass.
            }
            let phase = (target_ground[0] * position[1] - target_ground[1] * position[0])
                .atan2(target_ground[0] * position[0] + target_ground[1] * position[1]);
            let aim = rotate_about_z(unit(target_ground), phase / fmc_level);
            let aim_dot = vec_scale([-aim[1], aim[0], 0.0], drift / fmc_level);
            return fmc_aim(position, velocity, aim, aim_dot, height_m);
        }
    }

    // 1. Newton on the squared chord between two WGS84 surface points.
    let mut offset = offset_guess;
    let mut converged = false;
    for i in 0..NEWTON_ITERATIONS {
        let (closest_position, closest_velocity) =
            keplerian_step_native(position, velocity, mu, offset)?;
        let target = rotate_about_z(target_ground, EARTH_RATE * offset);
        let target_velocity = [-EARTH_RATE * target[1], EARTH_RATE * target[0], 0.0];
        let target_acceleration = [
            -EARTH_RATE * target_velocity[1],
            EARTH_RATE * target_velocity[0],
            0.0,
        ];
        let (ground, ground_rate, acceleration) =
            ground_kinematics(closest_position, closest_velocity);
        let separation = vec_sub(ground, target);
        let separation_rate = vec_sub(ground_rate, target_velocity);
        let slope = vec_dot(separation_rate, separation_rate)
            + vec_dot(separation, vec_sub(acceleration, target_acceleration));
        if !(slope > 0.0) {
            return Ok(result);
        }
        let mut change = vec_dot(separation, separation_rate) / slope;
        // Near the horizon Newton can overshoot the pass into negative
        // curvature. Limit the local Earth-fixed ground arc to a quarter turn.
        let rotation = [-EARTH_RATE * ground[1], EARTH_RATE * ground[0], 0.0];
        let speed = vec_norm(vec_sub(ground_rate, rotation));
        let arc = std::f64::consts::FRAC_PI_2 * vec_norm(ground);
        if change.abs() * speed > arc {
            change = (arc / speed).copysign(change);
        }
        offset -= change;
        if change.abs() <= NEWTON_TOLERANCE_S {
            converged = true;
            break;
        }
        if i == NEWTON_ITERATIONS - 1 && speed > 0.0 {
            // Near synchronous motion two large phase advances nearly cancel.
            // Accept only a ground correction within a few rounding units of
            // the inertial arc, capped at 1 ns of inertial ground motion.
            let rounding = 8.0 * f64::EPSILON * offset.abs();
            let tolerance = rounding.min(NEWTON_TOLERANCE_S);
            converged = change.abs() * speed <= tolerance * vec_norm(ground_rate);
        }
    }
    if !converged {
        return Ok(result);
    }

    // 2. Earth-fixed sub-satellite directions at closest approach and at the
    //    slowed time tau = t_c + (t - t_c) / n, i.e. (1 - 1/n) of the way from
    //    now to closest approach. The slowed sub-point moves at 1/n of the
    //    Earth-fixed ground rate there.
    let (closest_position, _) = keplerian_step_native(position, velocity, mu, offset)?;
    let sub_closest = unit(rotate_about_z(closest_position, -EARTH_RATE * offset));
    let slowed_offset = offset * (1.0 - 1.0 / fmc_level);
    let (slowed_position, slowed_velocity) =
        keplerian_step_native(position, velocity, mu, slowed_offset)?;
    let earth_rate = [0.0, 0.0, EARTH_RATE];
    let (sub_slowed, sub_slowed_dot) = unit_rate(
        rotate_about_z(slowed_position, -EARTH_RATE * slowed_offset),
        vec_scale(
            rotate_about_z(
                vec_sub(slowed_velocity, vec_cross(earth_rate, slowed_position)),
                -EARTH_RATE * slowed_offset,
            ),
            1.0 / fmc_level,
        ),
    )?;

    // 3. Carry the target along the ground track by the rotation that takes the
    //    closest-approach sub-point to the slowed sub-point.
    let target_unit = unit(target_ground);
    let axis = vec_cross(sub_closest, sub_slowed);
    let axis_dot = vec_cross(sub_closest, sub_slowed_dot);
    let cos_arc = vec_dot(sub_closest, sub_slowed);
    let cos_arc_dot = vec_dot(sub_closest, sub_slowed_dot);
    let along = vec_dot(axis, target_unit) / (1.0 + cos_arc);
    let along_dot = (vec_dot(axis_dot, target_unit) - along * cos_arc_dot) / (1.0 + cos_arc);
    let (aim_unit, aim_unit_dot) = unit_rate(
        vec_add(
            vec_add(
                vec_scale(target_unit, cos_arc),
                vec_cross(axis, target_unit),
            ),
            vec_scale(axis, along),
        ),
        vec_add(
            vec_add(
                vec_scale(target_unit, cos_arc_dot),
                vec_cross(axis_dot, target_unit),
            ),
            vec_add(vec_scale(axis_dot, along), vec_scale(axis, along_dot)),
        ),
    )?;
    fmc_aim(position, velocity, aim_unit, aim_unit_dot, height_m)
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
        let position_gcrf = Vector3::from_row_slice(&state[POSITION..VELOCITY]);
        let velocity_gcrf = Vector3::from_row_slice(&state[VELOCITY..BASE_SIZE]);
        if position_gcrf.norm() == 0.0 {
            return Err("coordinate FMC goal is undefined at zero position".into());
        }
        // Work in the inertial frame that coincides with the Earth-fixed frame now.
        let frame_to_gcrf = ecef_to_gcrf_matrix_native(epoch_jd, epoch_jd, 0.0, 0.0);
        let gcrf_to_frame = frame_to_gcrf.transpose();
        let p = gcrf_to_frame * position_gcrf;
        let v = gcrf_to_frame * velocity_gcrf;
        let position = [p[0], p[1], p[2]];
        let velocity = [v[0], v[1], v[2]];
        let target_ground =
            CoordinateGoal::geodetic_to_ecef(self.coordinate.lat_deg, self.coordinate.lon_deg, 0.0);
        let height_m = self.coordinate.alt_km * 1000.0;

        let mut in_pass = false;
        let mut z_axis = [0.0; 3];
        let mut z_dot = [0.0; 3];
        // Use the WGS84 tangent plane at the specified target.
        let up = wgs84_metric(target_ground);
        if vec_dot(vec_sub(position, target_ground), up) >= height_m * vec_norm(up) {
            let now = fmc_line_of_sight(
                position,
                velocity,
                target_ground,
                height_m,
                mu,
                self.fmc_level,
                0.0,
            )?;
            in_pass = now.valid
                && now.cos_off_nadir >= self.max_off_nadir_deg.to_radians().cos()
                && now.sin_elevation >= MIN_SIN_ELEVATION;
            z_axis = now.direction;
            z_dot = now.rate;
        }
        if !in_pass {
            (z_axis, z_dot) = unit_rate(vec_scale(position, -1.0), vec_scale(velocity, -1.0))?;
        }

        let z_gcrf: [f64; 3] = (frame_to_gcrf * Vector3::from(z_axis)).into();
        let z_dot_gcrf: [f64; 3] = (frame_to_gcrf * Vector3::from(z_dot)).into();
        if !self.constrain_roll() {
            // Free roll uses no roll axis.
            let unused = [0.0; 3];
            return pointing_reference(
                state,
                z_gcrf,
                z_dot_gcrf,
                unused,
                unused,
                self.coordinate.boresight(),
                false,
            );
        }

        // Body +X follows the velocity projected normal to the line of sight,
        // or the radial direction when they are parallel; the rate is exact.
        let position_gcrf: [f64; 3] = position_gcrf.into();
        let velocity_gcrf: [f64; 3] = velocity_gcrf.into();
        let mut x_raw = velocity_gcrf;
        let mut x_dot_raw = vec_scale(position_gcrf, -mu / vec_norm(position_gcrf).powi(3));
        if vec_norm(vec_sub(x_raw, vec_scale(z_gcrf, vec_dot(x_raw, z_gcrf)))) < 1e-12 {
            (x_raw, x_dot_raw) = unit_rate(position_gcrf, velocity_gcrf)?;
            if vec_norm(vec_sub(x_raw, vec_scale(z_gcrf, vec_dot(x_raw, z_gcrf)))) < 1e-12 {
                return Err("coordinate FMC roll reference is degenerate".into());
            }
        }
        frame_reference(z_gcrf, z_dot_gcrf, x_raw, x_dot_raw, [0.0, 0.0, 1.0])
    }
}
