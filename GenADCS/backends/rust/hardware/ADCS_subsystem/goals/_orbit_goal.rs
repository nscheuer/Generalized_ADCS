use crate::state_layout::{POSITION, VELOCITY};

use ephemeris_native::NativeEphemeris;
use math_native::{dcm_to_quaternion_native, quaternion_to_dcm_native, utc_jd_to_tdb_jd_native};

use super::goal::{
    dcm_from_rows, shortest_arc_goal_quaternion, validate_reference_state, vec_add, vec_cross,
    vec_dot, vec_norm, vec_scale, vec_sub, GoalReference,
};

#[derive(Debug, Clone, Copy)]
pub(super) enum OrbitMode {
    Nadir,
    Zenith,
    AlongTrack,
    CrossTrack,
    Velocity,
    Sun { orbit_normal_roll: bool },
}

#[inline]
pub(super) fn unit_rate(vector: [f64; 3], derivative: [f64; 3]) -> Result<([f64; 3], [f64; 3]), String> {
    let length = vec_norm(vector);
    if length <= 0.0 {
        return Err("reference direction is undefined".into());
    }
    let inv = 1.0 / length;
    let unit = vec_scale(vector, inv);
    let proj = vec_dot(unit, derivative);
    let unit_dot = vec_scale(vec_sub(derivative, vec_scale(unit, proj)), inv);
    Ok((unit, unit_dot))
}

pub fn validate_boresight(boresight: Option<[f64; 3]>) -> Result<[f64; 3], String> {
    match boresight {
        None => Ok([0.0, 0.0, 1.0]),
        Some(b) => {
            if !b.iter().all(|v| v.is_finite()) {
                return Err("boresight must be finite".to_string());
            }
            let norm = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
            if norm <= 0.0 {
                return Err("boresight must be non-zero".to_string());
            }
            Ok([b[0] / norm, b[1] / norm, b[2] / norm])
        }
    }
}

pub(super) fn boresight_rotation(boresight: [f64; 3]) -> [[f64; 3]; 3] {
    let [bx, by, bz] = boresight;
    let scale = bx.abs().max(by.abs());
    // Roundoff such as sin(pi) must not select the roll at the -Z antipode.
    const POLE_TOLERANCE: f64 = 4.0 * f64::EPSILON;
    if scale == 0.0 || (bz < 0.0 && bx.hypot(by) <= POLE_TOLERANCE) {
        let sign = if bz < 0.0 { -1.0 } else { 1.0 };
        return [[1.0, 0.0, 0.0], [0.0, sign, 0.0], [0.0, 0.0, sign]];
    }

    // Rodrigues about (-by, bx, 0). Scale before squaring and use 1 - cos
    // directly, since 1 + bz can round to zero for a tilted boresight.
    let x = bx / scale;
    let y = by / scale;
    let k = (1.0 - bz) / (x * x + y * y);
    [
        [1.0 - k * x * x, -k * x * y, bx],
        [-k * x * y, 1.0 - k * y * y, by],
        [-bx, -by, bz],
    ]
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn mat3_vec(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Radial and along-track unit vectors with their two-body time derivatives.
pub(super) struct OrbitAxes {
    pub radial: [f64; 3],
    pub radial_dot: [f64; 3],
    pub tangent: [f64; 3],
    pub tangent_dot: [f64; 3],
    pub acceleration: [f64; 3],
}

pub(super) fn orbit_axes(
    position: [f64; 3],
    velocity: [f64; 3],
    mu: f64,
) -> Result<OrbitAxes, String> {
    let radius = vec_norm(position);
    if radius <= 0.0 {
        return Err("orbital frame is undefined at zero position".into());
    }
    let acceleration = vec_scale(position, -mu / radius.powi(3));
    let (radial, radial_dot) = unit_rate(position, velocity)?;

    let v_dot_r = vec_dot(velocity, radial);
    let tangent_raw = vec_sub(velocity, vec_scale(radial, v_dot_r));
    let tangent_dot_raw = vec_sub(
        vec_sub(
            acceleration,
            vec_scale(
                radial,
                vec_dot(acceleration, radial) + vec_dot(velocity, radial_dot),
            ),
        ),
        vec_scale(radial_dot, v_dot_r),
    );
    let (tangent, tangent_dot) = unit_rate(tangent_raw, tangent_dot_raw)?;
    Ok(OrbitAxes {
        radial,
        radial_dot,
        tangent,
        tangent_dot,
        acceleration,
    })
}

/// Reference quaternion and exact body rate of the frame whose +Z is `z` and
/// whose +X is `x_raw` projected normal to `z`, rotated so +Z lands on
/// `boresight`.
pub(super) fn frame_reference(
    z: [f64; 3],
    z_dot: [f64; 3],
    x_raw: [f64; 3],
    x_dot_raw: [f64; 3],
    boresight: [f64; 3],
) -> Result<GoalReference, String> {
    // Project the secondary axis into the plane normal to body +Z and include
    // the derivative of the projection so the reference rate tracks the frame.
    let scalar = vec_dot(x_raw, z);
    let scalar_dot = vec_dot(x_dot_raw, z) + vec_dot(x_raw, z_dot);
    let x_projected = vec_sub(x_raw, vec_scale(z, scalar));
    let x_projected_dot = vec_sub(
        vec_sub(x_dot_raw, vec_scale(z, scalar_dot)),
        vec_scale(z_dot, scalar),
    );

    let (x, x_dot) = unit_rate(x_projected, x_projected_dot)?;
    let y_raw = vec_cross(z, x);
    let y_dot_raw = vec_add(vec_cross(z_dot, x), vec_cross(z, x_dot));
    let (body_y, body_y_dot) = unit_rate(y_raw, y_dot_raw)?;
    let body_x = vec_cross(body_y, z);
    let body_x_dot = vec_add(vec_cross(body_y_dot, z), vec_cross(body_y, z_dot));

    let mut rows = [body_x, body_y, z];
    let mut rate = [
        vec_dot(body_y_dot, z),
        vec_dot(z_dot, body_x),
        vec_dot(body_x_dot, body_y),
    ];
    if boresight != [0.0, 0.0, 1.0] {
        let rot = boresight_rotation(boresight);
        rows = mat3_mul(rot, rows);
        rate = mat3_vec(rot, rate);
    }
    let dcm = dcm_from_rows(rows[0], rows[1], rows[2]);
    let quaternion = dcm_to_quaternion_native(dcm).map_err(|e| e.to_string())?;
    Ok((Some(quaternion), Some(rate)))
}

/// Reference for pointing `boresight` along `z`. With `constrain_roll` it is
/// [`frame_reference`]; without, the shortest-arc rotation from the current
/// attitude in `state`, with rate `z x z_dot` resolved in body axes.
pub(super) fn pointing_reference(
    state: &[f64],
    z: [f64; 3],
    z_dot: [f64; 3],
    x_raw: [f64; 3],
    x_dot_raw: [f64; 3],
    boresight: [f64; 3],
    constrain_roll: bool,
) -> Result<GoalReference, String> {
    if !constrain_roll {
        let quaternion =
            shortest_arc_goal_quaternion([state[0], state[1], state[2], state[3]], z, boresight);
        let w_inertial = vec_cross(z, z_dot);
        let dcm = quaternion_to_dcm_native(quaternion);
        let rate = [
            dcm[(0, 0)] * w_inertial[0]
                + dcm[(0, 1)] * w_inertial[1]
                + dcm[(0, 2)] * w_inertial[2],
            dcm[(1, 0)] * w_inertial[0]
                + dcm[(1, 1)] * w_inertial[1]
                + dcm[(1, 2)] * w_inertial[2],
            dcm[(2, 0)] * w_inertial[0]
                + dcm[(2, 1)] * w_inertial[1]
                + dcm[(2, 2)] * w_inertial[2],
        ];
        return Ok((Some(quaternion), Some(rate)));
    }
    frame_reference(z, z_dot, x_raw, x_dot_raw, boresight)
}

pub(super) fn orbit_reference(
    state: &[f64],
    epoch_jd: f64,
    mu: f64,
    mode: OrbitMode,
    ephemeris: Option<&NativeEphemeris>,
    boresight: [f64; 3],
    constrain_roll: bool,
) -> Result<GoalReference, String> {
    if !epoch_jd.is_finite() {
        return Err("epoch_jd must be finite".into());
    }
    validate_reference_state(state)?;

    let position = [state[POSITION], state[POSITION + 1], state[POSITION + 2]];
    let velocity = [state[VELOCITY], state[VELOCITY + 1], state[VELOCITY + 2]];
    let OrbitAxes {
        radial,
        radial_dot,
        tangent,
        tangent_dot,
        acceleration,
    } = orbit_axes(position, velocity, mu)?;

    let orbit_normal_raw = vec_cross(position, velocity);
    let orbit_normal_dot_raw = vec_cross(position, acceleration);
    let (orbit_normal, orbit_normal_dot) = unit_rate(orbit_normal_raw, orbit_normal_dot_raw)?;

    let (z, z_dot, x_raw, x_dot_raw) = match mode {
        OrbitMode::Nadir => (
            vec_scale(radial, -1.0),
            vec_scale(radial_dot, -1.0),
            tangent,
            tangent_dot,
        ),
        OrbitMode::Zenith => (radial, radial_dot, tangent, tangent_dot),
        OrbitMode::AlongTrack => (tangent, tangent_dot, radial, radial_dot),
        OrbitMode::CrossTrack => (orbit_normal, orbit_normal_dot, radial, radial_dot),
        OrbitMode::Velocity => {
            let (z, z_dot) = unit_rate(velocity, acceleration)?;
            (z, z_dot, radial, radial_dot)
        }
        OrbitMode::Sun { orbit_normal_roll } => {
            let eph = ephemeris.ok_or_else(|| "sun goal requires ephemeris".to_string())?;
            let tdb_jd = utc_jd_to_tdb_jd_native(epoch_jd).map_err(|e| e.to_string())?;
            let sun = vec_scale(eph.position_km(0, tdb_jd)?, 1000.0);
            let sun_velocity = vec_scale(eph.velocity_km_s(0, tdb_jd)?, 1000.0);
            let (z, z_dot) = unit_rate(vec_sub(sun, position), vec_sub(sun_velocity, velocity))?;
            let (axis, axis_dot) = if orbit_normal_roll {
                (orbit_normal, orbit_normal_dot)
            } else {
                (tangent, tangent_dot)
            };
            let projected = vec_sub(axis, vec_scale(z, vec_dot(axis, z)));
            let (xr, xdr) = if vec_norm(projected) < 1e-10 {
                (radial, radial_dot)
            } else {
                (axis, axis_dot)
            };
            (z, z_dot, xr, xdr)
        }
    };

    pointing_reference(state, z, z_dot, x_raw, x_dot_raw, boresight, constrain_roll)
}

macro_rules! define_orbit_goal {
    ($name:ident, $mode:expr, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy)]
        pub struct $name {
            boresight: [f64; 3],
            constrain_roll: bool,
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            pub fn new() -> Self {
                Self {
                    boresight: [0.0, 0.0, 1.0],
                    constrain_roll: false,
                }
            }

            pub fn with_boresight(boresight: Option<[f64; 3]>) -> Result<Self, String> {
                Self::with_options(boresight, false)
            }

            pub fn with_options(
                boresight: Option<[f64; 3]>,
                constrain_roll: bool,
            ) -> Result<Self, String> {
                Ok(Self {
                    boresight: super::orbit_goal_base::validate_boresight(boresight)?,
                    constrain_roll,
                })
            }

            pub fn boresight(&self) -> [f64; 3] {
                self.boresight
            }

            pub fn constrain_roll(&self) -> bool {
                self.constrain_roll
            }
        }

        impl super::goal::Goal for $name {
            fn rate_requires_attitude(&self) -> bool {
                !self.constrain_roll()
            }

            fn pointing_axis(&self) -> [f64; 3] {
                self.boresight()
            }

            fn reference(
                &self,
                state: &[f64],
                epoch_jd: f64,
                mu: f64,
            ) -> Result<super::goal::GoalReference, String> {
                super::orbit_goal_base::orbit_reference(
                    state,
                    epoch_jd,
                    mu,
                    $mode,
                    None,
                    self.boresight,
                    self.constrain_roll,
                )
            }
        }
    };
}

pub(super) use define_orbit_goal;
