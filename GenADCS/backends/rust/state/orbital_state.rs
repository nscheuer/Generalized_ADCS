use crate::state_types::{KeplerianElements, Vector3};
use math_native::utc_jd_to_tdb_jd_native;

/// Standard Earth gravitational parameter $\mu$ in $\text{m}^3/\text{s}^2$.
pub const EARTH_MU: f64 = 3.986_004_415e14;
/// Conversion factor from kilometers to meters.
pub const KM_TO_M: f64 = 1000.0;

/// Error from [`OrbitalState::body_position`].
#[derive(Clone, Debug, PartialEq)]
pub enum BodyPositionError<E> {
    /// The UTC epoch could not be converted to TDB.
    Epoch(&'static str),
    /// The ephemeris query failed.
    Ephemeris(E),
}

/// Convert classical Keplerian elements `[a, e, i, raan, argp, nu]` to Cartesian `(position, velocity)`.
///
/// Perifocal (PQW) form of Vallado, *Fundamentals of Astrodynamics and Applications*,
/// 4th ed., 2013, Algorithm 10 (COE2RV).
pub fn keplerian_to_cartesian(
    elements: KeplerianElements,
    mu: f64,
) -> Result<(Vector3, Vector3), &'static str> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err("gravitational parameter must be positive and finite");
    }
    if elements.iter().any(|v| !v.is_finite()) {
        return Err("Keplerian elements must be finite");
    }
    let [a, e, i, raan, argp, nu] = elements;
    if e < 0.0 {
        return Err("eccentricity must be non-negative");
    }
    let p = a * (1.0 - e * e);
    if !p.is_finite() || p <= 0.0 {
        return Err("semi_major_axis and eccentricity must yield a positive semi-latus rectum");
    }
    let (sin_nu, cos_nu) = nu.sin_cos();
    let denom = 1.0 + e * cos_nu;
    if !denom.is_finite() || denom <= 0.0 {
        return Err("true_anomaly is out of bounds for orbit");
    }
    let r = p / denom;
    let sqrt_mu_p = (mu / p).sqrt();
    let r_pqw = [r * cos_nu, r * sin_nu];
    let v_pqw = [-sqrt_mu_p * sin_nu, sqrt_mu_p * (e + cos_nu)];

    let (sin_i, cos_i) = i.sin_cos();
    let (sin_o, cos_o) = raan.sin_cos();
    let (sin_w, cos_w) = argp.sin_cos();

    let p_vec = [
        cos_o * cos_w - sin_o * sin_w * cos_i,
        sin_o * cos_w + cos_o * sin_w * cos_i,
        sin_w * sin_i,
    ];
    let q_vec = [
        -cos_o * sin_w - sin_o * cos_w * cos_i,
        -sin_o * sin_w + cos_o * cos_w * cos_i,
        cos_w * sin_i,
    ];

    let position = [
        p_vec[0] * r_pqw[0] + q_vec[0] * r_pqw[1],
        p_vec[1] * r_pqw[0] + q_vec[1] * r_pqw[1],
        p_vec[2] * r_pqw[0] + q_vec[2] * r_pqw[1],
    ];
    let velocity = [
        p_vec[0] * v_pqw[0] + q_vec[0] * v_pqw[1],
        p_vec[1] * v_pqw[0] + q_vec[1] * v_pqw[1],
        p_vec[2] * v_pqw[0] + q_vec[2] * v_pqw[1],
    ];
    Ok((position, velocity))
}

/// Tolerance on the eccentricity (dimensionless) and on `|n|/|h|` below which an orbit is
/// treated as circular or equatorial (same values as GenADCS 0.2.2).
const SINGULAR_TOLERANCE: f64 = 1e-12;
/// Wrapped angles within this many radians of `2*pi` are snapped to 0.
const WRAP_SNAP: f64 = 1e-9;

/// Wrap an angle to `[0, 2*pi)` and snap values within rounding of `2*pi` back to 0.
fn wrap_angle(angle: f64) -> f64 {
    let two_pi = std::f64::consts::TAU;
    let wrapped = angle.rem_euclid(two_pi);
    if two_pi - wrapped < WRAP_SNAP {
        0.0
    } else {
        wrapped
    }
}

fn cross(a: Vector3, b: Vector3) -> Vector3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: Vector3, b: Vector3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Convert a Cartesian state (m, m/s) to classical elliptic elements `[a, e, i, raan, argp, nu]`.
///
/// Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed., 2013, Algorithm 9
/// (RV2COE), with the GenADCS 0.2.2 convention for circular and equatorial orbits: undefined
/// angles are 0 and the remaining angle is chosen so [`keplerian_to_cartesian`] reproduces the
/// state. Rejects a zero position, a radial state and unbound (parabolic or hyperbolic) orbits.
pub fn cartesian_to_keplerian(
    position: Vector3,
    velocity: Vector3,
    mu: f64,
) -> Result<KeplerianElements, &'static str> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err("gravitational parameter must be positive and finite");
    }
    if position
        .iter()
        .chain(velocity.iter())
        .any(|v| !v.is_finite())
    {
        return Err("position and velocity must be finite");
    }
    let r_norm = dot(position, position).sqrt();
    if r_norm == 0.0 {
        return Err("position must be nonzero");
    }
    let h = cross(position, velocity);
    let h_norm = dot(h, h).sqrt();
    if h_norm == 0.0 {
        return Err("Keplerian elements are undefined for a radial state");
    }
    let potential = mu / r_norm;
    let energy = 0.5 * dot(velocity, velocity) - potential;
    // Near escape speed the two terms can cancel to either sign.
    if !energy.is_finite() || energy >= -8.0 * f64::EPSILON * potential {
        return Err("classical elliptic elements require a bound orbit");
    }
    let a = -mu / (2.0 * energy);
    let v_cross_h = cross(velocity, h);
    let e_vec = [
        v_cross_h[0] / mu - position[0] / r_norm,
        v_cross_h[1] / mu - position[1] / r_norm,
        v_cross_h[2] / mu - position[2] / r_norm,
    ];
    let e = dot(e_vec, e_vec).sqrt();
    let node = [-h[1], h[0], 0.0];
    let node_norm = dot(node, node).sqrt();
    // atan2(|n|, h_z) = acos(h_z/|h|) but keeps inclinations below ~1e-8 rad
    // (and within ~1e-8 rad of pi) that acos rounds to exactly 0 (or pi).
    let inc = node_norm.atan2(h[2]);
    let equatorial = node_norm <= SINGULAR_TOLERANCE * h_norm;
    // Sense of motion about +z (only used when equatorial).
    let direction = if h[2] >= 0.0 { 1.0 } else { -1.0 };
    let raan = if equatorial {
        0.0
    } else {
        node[1].atan2(node[0])
    };
    let (argp, nu) = if e > SINGULAR_TOLERANCE {
        let argp = if equatorial {
            // Longitude of periapsis from +x, in the orbit's own sense.
            (direction * e_vec[1]).atan2(e_vec[0])
        } else {
            (dot(cross(node, e_vec), h) / h_norm).atan2(dot(node, e_vec))
        };
        let nu = (dot(cross(e_vec, position), h) / h_norm).atan2(dot(e_vec, position));
        (argp, nu)
    } else if equatorial {
        // True longitude from +x, in the orbit's own sense.
        (0.0, (direction * position[1]).atan2(position[0]))
    } else {
        // Argument of latitude from the ascending node.
        (
            0.0,
            (dot(cross(node, position), h) / h_norm).atan2(dot(node, position)),
        )
    };
    Ok([
        a,
        e,
        inc,
        wrap_angle(raan),
        wrap_angle(argp),
        wrap_angle(nu),
    ])
}

/// Spacecraft orbital state with Cartesian vectors, epoch, and optional Keplerian elements.
#[derive(Clone, Debug, PartialEq)]
pub struct OrbitalState {
    /// Optional Cartesian position vector in meters.
    pub position: Option<Vector3>,
    /// Optional Cartesian velocity vector in m/s.
    pub velocity: Option<Vector3>,
    /// Epoch Julian date (UTC).
    pub julian_date: f64,
    /// Optional classical Keplerian elements `[a, e, i, raan, argp, nu]`.
    pub keplerian_elements: Option<KeplerianElements>,
}

impl OrbitalState {
    /// Construct an `OrbitalState` from optional Cartesian position and velocity vectors.
    pub fn new_cartesian(
        position: Option<Vector3>,
        velocity: Option<Vector3>,
        julian_date: f64,
    ) -> Result<Self, &'static str> {
        if !julian_date.is_finite() {
            return Err("julian_date must be finite");
        }
        if position.map_or(false, |values| values.iter().any(|v| !v.is_finite())) {
            return Err("position must be a finite 3-vector");
        }
        if velocity.map_or(false, |values| values.iter().any(|v| !v.is_finite())) {
            return Err("velocity must be a finite 3-vector");
        }
        Ok(Self {
            position,
            velocity,
            julian_date,
            keplerian_elements: None,
        })
    }

    /// Construct an `OrbitalState` from classical Keplerian elements `[a, e, i, raan, argp, nu]`.
    pub fn new_keplerian(
        elements: KeplerianElements,
        julian_date: f64,
    ) -> Result<Self, &'static str> {
        if !julian_date.is_finite() {
            return Err("julian_date must be finite");
        }
        if elements.iter().any(|v| !v.is_finite()) {
            return Err("Keplerian elements must be finite");
        }
        Ok(Self {
            position: None,
            velocity: None,
            julian_date,
            keplerian_elements: Some(elements),
        })
    }

    /// Return the classical elements `[a, e, i, raan, argp, nu]` of the state (see
    /// [`cartesian_to_keplerian`]), converting stored elements to Cartesian first.
    pub fn keplerian(&self, mu: f64) -> Result<KeplerianElements, &'static str> {
        let (position, velocity) = self.cartesian()?;
        cartesian_to_keplerian(position, velocity, mu)
    }

    /// Return the Cartesian `(position, velocity)` vectors, converting from Keplerian elements if needed.
    pub fn cartesian(&self) -> Result<(Vector3, Vector3), &'static str> {
        match (self.position, self.velocity) {
            (Some(position), Some(velocity)) => Ok((position, velocity)),
            _ => match self.keplerian_elements {
                Some(elements) => keplerian_to_cartesian(elements, EARTH_MU),
                None => Err("orbital state has neither Cartesian vectors nor Keplerian elements"),
            },
        }
    }

    /// Evaluate a TLE with SGP4 at UTC Julian date `julian_date` (default:
    /// the TLE epoch) and return the GCRF state in metres and m/s.
    pub fn from_tle(line1: &str, line2: &str, julian_date: Option<f64>) -> Result<Self, String> {
        let record = crate::tle::tle_record(line1, line2, true)?;
        let jd = julian_date.unwrap_or(record.elements.epoch_jd);
        let (code, position, velocity) = crate::sgp4_orbital_propagator::sgp4_gcrf(&record, jd)?;
        crate::sgp4_orbital_propagator::check_sgp4(code)?;
        Self::new_cartesian(Some(position), Some(velocity), jd).map_err(str::to_owned)
    }

    /// Format the osculating state as an approximate TLE with B* = 0 (not an
    /// SGP4 fit; GenADCS 0.2.2 `to_TLE`).
    pub fn to_tle(&self, satellite_number: i64, classification: char) -> Result<(String, String), String> {
        let (position, velocity) = self.cartesian().map_err(str::to_owned)?;
        crate::tle::osculating_tle(position, velocity, self.julian_date, satellite_number, classification)
    }

    /// Return the Earth-centered position (in meters) of a celestial body at the state epoch.
    ///
    /// `ephemeris(body_id, julian_date)` takes a TDB Julian date and returns km; the UTC
    /// epoch is converted to TDB for the query.
    pub fn body_position<E>(
        &self,
        body_id: i32,
        ephemeris: impl FnOnce(i32, f64) -> Result<Vector3, E>,
    ) -> Result<Vector3, BodyPositionError<E>> {
        let tdb_jd = utc_jd_to_tdb_jd_native(self.julian_date).map_err(BodyPositionError::Epoch)?;
        let km = ephemeris(body_id, tdb_jd).map_err(BodyPositionError::Ephemeris)?;
        Ok([KM_TO_M * km[0], KM_TO_M * km[1], KM_TO_M * km[2]])
    }
}
