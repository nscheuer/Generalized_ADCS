use super::planetary_body::PlanetaryBody;

/// Earth's standard gravitational parameter and mean equatorial radius.
pub struct Earth;

impl Earth {
    /// TT-compatible GM (IERS Conventions (2010), sec. 1.2 and 6.1), which is
    /// also the GM of the EGM2008 zonal coefficients.
    pub const GRAVITATIONAL_PARAMETER: f64 = crate::earth_constants::EARTH_MU_M3_S2;
    /// WGS 84 semi-major axis, for altitude, eclipse and limb geometry. The
    /// zonal coefficients carry their own reference radius.
    pub const REFERENCE_RADIUS: f64 = crate::earth_constants::EARTH_EQUATORIAL_RADIUS_M;

    pub fn planetary_body() -> PlanetaryBody {
        PlanetaryBody::new(
            "Earth",
            Self::GRAVITATIONAL_PARAMETER,
            Self::REFERENCE_RADIUS,
        )
        .expect("Earth constants satisfy planetary body validation")
    }
}
