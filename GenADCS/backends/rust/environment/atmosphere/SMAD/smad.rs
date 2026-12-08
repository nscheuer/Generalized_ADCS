/// Default SMAD node altitudes [km] (GenADCS 0.2.2 table).
pub const SMAD_ALTITUDE_KM: [f64; 25] = [
    0.0, 100.0, 150.0, 175.0, 200.0, 225.0, 250.0, 275.0, 300.0, 325.0, 350.0, 375.0, 400.0,
    450.0, 500.0, 550.0, 600.0, 650.0, 700.0, 750.0, 800.0, 850.0, 900.0, 950.0, 1000.0,
];
/// Default SMAD node densities [kg/m^3] (GenADCS 0.2.2 table).
pub const SMAD_DENSITY_KG_M3: [f64; 25] = [
    1.2, 5.69e-7, 2.02e-9, 7.66e-10, 2.90e-10, 1.46e-10, 7.30e-11, 4.10e-11, 2.30e-11, 1.38e-11,
    8.33e-12, 5.24e-12, 3.29e-12, 1.39e-12, 6.15e-13, 2.84e-13, 1.37e-13, 6.87e-14, 3.63e-14,
    2.02e-14, 1.21e-14, 7.69e-15, 5.24e-15, 3.78e-15, 2.86e-15,
];
/// Spherical Earth radius for the SMAD altitude [km] (0.2.2 `R_e`).
pub const SMAD_EARTH_RADIUS_KM: f64 = 6378.1363;

/// Tabulated SMAD atmosphere (Wertz and Larson, *Space Mission Analysis and
/// Design*, 3rd ed., 1999): log-linear density between nodes, the first
/// density below the first node, and exponential decay with the last
/// interval's scale height at and above the last node. Altitude is the
/// spherical `|r| - 6378.1363 km`; the epoch is unused.
#[derive(Clone, Debug, PartialEq)]
pub struct SmadTable {
    altitude_km: Vec<f64>,
    density_kg_m3: Vec<f64>,
    log_density: Vec<f64>,
}

impl Default for SmadTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SmadTable {
    /// The default SMAD table.
    pub fn new() -> Self {
        Self::from_tables(SMAD_ALTITUDE_KM.to_vec(), SMAD_DENSITY_KG_M3.to_vec())
            .expect("the default SMAD table is valid")
    }

    /// A custom table, validated as in GenADCS 0.2.2.
    pub fn from_tables(altitude_km: Vec<f64>, density_kg_m3: Vec<f64>) -> Result<Self, String> {
        let n = altitude_km.len();
        let valid = n >= 2
            && density_kg_m3.len() == n
            && altitude_km.iter().all(|v| v.is_finite() && *v >= 0.0)
            && density_kg_m3.iter().all(|v| v.is_finite() && *v > 0.0)
            && altitude_km.windows(2).all(|w| w[1] > w[0]);
        if !valid {
            return Err(
                "altitude and density samples must be finite, positive, and strictly ordered"
                    .to_owned(),
            );
        }
        if density_kg_m3[n - 1] >= density_kg_m3[n - 2] {
            return Err(
                "density must decrease over the last altitude interval to extrapolate above it"
                    .to_owned(),
            );
        }
        let log_density = density_kg_m3.iter().map(|v| v.ln()).collect();
        Ok(Self {
            altitude_km,
            density_kg_m3,
            log_density,
        })
    }

    pub fn altitude_km(&self) -> &[f64] {
        &self.altitude_km
    }

    pub fn density_kg_m3(&self) -> &[f64] {
        &self.density_kg_m3
    }

    pub fn log_density(&self) -> &[f64] {
        &self.log_density
    }

    /// Density [kg/m^3] at an altitude [km].
    pub fn density_altitude(&self, altitude_km: f64) -> f64 {
        let h = &self.altitude_km;
        let l = &self.log_density;
        let last = h.len() - 1;
        let top = h[last];
        if altitude_km >= top {
            let scale_height = (top - h[last - 1]) / (l[last - 1] - l[last]);
            return l[last].exp() * (-(altitude_km - top) / scale_height).exp();
        }
        if altitude_km.is_nan() {
            return altitude_km;
        }
        if altitude_km <= h[0] {
            return l[0].exp();
        }
        let mut j = 0;
        while h[j + 1] <= altitude_km {
            j += 1;
        }
        let slope = (l[j + 1] - l[j]) / (h[j + 1] - h[j]);
        (slope * (altitude_km - h[j]) + l[j]).exp()
    }

    /// Density [kg/m^3] at an ECI position [m].
    pub fn density_inertial(&self, position_inertial_m: [f64; 3]) -> f64 {
        let p = position_inertial_m;
        let radius_km = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() / 1000.0;
        self.density_altitude(radius_km - SMAD_EARTH_RADIUS_KM)
    }
}
