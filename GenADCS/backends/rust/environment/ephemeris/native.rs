/// One cache per simulation setup. Key by the exact file name so a
/// different kernel (including an invalid path) always gets its own load.
#[derive(Default)]
pub struct EphemerisCache {
    models: std::collections::HashMap<std::ffi::OsString, NativeEphemeris>,
}

impl EphemerisCache {
    pub fn load(&mut self, path: &Path) -> Result<NativeEphemeris, String> {
        if let Some(model) = self.models.get(path.as_os_str()) {
            return Ok(model.clone());
        }
        let model = NativeEphemeris::from_path(path)?;
        self.models.insert(path.as_os_str().to_owned(), model.clone());
        Ok(model)
    }
}

#[derive(Clone)]
pub struct NativeEphemeris {
    kernel: std::sync::Arc<Kernel>,
}
impl NativeEphemeris {
    pub fn from_path(path: &Path) -> Result<Self, String> {
        Ok(Self {
            kernel: std::sync::Arc::new(Kernel::load(path)?),
        })
    }

    pub fn position_km(&self, body_id: i32, jd_tdb: f64) -> Result<[f64; 3], String> {
        let index = match body_id {
            0 => 10,
            1 => 11,
            2 => 9,
            _ => return Err("body_id must be BODY_SUN, BODY_EARTH, or BODY_MOON".into()),
        };
        Ok(self.kernel.planetary_state(index, jd_tdb)?.position)
    }

    pub fn velocity_km_s(&self, body_id: i32, jd_tdb: f64) -> Result<[f64; 3], String> {
        let index = match body_id {
            0 => 10,
            1 => 11,
            2 => 9,
            _ => return Err("body_id must be BODY_SUN, BODY_EARTH, or BODY_MOON".into()),
        };
        Ok(self.kernel.planetary_state(index, jd_tdb)?.velocity)
    }
}

/// Nominal solar radius of IAU 2015 Resolution B3 (text:
/// arXiv:1510.07674), in metres. Every eclipse and Sun-visibility test of this
/// backend uses this one value.
pub const SUN_RADIUS_M: f64 = 695_700_000.0;

pub fn native_eclipse(
    r: [f64; 3],
    sun: [f64; 3],
    body_radius: f64,
    sun_radius: f64,
) -> (f64, bool, bool) {
    eclipse_calc(r, sun, body_radius, sun_radius)
}
