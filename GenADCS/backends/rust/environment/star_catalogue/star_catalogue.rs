//! Fixed inertial star directions with visual magnitudes, sorted by
//! (vmag, id) so the first visible star is the brightest. RA/Dec to unit
//! vector follows Vallado (2013); the bundled Bright Star
//! Catalogue is Hoffleit and Warren (1991), CDS catalogue V/50.
use std::path::{Path, PathBuf};

/// Mean lunar radius [m], as GenADCS 0.2.2 (1737.4 km).
pub const MOON_RADIUS_M: f64 = 1_737_400.0;
pub const STAR_EARTH_RADIUS_M: f64 = crate::earth_constants::EARTH_EQUATORIAL_RADIUS_M;
const DEG: f64 = std::f64::consts::PI / 180.0;

/// GenADCS 0.2.2 StarCatalog: HIP id, name, RA [deg], Dec [deg], Vmag.
const DEFAULT_STARS: [(i64, &str, f64, f64, f64); 30] = [
    (32349, "Sirius", 101.287, -16.716, -1.46),
    (30438, "Canopus", 95.988, -52.696, -0.72),
    (71683, "Alpha Centauri", 219.902, -60.834, -0.27),
    (69673, "Arcturus", 213.915, 19.182, -0.05),
    (91262, "Vega", 279.235, 38.784, 0.03),
    (24608, "Capella", 79.172, 45.998, 0.08),
    (24436, "Rigel", 78.634, -8.202, 0.13),
    (37279, "Procyon", 114.826, 5.225, 0.34),
    (27989, "Betelgeuse", 88.793, 7.407, 0.42),
    (7588, "Achernar", 24.429, -57.237, 0.46),
    (68702, "Hadar", 210.956, -60.373, 0.61),
    (97649, "Altair", 297.696, 8.868, 0.76),
    (21421, "Aldebaran", 68.980, 16.509, 0.85),
    (65474, "Spica", 201.298, -11.161, 0.97),
    (80763, "Antares", 247.352, -26.432, 1.09),
    (37826, "Pollux", 116.329, 28.026, 1.14),
    (113368, "Fomalhaut", 344.413, -29.622, 1.16),
    (102098, "Deneb", 310.358, 45.280, 1.25),
    (62434, "Mimosa", 191.930, -59.689, 1.25),
    (60718, "Acrux", 186.650, -63.099, 1.33),
    (25336, "Bellatrix", 81.283, 6.350, 1.64),
    (26311, "Alnilam", 84.053, -1.202, 1.69),
    (26727, "Alnitak", 85.190, -1.943, 1.77),
    (15863, "Mirfak", 51.081, 49.861, 1.79),
    (11767, "Polaris", 37.954, 89.264, 2.02),
    (5447, "Mirach", 17.433, 35.621, 2.05),
    (677, "Alpheratz", 2.097, 29.091, 2.06),
    (27366, "Saiph", 86.939, -9.670, 2.07),
    (3179, "Schedar", 10.127, 56.537, 2.23),
    (746, "Caph", 2.295, 59.150, 2.27),
];

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Cosine of the angular radius of a sphere seen from `distance`,
/// sqrt(1 - (radius / distance)^2) = cos(asin(radius / distance)).
pub fn disc_cosine(body_radius: f64, distance: f64) -> f64 {
    let ratio = (body_radius / distance).min(1.0);
    (1.0 - ratio * ratio).sqrt()
}

/// Where a catalogue came from, for saving configurations.
#[derive(Clone, Debug, PartialEq)]
pub enum CatalogueSource {
    Custom,
    Default,
    BrightStar(Option<f64>),
}

#[derive(Clone, Debug)]
pub struct StarCatalogue {
    directions: Vec<[f64; 3]>,
    vmag: Vec<f64>,
    ids: Vec<i64>,
    names: Vec<String>,
    pub source: CatalogueSource,
}

struct Visibility {
    nadir: [f64; 3],
    cos_earth: f64,
    moon_dir: [f64; 3],
    cos_moon: f64,
    cos_fov: f64,
}

impl Visibility {
    fn new(fov: f64, position: [f64; 3], earth_radius: f64, moon: [f64; 3]) -> Self {
        let mut v = Self {
            nadir: [0.0; 3],
            cos_earth: 2.0,
            moon_dir: [0.0; 3],
            cos_moon: 2.0,
            cos_fov: fov.cos(),
        };
        let r = norm(position);
        if r > 0.0 {
            v.nadir = position.map(|x| -x / r);
            v.cos_earth = disc_cosine(earth_radius, r);
        }
        let d = norm(moon);
        if d > 0.0 {
            v.moon_dir = moon.map(|x| x / d);
            v.cos_moon = disc_cosine(MOON_RADIUS_M, d);
        }
        v
    }
    fn visible(&self, s: [f64; 3], boresight: [f64; 3]) -> bool {
        dot(s, boresight) >= self.cos_fov
            && dot(s, self.nadir) <= self.cos_earth
            && dot(s, self.moon_dir) <= self.cos_moon
    }
}

fn finite(v: [f64; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}
fn unit(v: [f64; 3], name: &str) -> Result<[f64; 3], String> {
    if !finite(v) {
        return Err(format!("{name} must be a finite 3-vector"));
    }
    let n = norm(v);
    if n == 0.0 {
        return Err(format!("{name} must be nonzero"));
    }
    Ok(v.map(|x| x / n))
}
fn wrap_ra(x: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let value = x % two_pi;
    if value < 0.0 {
        value + two_pi
    } else {
        value
    }
}
/// Whole-field parses that fail like Python int()/float().
fn int_field(line: &str, a: usize, b: usize) -> Option<i64> {
    let text = line.get(a..b)?.trim();
    if text.is_empty() {
        return None;
    }
    text.parse::<i64>().ok()
}
fn float_field(line: &str, a: usize, b: usize) -> Option<f64> {
    let text = line.get(a..b)?.trim();
    if text.is_empty() {
        return None;
    }
    text.parse::<f64>().ok()
}

impl StarCatalogue {
    pub fn new(
        directions: Vec<[f64; 3]>,
        vmag: Vec<f64>,
        ids: Option<Vec<i64>>,
        names: Option<Vec<String>>,
    ) -> Result<Self, String> {
        let n = directions.len();
        if vmag.len() != n {
            return Err("directions must be (n, 3) and vmag (n,)".into());
        }
        let ids = ids.unwrap_or_else(|| (0..n as i64).collect());
        if ids.len() != n {
            return Err("ids must have one entry per star".into());
        }
        let names = names.unwrap_or_default();
        if !names.is_empty() && names.len() != n {
            return Err("names must have one entry per star".into());
        }
        let mut unit_directions = Vec::with_capacity(n);
        for (d, m) in directions.iter().zip(&vmag) {
            if !finite(*d) || !m.is_finite() {
                return Err("star directions and magnitudes must be finite".into());
            }
            let length = norm(*d);
            if length == 0.0 {
                return Err("star directions must be nonzero".into());
            }
            unit_directions.push(d.map(|x| x / length));
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            vmag[a]
                .partial_cmp(&vmag[b])
                .unwrap()
                .then(ids[a].cmp(&ids[b]))
        });
        Ok(Self {
            directions: order.iter().map(|&k| unit_directions[k]).collect(),
            vmag: order.iter().map(|&k| vmag[k]).collect(),
            ids: order.iter().map(|&k| ids[k]).collect(),
            names: if names.is_empty() {
                Vec::new()
            } else {
                order.iter().map(|&k| names[k].clone()).collect()
            },
            source: CatalogueSource::Custom,
        })
    }
    pub fn from_ra_dec(
        ra: &[f64],
        dec: &[f64],
        vmag: Vec<f64>,
        ids: Option<Vec<i64>>,
        names: Option<Vec<String>>,
    ) -> Result<Self, String> {
        if ra.len() != dec.len() {
            return Err("ra and dec must have the same length".into());
        }
        let directions = ra
            .iter()
            .zip(dec)
            .map(|(&a, &d)| [d.cos() * a.cos(), d.cos() * a.sin(), d.sin()])
            .collect();
        Self::new(directions, vmag, ids, names)
    }
    /// The 30 bright navigation stars of GenADCS 0.2.2 (HIP ids).
    pub fn default_catalogue() -> Self {
        let ra: Vec<f64> = DEFAULT_STARS.iter().map(|s| s.2 * DEG).collect();
        let dec: Vec<f64> = DEFAULT_STARS.iter().map(|s| s.3 * DEG).collect();
        let mut catalogue = Self::from_ra_dec(
            &ra,
            &dec,
            DEFAULT_STARS.iter().map(|s| s.4).collect(),
            Some(DEFAULT_STARS.iter().map(|s| s.0).collect()),
            Some(DEFAULT_STARS.iter().map(|s| s.1.to_owned()).collect()),
        )
        .expect("the default catalogue is valid");
        catalogue.source = CatalogueSource::Default;
        catalogue
    }
    /// The bundled file relative to this crate's source tree.
    pub fn bright_star_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../kernels/environment/star_catalogue/bsc5/bsc5_catalog.dat")
    }
    /// The CDS V/50 Bright Star Catalogue (HR ids), stars with Vmag <=
    /// `max_vmag` (all when `None`). Columns as GenADCS 0.2.2: HR 1-4,
    /// RA h/m/s 76-83, Dec sign/d/m/s 84-90, Vmag 103-107 (1-based).
    pub fn bright_star(max_vmag: Option<f64>, path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot open Bright Star Catalogue {}: {e}", path.display()))?;
        let (mut ra, mut dec, mut vmag, mut ids, mut names) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for raw in text.split('\n') {
            let line = raw.strip_suffix('\r').unwrap_or(raw);
            if line.len() < 107 || !line.is_ascii() {
                continue;
            }
            let parsed = (|| {
                Some((
                    int_field(line, 0, 4)?,
                    int_field(line, 75, 77)?,
                    int_field(line, 77, 79)?,
                    float_field(line, 79, 83)?,
                    int_field(line, 84, 86)?,
                    int_field(line, 86, 88)?,
                    int_field(line, 88, 90)?,
                    float_field(line, 102, 107)?,
                ))
            })();
            let Some((hr, ra_h, ra_m, ra_s, dec_d, dec_m, dec_s, magnitude)) = parsed else {
                continue;
            };
            let sign = line.as_bytes()[83];
            if (sign != b'+' && sign != b'-')
                || !(0..24).contains(&ra_h)
                || !(0..60).contains(&ra_m)
                || !(ra_s >= 0.0 && ra_s < 60.0)
                || !(0..=90).contains(&dec_d)
                || !(0..60).contains(&dec_m)
                || !(0..60).contains(&dec_s)
                || !magnitude.is_finite()
            {
                continue;
            }
            if max_vmag.is_some_and(|limit| magnitude > limit) {
                continue;
            }
            let dec_abs = dec_d as f64 + dec_m as f64 / 60.0 + dec_s as f64 / 3600.0;
            ids.push(hr);
            ra.push(15.0 * (ra_h as f64 + ra_m as f64 / 60.0 + ra_s / 3600.0) * DEG);
            dec.push((if sign == b'+' { dec_abs } else { -dec_abs }) * DEG);
            vmag.push(magnitude);
            let name = line[4..14].trim();
            names.push(if name.is_empty() {
                format!("HR {hr}")
            } else {
                name.to_owned()
            });
        }
        if ids.is_empty() {
            return Err("no usable Bright Star Catalogue entries".into());
        }
        Self::from_ra_dec(&ra, &dec, vmag, Some(ids), Some(names))
    }
    pub fn len(&self) -> usize {
        self.directions.len()
    }
    pub fn is_empty(&self) -> bool {
        self.directions.is_empty()
    }
    pub fn directions(&self) -> &[[f64; 3]] {
        &self.directions
    }
    pub fn vmag(&self) -> &[f64] {
        &self.vmag
    }
    pub fn ids(&self) -> &[i64] {
        &self.ids
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn ra(&self) -> Vec<f64> {
        self.directions
            .iter()
            .map(|s| wrap_ra(s[1].atan2(s[0])))
            .collect()
    }
    pub fn dec(&self) -> Vec<f64> {
        self.directions
            .iter()
            .map(|s| s[2].clamp(-1.0, 1.0).asin())
            .collect()
    }
    pub fn stars_in_cone(
        &self,
        direction: [f64; 3],
        radius: f64,
        max_vmag: Option<f64>,
    ) -> Result<Vec<usize>, String> {
        if !(0.0..=std::f64::consts::PI).contains(&radius) {
            return Err("radius must be between 0 and pi".into());
        }
        let axis = unit(direction, "direction")?;
        let threshold = radius.cos() - 1e-14;
        Ok((0..self.len())
            .filter(|&k| {
                dot(self.directions[k], axis) >= threshold
                    && max_vmag.map_or(true, |m| self.vmag[k] <= m)
            })
            .collect())
    }
    pub fn stars_in_region(
        &self,
        ra_min: f64,
        ra_max: f64,
        dec_min: f64,
        dec_max: f64,
        max_vmag: Option<f64>,
    ) -> Result<Vec<usize>, String> {
        if ![ra_min, ra_max, dec_min, dec_max]
            .iter()
            .all(|x| x.is_finite())
        {
            return Err("sky-region angles must be finite".into());
        }
        let half_pi = std::f64::consts::FRAC_PI_2;
        if !(-half_pi <= dec_min && dec_min <= dec_max && dec_max <= half_pi) {
            return Err("declination bounds must be ordered and within [-pi/2, pi/2]".into());
        }
        let full = (ra_max - ra_min).abs() >= 2.0 * std::f64::consts::PI;
        let (lo, hi) = (wrap_ra(ra_min), wrap_ra(ra_max));
        let (ras, decs) = (self.ra(), self.dec());
        Ok((0..self.len())
            .filter(|&k| {
                let in_ra = full
                    || if lo <= hi {
                        ras[k] >= lo && ras[k] <= hi
                    } else {
                        ras[k] >= lo || ras[k] <= hi
                    };
                in_ra
                    && decs[k] >= dec_min
                    && decs[k] <= dec_max
                    && max_vmag.map_or(true, |m| self.vmag[k] <= m)
            })
            .collect())
    }
    /// Stars within `fov_half_angle` of `boresight` and outside the Earth
    /// disc (`position`: spacecraft [m], zero = no test) and Moon disc
    /// (`moon`: Moon relative to the spacecraft [m], zero = no test).
    pub fn visible_stars(
        &self,
        boresight: [f64; 3],
        fov_half_angle: f64,
        position: [f64; 3],
        earth_radius: f64,
        moon: [f64; 3],
    ) -> Result<Vec<usize>, String> {
        if !fov_half_angle.is_finite() || !(0.0..=std::f64::consts::PI).contains(&fov_half_angle) {
            return Err("fov_half_angle must be in [0, pi]".into());
        }
        if !earth_radius.is_finite() || earth_radius <= 0.0 {
            return Err("earth_radius must be positive".into());
        }
        if !finite(position) {
            return Err("position must be a finite 3-vector".into());
        }
        if !finite(moon) {
            return Err("moon must be a finite 3-vector".into());
        }
        let b = unit(boresight, "boresight")?;
        let v = Visibility::new(fov_half_angle, position, earth_radius, moon);
        Ok((0..self.len())
            .filter(|&k| v.visible(self.directions[k], b))
            .collect())
    }
    /// Number of visible stars; counting stops at `stop_at` when positive.
    pub fn count_visible_stars(
        &self,
        boresight: [f64; 3],
        fov_half_angle: f64,
        position: [f64; 3],
        earth_radius: f64,
        moon: [f64; 3],
        stop_at: usize,
    ) -> usize {
        count_visible(
            &self.directions,
            boresight,
            fov_half_angle,
            position,
            earth_radius,
            moon,
            stop_at,
        )
    }
}

/// Count visible stars in a slice of unit directions (see
/// [`StarCatalogue::visible_stars`]); counting stops at `stop_at` when positive.
pub fn count_visible(
    directions: &[[f64; 3]],
    boresight: [f64; 3],
    fov_half_angle: f64,
    position: [f64; 3],
    earth_radius: f64,
    moon: [f64; 3],
    stop_at: usize,
) -> usize {
    let v = Visibility::new(fov_half_angle, position, earth_radius, moon);
    let mut count = 0;
    for &s in directions {
        if v.visible(s, boresight) {
            count += 1;
            if stop_at > 0 && count >= stop_at {
                break;
            }
        }
    }
    count
}
