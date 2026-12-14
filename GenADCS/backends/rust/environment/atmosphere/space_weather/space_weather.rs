// Recorded solar and geomagnetic indices for NRLMSISE-00 (CelesTrak
// SW-All.csv, pymsis 0.13 conventions). Row i holds the previous day's F10.7,
// the centred 81-day mean F10.7 and the daily Ap of the UTC day starting at
// start_jd + i. estimated[i] marks a day whose F10.7 (the previous day's) was
// interpolated, predicted or replaced by the 81-day mean. Sources: Matzka et al. (2021) doi:10.1029/2020SW002641 (Kp/Ap);
// Tapping (2013) doi:10.1002/swe.20064 (F10.7).

/// Above this F10.7 [sfu] an observation is treated as a solar radio burst.
pub const SOLAR_RADIO_BURST_SFU: f64 = 400.0;

/// Daily F10.7, F10.7A and Ap record covering `[start_jd, end_jd)`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceWeather {
    start_jd: f64,
    f107: Vec<f64>,
    f107a: Vec<f64>,
    ap: Vec<f64>,
    estimated: Vec<bool>,
}

/// Step-function lookup: pinned (finite) values win, then the recorded day,
/// then the fallback values. Returns `[f107, f107a, ap]`.
pub fn space_weather_indices(
    epoch_jd: f64,
    start_jd: f64,
    f107: &[f64],
    f107a: &[f64],
    ap: &[f64],
    pinned: &[f64; 3],
    fallback: &[f64; 3],
) -> [f64; 3] {
    let mut out = *fallback;
    let day = (epoch_jd - start_jd).floor();
    if !f107.is_empty() && day >= 0.0 && day < f107.len() as f64 {
        let i = day as usize;
        out = [f107[i], f107a[i], ap[i]];
    }
    for k in 0..3 {
        if pinned[k].is_finite() {
            out[k] = pinned[k];
        }
    }
    out
}

fn civil_to_jd(year: i64, month: i64, day: i64) -> f64 {
    // Days from 1970-01-01 in the proleptic Gregorian calendar (H. Hinnant's
    // days_from_civil); 1970-01-01T00:00 is JD 2440587.5.
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146_097 + doe - 719_468) as f64 + 2_440_587.5
}

fn parse_date(text: &str) -> Result<f64, String> {
    let parts: Vec<&str> = text.split('-').collect();
    let invalid = || format!("invalid DATE '{text}'; expected YYYY-MM-DD");
    if parts.len() != 3 {
        return Err(invalid());
    }
    let year: i64 = parts[0].parse().map_err(|_| invalid())?;
    let month: i64 = parts[1].parse().map_err(|_| invalid())?;
    let day: i64 = parts[2].parse().map_err(|_| invalid())?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(invalid());
    }
    Ok(civil_to_jd(year, month, day))
}

fn parse_number(text: &str, name: &str) -> Result<f64, String> {
    text.parse::<f64>()
        .map_err(|_| format!("invalid {name} value '{text}'"))
}

impl SpaceWeather {
    /// Store already-aligned daily indices.
    pub fn new(
        start_jd: f64,
        f107: Vec<f64>,
        f107a: Vec<f64>,
        ap: Vec<f64>,
    ) -> Result<Self, String> {
        if !start_jd.is_finite() || ((start_jd - 0.5) - (start_jd - 0.5).round()).abs() > 1e-9 {
            return Err("start_jd must be a finite Julian date at 00:00 UTC".to_owned());
        }
        if f107.is_empty() || f107a.len() != f107.len() || ap.len() != f107.len() {
            return Err("f107, f107a and ap must be non-empty and equally long".to_owned());
        }
        if f107.iter().chain(&f107a).chain(&ap).any(|v| !v.is_finite()) {
            return Err("space-weather indices must be finite".to_owned());
        }
        let estimated = vec![false; f107.len()];
        Ok(Self {
            start_jd,
            f107,
            f107a,
            ap,
            estimated,
        })
    }

    /// Mark the days whose F10.7 was interpolated or predicted.
    pub fn with_estimated(mut self, estimated: Vec<bool>) -> Result<Self, String> {
        if estimated.len() != self.f107.len() {
            return Err("estimated must be as long as f107".to_owned());
        }
        self.estimated = estimated;
        Ok(self)
    }

    /// Read a CelesTrak SW-All.csv style file (columns found by name).
    pub fn from_csv(path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|error| {
            format!("cannot open space-weather file {}: {error}", path.display())
        })?;
        let name = path.display();
        let mut lines = text.lines();
        let header: Vec<&str> = lines
            .next()
            .ok_or_else(|| format!("{name}: empty file"))?
            .split(',')
            .map(str::trim)
            .collect();
        let find = |column: &str| {
            header
                .iter()
                .position(|h| *h == column)
                .ok_or_else(|| format!("{name}: missing column {column}"))
        };
        let date_col = find("DATE")?;
        let ap_col = find("AP_AVG")?;
        let obs_col = find("F10.7_OBS")?;
        let type_col = find("F10.7_DATA_TYPE")?;
        let mean_col = find("F10.7_OBS_CENTER81")?;
        let widest = date_col
            .max(ap_col)
            .max(obs_col)
            .max(type_col)
            .max(mean_col);
        let mut dates: Vec<f64> = Vec::new();
        let mut observed: Vec<f64> = Vec::new();
        let mut centred: Vec<f64> = Vec::new();
        let mut daily_ap: Vec<f64> = Vec::new();
        let mut flagged: Vec<bool> = Vec::new();
        for line in lines {
            if line.trim().is_empty() {
                continue;
            }
            let row: Vec<&str> = line.split(',').map(str::trim).collect();
            if row.len() <= widest {
                break;
            }
            if row[type_col] == "PRM" {
                continue;
            }
            if row[ap_col].is_empty() || row[obs_col].is_empty() || row[mean_col].is_empty() {
                break;
            }
            let jd = parse_date(row[date_col])?;
            if let Some(last) = dates.last() {
                if (jd - last - 1.0).abs() > 1e-9 {
                    return Err(format!("{name}: dates must be consecutive days"));
                }
            }
            let mut obs = parse_number(row[obs_col], "F10.7_OBS")?;
            let mean = parse_number(row[mean_col], "F10.7_OBS_CENTER81")?;
            let mut estimated = row[type_col] == "INT" || row[type_col] == "PRD";
            if obs <= 0.0 || obs > SOLAR_RADIO_BURST_SFU {
                obs = mean;
                estimated = true;
            }
            dates.push(jd);
            observed.push(obs);
            centred.push(mean);
            daily_ap.push(parse_number(row[ap_col], "AP_AVG")?);
            flagged.push(estimated);
        }
        if dates.len() < 2 {
            return Err(format!("{name}: needs at least two complete days"));
        }
        // Day d uses day d - 1's F10.7, so its flag moves with it.
        observed.pop();
        flagged.pop();
        Self::new(
            dates[1],
            observed,
            centred[1..].to_vec(),
            daily_ap[1..].to_vec(),
        )?
        .with_estimated(flagged)
    }

    pub fn start_jd(&self) -> f64 {
        self.start_jd
    }
    /// UTC Julian date just after the last recorded day.
    pub fn end_jd(&self) -> f64 {
        self.start_jd + self.f107.len() as f64
    }
    pub fn f107(&self) -> &[f64] {
        &self.f107
    }
    pub fn f107a(&self) -> &[f64] {
        &self.f107a
    }
    pub fn ap(&self) -> &[f64] {
        &self.ap
    }
    /// Whether each day's F10.7 was interpolated or predicted.
    pub fn estimated(&self) -> &[bool] {
        &self.estimated
    }
    /// Whether the UTC day containing `epoch_jd` is recorded.
    pub fn covers(&self, epoch_jd: f64) -> bool {
        self.start_jd <= epoch_jd && epoch_jd < self.end_jd()
    }
    /// Recorded `[f107, f107a, ap]`; an error outside the record.
    pub fn indices(&self, epoch_jd: f64) -> Result<[f64; 3], String> {
        if !self.covers(epoch_jd) {
            return Err("epoch is outside the space-weather record".to_owned());
        }
        let none = [f64::NAN; 3];
        Ok(space_weather_indices(
            epoch_jd,
            self.start_jd,
            &self.f107,
            &self.f107a,
            &self.ap,
            &none,
            &none,
        ))
    }
}

/// How NRLMSISE-00 finds its indices: pinned (NaN = not pinned), then the
/// record, then the fallback. The default is the fixed 150/150/4 case.
#[derive(Clone, Debug)]
pub struct SpaceWeatherIndices {
    pub record: Option<std::sync::Arc<SpaceWeather>>,
    pub pinned: [f64; 3],
    pub fallback: [f64; 3],
}

impl Default for SpaceWeatherIndices {
    fn default() -> Self {
        Self {
            record: None,
            pinned: [f64::NAN; 3],
            fallback: [150.0, 150.0, 4.0],
        }
    }
}

impl SpaceWeatherIndices {
    /// `[f107, f107a, ap]` used at a UTC epoch.
    pub fn at(&self, epoch_jd: f64) -> [f64; 3] {
        match &self.record {
            Some(record) => space_weather_indices(
                epoch_jd,
                record.start_jd,
                &record.f107,
                &record.f107a,
                &record.ap,
                &self.pinned,
                &self.fallback,
            ),
            None => {
                space_weather_indices(epoch_jd, 0.0, &[], &[], &[], &self.pinned, &self.fallback)
            }
        }
    }
}

/// Effective NRLMSISE-00 density [kg/m^3] with configured indices.
pub fn native_density_indexed(
    position: [f64; 3],
    jd: f64,
    indices: &SpaceWeatherIndices,
) -> Result<f64, String> {
    let [f107, f107a, ap] = indices.at(jd);
    native_density_with(position, jd, f107, f107a, ap, [-1.; 7], true)
}
