use super::*;

pub(super) const DEGREE: usize = 12;
const SIDE: usize = DEGREE + 1;
const COEFFICIENTS: usize = SIDE * SIDE;

/// Native WMM2025 magnetic field model.
pub struct Wmm2025 {
    epoch: f64,
    g: Vec<f64>,
    h: Vec<f64>,
    g_dot: Vec<f64>,
    h_dot: Vec<f64>,
}

/// Calendar year plus the elapsed fraction of that UTC year.
fn decimal_year(epoch_jd: f64) -> f64 {
    decimal_year_and_length(epoch_jd).0
}

/// Decimal year and the length [days] of the calendar year it falls in.
fn decimal_year_and_length(epoch_jd: f64) -> (f64, f64) {
    let mut year = (2000.0 + (epoch_jd - 2451544.5) / 365.25).floor() as i32;
    let mut start = calendar_jd(year, 1, 1);
    if epoch_jd < start {
        year -= 1;
        start = calendar_jd(year, 1, 1);
    }
    let mut end = calendar_jd(year + 1, 1, 1);
    if epoch_jd >= end {
        year += 1;
        start = end;
        end = calendar_jd(year + 1, 1, 1);
    }
    (
        year as f64 + (epoch_jd - start) / (end - start),
        end - start,
    )
}

impl Wmm2025 {
    /// Load the NOAA WMM2025 main-field and secular-variation coefficients.
    pub fn new() -> Result<Self, String> {
        let text = include_str!(
            "../../../../../kernels/environment/magnetic_field_model/wmm/WMM2025.COF"
        );
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().unwrap_or("").split_whitespace().collect();
        if header.len() < 2 || header[1] != "WMM-2025" {
            return Err("not a WMM-2025 coefficient file".to_owned());
        }
        let epoch: f64 = header[0]
            .parse()
            .map_err(|_| "invalid WMM-2025 epoch".to_owned())?;
        let mut values = vec![vec![0.0; COEFFICIENTS]; 4];
        let mut seen = vec![false; COEFFICIENTS];
        let mut count = 0;
        for line in lines {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.is_empty() || parts[0].starts_with("999") {
                break;
            }
            if parts.len() < 6 {
                return Err("malformed WMM coefficient row".to_owned());
            }
            let n: usize = parts[0]
                .parse()
                .map_err(|_| "invalid WMM coefficient row".to_owned())?;
            let m: usize = parts[1]
                .parse()
                .map_err(|_| "invalid WMM coefficient row".to_owned())?;
            if !(1..=DEGREE).contains(&n) || m > n || seen[n * SIDE + m] {
                return Err("invalid WMM coefficient row".to_owned());
            }
            seen[n * SIDE + m] = true;
            count += 1;
            for (k, column) in values.iter_mut().enumerate() {
                column[n * SIDE + m] = parts[2 + k]
                    .parse()
                    .map_err(|_| "invalid WMM coefficient row".to_owned())?;
            }
        }
        if epoch != 2025.0 || count != 90 {
            return Err("incomplete WMM-2025 coefficient file".to_owned());
        }
        let scale = schmidt_table(DEGREE);
        for column in values.iter_mut() {
            for n in 0..SIDE {
                for m in 0..=n {
                    column[n * SIDE + m] *= scale[n][m];
                }
            }
        }
        let h_dot = values.pop().unwrap_or_default();
        let g_dot = values.pop().unwrap_or_default();
        let h = values.pop().unwrap_or_default();
        let g = values.pop().unwrap_or_default();
        Ok(Self {
            epoch,
            g,
            h,
            g_dot,
            h_dot,
        })
    }

    /// Evaluate the field at an inertial position in metres and Julian date.
    pub fn field_inertial_tesla(
        &self,
        position_inertial_m: [f64; 3],
        epoch_jd: f64,
    ) -> Result<[f64; 3], String> {
        if position_inertial_m.iter().any(|value| !value.is_finite()) || !epoch_jd.is_finite() {
            return Err("position and epoch must be finite".to_owned());
        }
        let dt = decimal_year(epoch_jd) - self.epoch;
        if !(0.0..5.0).contains(&dt) {
            return Err("WMM2025 is valid from 2025-01-01 through 2029-12-31".to_owned());
        }
        // Secular variation must use the epoch of this integration stage.
        let g: [f64; COEFFICIENTS] = std::array::from_fn(|i| self.g[i] + dt * self.g_dot[i]);
        let h: [f64; COEFFICIENTS] = std::array::from_fn(|i| self.h[i] + dt * self.h_dot[i]);
        evaluate(position_inertial_m, epoch_jd, &g, &h, DEGREE)
    }

    /// Field [T] and its exact time derivative [T/s] for a spacecraft moving
    /// at `velocity_inertial_m_s`. The secular variation is per decimal year,
    /// so its rate per second divides by the length of the calendar year.
    pub fn field_and_rate_inertial_tesla(
        &self,
        position_inertial_m: [f64; 3],
        velocity_inertial_m_s: [f64; 3],
        epoch_jd: f64,
    ) -> Result<([f64; 3], [f64; 3]), String> {
        if !epoch_jd.is_finite() {
            return Err("position, velocity and epoch must be finite".to_owned());
        }
        let (year, length_days) = decimal_year_and_length(epoch_jd);
        let dt = year - self.epoch;
        if !(0.0..5.0).contains(&dt) {
            return Err("WMM2025 is valid from 2025-01-01 through 2029-12-31".to_owned());
        }
        let per_second = 1.0 / (length_days * 86400.0);
        let g: [f64; COEFFICIENTS] = std::array::from_fn(|i| self.g[i] + dt * self.g_dot[i]);
        let h: [f64; COEFFICIENTS] = std::array::from_fn(|i| self.h[i] + dt * self.h_dot[i]);
        let g_dot: [f64; COEFFICIENTS] = std::array::from_fn(|i| self.g_dot[i] * per_second);
        let h_dot: [f64; COEFFICIENTS] = std::array::from_fn(|i| self.h_dot[i] * per_second);
        evaluate_with_rate(
            position_inertial_m,
            velocity_inertial_m_s,
            epoch_jd,
            &g,
            &h,
            &g_dot,
            &h_dot,
            DEGREE,
        )
    }
}
