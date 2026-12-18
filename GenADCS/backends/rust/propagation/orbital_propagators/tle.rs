//! Two-line element (TLE) parsing, formatting and the SGP4 mean-element fit.
//!
//! The parse follows the reference `twoline2rv` of Vallado et al. (2006,
//! AIAA 2006-6753); formatting, B* from drag geometry and the fixed-point fit
//! follow GenADCS 0.2.2 (`Orbital_State.to_TLE` and `SGP4Orbit`), in SI units.

use std::f64::consts::PI;

use super::sgp4_orbital_propagator::{
    sgp4_error_message, sgp4_init, sgp4_teme, Sgp4Elements, Sgp4Record,
};
use math_native::{cross3 as cross};

const TWO_PI: f64 = 2.0 * PI;
const XPDOTP: f64 = 1440.0 / TWO_PI;
const RHO0: f64 = 0.15696615;
const ALPHA5: &str = "ABCDEFGHJKLMNPQRSTUVWXYZ";
/// TT-compatible Earth GM for Cartesian conversion and fitting (m^3/s^2). SGP4 uses WGS-72.
pub const TLE_EARTH_MU: f64 = crate::earth_constants::EARTH_MU_M3_S2;

/// Parsed TLE: SGP4 elements plus catalogue identification.
#[derive(Clone, Copy, Debug)]
pub struct TleElements {
    pub elements: Sgp4Elements,
    pub satnum: i64,
    pub classification: char,
}

/// Fitted TLE lines, position residual at the epoch (m) and pass count.
#[derive(Clone, Debug)]
pub struct TleFit {
    pub lines: (String, String),
    pub residual_m: f64,
    pub passes: usize,
}

/// Python-style floor modulo.
fn py_mod(x: f64, m: f64) -> f64 {
    let mut out = x % m;
    if out != 0.0 && ((out < 0.0) != (m < 0.0)) {
        out += m;
    }
    out
}

fn wrap_angle(x: f64) -> f64 {
    let y = py_mod(x, TWO_PI);
    if TWO_PI - y < 1e-9 {
        0.0
    } else {
        y
    }
}

fn field<'a>(line: &'a str, start: usize, len: usize) -> &'a str {
    &line[start..(start + len).min(line.len())]
}

fn parse_f64(text: &str) -> Result<f64, String> {
    text.trim()
        .parse::<f64>()
        .map_err(|_| format!("TLE field is not a number: '{text}'"))
}

fn parse_i64(text: &str) -> Result<i64, String> {
    text.trim()
        .parse::<i64>()
        .map_err(|_| format!("TLE field is not a number: '{text}'"))
}

/// Parse `" 12345-3"` style fields as `0.12345e-3`.
fn implied_decimal(text: &str) -> Result<f64, String> {
    let sign = if text.starts_with('-') { -1.0 } else { 1.0 };
    let digits: String = text[1..6].chars().map(|c| if c == ' ' { '0' } else { c }).collect();
    let mantissa = parse_f64(&format!("0.{digits}"))?;
    let exponent = parse_i64(&text[6..8])? as i32;
    Ok(sign * mantissa * 10f64.powi(exponent))
}

fn satnum_from_field(text: &str) -> Result<i64, String> {
    let text = text.trim();
    match text.chars().next() {
        Some(c) if c.is_ascii_alphabetic() => {
            let index = ALPHA5
                .find(c)
                .ok_or_else(|| "invalid Alpha-5 satellite number".to_owned())?;
            Ok((10 + index as i64) * 10000 + parse_i64(&text[1..])?)
        }
        _ => parse_i64(text),
    }
}

fn jd_of_year_start(year: i32) -> f64 {
    367.0 * year as f64 - (7.0 * year as f64 * 0.25).floor() + (275.0f64 / 9.0).floor() + 1721013.5
}

fn calendar_year(jd: f64) -> i32 {
    let z = (jd + 0.5).floor();
    let alpha = ((z - 1867216.25) / 36524.25).floor();
    let a = z + 1.0 + alpha - (alpha / 4.0).floor();
    let b = a + 1524.0;
    let c = ((b - 122.1) / 365.25).floor();
    let d = (365.25 * c).floor();
    let e = ((b - d) / 30.6001).floor();
    let month = if e < 14.0 { e - 1.0 } else { e - 13.0 };
    (if month > 2.0 { c - 4716.0 } else { c - 4715.0 }) as i32
}

/// Modulo-10 checksum of the first 68 characters of a TLE line.
pub fn tle_checksum(line: &str) -> u32 {
    line.chars()
        .take(68)
        .map(|c| match c {
            '0'..='9' => c as u32 - '0' as u32,
            '-' => 1,
            _ => 0,
        })
        .sum::<u32>()
        % 10
}

/// Parse two TLE lines (reference `twoline2rv`).
pub fn parse_tle(line1: &str, line2: &str, verify_checksum: bool) -> Result<TleElements, String> {
    let l1 = line1.trim_end();
    let l2 = line2.trim_end();
    if !l1.is_ascii() || !l2.is_ascii() {
        return Err("TLE lines must be ASCII".into());
    }
    let b1 = l1.as_bytes();
    let b2 = l2.as_bytes();
    if !(b1.len() >= 64
        && l1.starts_with("1 ")
        && b1[8] == b' '
        && b1[23] == b'.'
        && b1[32] == b' '
        && b1[34] == b'.'
        && b1[43] == b' '
        && b1[52] == b' '
        && b1[61] == b' '
        && b1[63] == b' ')
    {
        return Err("TLE line 1 is not in the standard column layout".into());
    }
    if !(b2.len() >= 63
        && l2.starts_with("2 ")
        && b2[7] == b' '
        && b2[11] == b'.'
        && b2[16] == b' '
        && b2[20] == b'.'
        && b2[25] == b' '
        && b2[33] == b' '
        && b2[37] == b'.'
        && b2[42] == b' '
        && b2[46] == b'.'
        && b2[51] == b' ')
    {
        return Err("TLE line 2 is not in the standard column layout".into());
    }
    if l1[2..7] != l2[2..7] {
        return Err("TLE satellite numbers in lines 1 and 2 do not match".into());
    }
    if verify_checksum {
        for (number, line) in [(1, l1), (2, l2)] {
            let bytes = line.as_bytes();
            if bytes.len() >= 69
                && bytes[68].is_ascii_digit()
                && u32::from(bytes[68] - b'0') != tle_checksum(line)
            {
                return Err(format!("TLE line {number} checksum does not match"));
            }
        }
    }
    let two_digit_year = parse_i64(field(l1, 18, 2))? as i32;
    let epoch_days = parse_f64(field(l1, 20, 12))?;
    let ndot = parse_f64(field(l1, 33, 10))?;
    let nddot = implied_decimal(field(l1, 44, 8))?;
    let bstar = implied_decimal(field(l1, 53, 8))?;
    let inclo = parse_f64(field(l2, 8, 8))?;
    let nodeo = parse_f64(field(l2, 17, 8))?;
    let ecc: String = field(l2, 26, 7).chars().map(|c| if c == ' ' { '0' } else { c }).collect();
    let ecco = parse_f64(&format!("0.{ecc}"))?;
    let argpo = parse_f64(field(l2, 34, 8))?;
    let mo = parse_f64(field(l2, 43, 8))?;
    let no_revday = parse_f64(field(l2, 52, 11))?;
    let satnum = satnum_from_field(field(l1, 2, 5))?;
    let year = two_digit_year + if two_digit_year < 57 { 2000 } else { 1900 };
    let deg = PI / 180.0;
    Ok(TleElements {
        elements: Sgp4Elements {
            epoch_jd: jd_of_year_start(year) + epoch_days,
            bstar,
            ndot: ndot / (XPDOTP * 1440.0),
            nddot: nddot / (XPDOTP * 1440.0 * 1440.0),
            ecco,
            argpo: argpo * deg,
            inclo: inclo * deg,
            mo: mo * deg,
            no_kozai: no_revday / XPDOTP,
            nodeo: nodeo * deg,
        },
        satnum,
        classification: if b1[7] == b' ' { 'U' } else { b1[7] as char },
    })
}

/// Parse and initialise; fails on malformed lines only.
pub fn tle_record(line1: &str, line2: &str, verify_checksum: bool) -> Result<Sgp4Record, String> {
    Ok(sgp4_init(&parse_tle(line1, line2, verify_checksum)?.elements))
}

/// B* in the TLE's 8-character implied-decimal/exponent field.
pub fn tle_bstar_field(value: f64) -> Result<String, String> {
    if !value.is_finite() {
        return Err("bstar must be finite".into());
    }
    if value == 0.0 {
        return Ok(" 00000-0".into());
    }
    // At exponent -9 leading zeros are allowed. Scale directly in
    // units of 1e-14 to round halfway cases only once.
    let mut exponent = (value.abs().log10().floor() as i32 + 1).max(-9);
    let scaled = if exponent == -9 {
        value.abs() * 1e14
    } else {
        value.abs() / 10f64.powi(exponent) * 1e5
    };
    let mut mantissa = scaled.round_ties_even() as i64;
    if mantissa >= 100000 {
        mantissa /= 10;
        exponent += 1;
    }
    if mantissa == 0 || exponent > 9 {
        return Err("bstar magnitude cannot be represented in a TLE".into());
    }
    Ok(format!(
        "{}{:05}{}{}",
        if value < 0.0 { '-' } else { ' ' },
        mantissa,
        if exponent >= 0 { '+' } else { '-' },
        exponent.abs()
    ))
}

/// Format mean elements (radians, rev/day, UTC JD) as TLE lines (0.2.2 layout).
#[allow(clippy::too_many_arguments)]
pub fn format_tle(
    epoch_jd: f64,
    inclination: f64,
    ascending_node: f64,
    eccentricity: f64,
    argument_of_periapsis: f64,
    mean_anomaly: f64,
    mean_motion_rev_per_day: f64,
    bstar: f64,
    satellite_number: i64,
    classification: char,
) -> Result<(String, String), String> {
    if !(0..=99999).contains(&satellite_number) {
        return Err("satellite_number must be between 0 and 99999".into());
    }
    if !matches!(classification, 'U' | 'C' | 'S') {
        return Err("classification must be 'U', 'C', or 'S'".into());
    }
    if !(0.0..1.0).contains(&eccentricity) {
        return Err("a TLE needs 0 <= e < 1".into());
    }
    let year = calendar_year(epoch_jd);
    if !(1957..=2056).contains(&year) {
        return Err("TLE epochs must lie between 1957 and 2056".into());
    }
    let epoch_day = epoch_jd - jd_of_year_start(year);
    let rad = 180.0 / PI;
    let inc = inclination * rad;
    let raan = py_mod(ascending_node * rad, 360.0);
    let argp = py_mod(argument_of_periapsis * rad, 360.0);
    let ma = py_mod(mean_anomaly * rad, 360.0);
    let e7 = (eccentricity * 1e7).round_ties_even() as i64;
    if e7 >= 10_000_000 {
        return Err("eccentricity cannot be represented in a TLE".into());
    }
    // Check the rounded field, since even a value below 100 can need 12 columns.
    let motion = format!("{mean_motion_rev_per_day:11.8}");
    if !mean_motion_rev_per_day.is_finite()
        || mean_motion_rev_per_day <= 0.0
        || motion.len() != 11
        || motion == " 0.00000000"
    {
        return Err("mean motion cannot be represented in a TLE".into());
    }
    let mut line1 = format!(
        "1 {satellite_number:05}{classification} 00000A   {:02}{epoch_day:012.8}  .00000000  00000-0 {} 0  999",
        year % 100,
        tle_bstar_field(bstar)?
    );
    let mut line2 = format!(
        "2 {satellite_number:05} {inc:8.4} {raan:8.4} {e7:07} {argp:8.4} {ma:8.4} {motion}00000"
    );
    let c1 = tle_checksum(&line1);
    let c2 = tle_checksum(&line2);
    line1.push_str(&c1.to_string());
    line2.push_str(&c2.to_string());
    Ok((line1, line2))
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Classical elliptic elements `[a, e, i, raan, argp, nu]` (0.2.2 rule).
pub fn classical_from_rv(r: [f64; 3], v: [f64; 3], mu: f64) -> Result<[f64; 6], String> {
    let rn = norm(r);
    let vn = norm(v);
    if !mu.is_finite() || mu <= 0.0 || rn == 0.0 {
        return Err("mu must be finite and positive and position must be nonzero".into());
    }
    let h = cross(r, v);
    let hn = norm(h);
    if hn == 0.0 {
        return Err("Keplerian elements are undefined for a radial state".into());
    }
    let vh = cross(v, h);
    let evec = [vh[0] / mu - r[0] / rn, vh[1] / mu - r[1] / rn, vh[2] / mu - r[2] / rn];
    let e = norm(evec);
    let potential = mu / rn;
    let energy = vn * vn / 2.0 - potential;
    // Near escape speed the two terms can cancel to either sign.
    if !energy.is_finite() || energy >= -8.0 * f64::EPSILON * potential {
        return Err("classical elliptic elements require a bound orbit".into());
    }
    let a = -mu / (2.0 * energy);
    let inc = (h[2] / hn).clamp(-1.0, 1.0).acos();
    let nvec = [-h[1], h[0], 0.0];
    let nn = norm(nvec);
    let tol = 1e-12;
    let sign_hz = if h[2] > 0.0 {
        1.0
    } else if h[2] < 0.0 {
        -1.0
    } else {
        0.0
    };
    let raan = if nn > tol { py_mod(nvec[1].atan2(nvec[0]), TWO_PI) } else { 0.0 };
    let (argp, nu);
    if e > tol {
        argp = if nn > tol {
            py_mod(
                (dot(cross(nvec, evec), h) / (nn * e * hn)).atan2(dot(nvec, evec) / (nn * e)),
                TWO_PI,
            )
        } else {
            py_mod((sign_hz * evec[1]).atan2(evec[0]), TWO_PI)
        };
        nu = py_mod(
            (dot(cross(evec, r), h) / (e * rn * hn)).atan2(dot(evec, r) / (e * rn)),
            TWO_PI,
        );
    } else {
        argp = 0.0;
        nu = if nn > tol {
            py_mod(
                (dot(cross(nvec, r), h) / (nn * rn * hn)).atan2(dot(nvec, r) / (nn * rn)),
                TWO_PI,
            )
        } else {
            py_mod((sign_hz * r[1]).atan2(r[0]), TWO_PI)
        };
    }
    Ok([a, e, inc, wrap_angle(raan), wrap_angle(argp), wrap_angle(nu)])
}

/// Mean anomaly from eccentricity and true anomaly, in `[0, 2 pi)`.
pub fn mean_anomaly_from_true(e: f64, nu: f64) -> f64 {
    let big_e = 2.0 * ((1.0 - e).sqrt() * (nu / 2.0).sin()).atan2((1.0 + e).sqrt() * (nu / 2.0).cos());
    py_mod(big_e - e * big_e.sin(), TWO_PI)
}

fn equinoctial_from_rv(r: [f64; 3], v: [f64; 3], mu: f64) -> Result<[f64; 6], String> {
    let c = classical_from_rv(r, v, mu)?;
    let (a, e, inc, raan, argp) = (c[0], c[1], c[2], c[3], c[4]);
    let mean = mean_anomaly_from_true(e, c[5]);
    let lon_peri = raan + argp;
    let t = (inc / 2.0).tan();
    Ok([a, e * lon_peri.cos(), e * lon_peri.sin(), t * raan.cos(), t * raan.sin(), lon_peri + mean])
}

fn classical_from_equinoctial(q: [f64; 6]) -> [f64; 6] {
    let [a, f, g, h, k, lon] = q;
    let e = f.hypot(g);
    let inc = 2.0 * h.hypot(k).atan();
    let raan = if h.hypot(k) > 1e-12 { k.atan2(h) } else { 0.0 };
    let lon_peri = if e > 1e-12 { g.atan2(f) } else { raan };
    let argp = lon_peri - raan;
    [a, e, inc, py_mod(raan, TWO_PI), py_mod(argp, TWO_PI), py_mod(lon - lon_peri, TWO_PI)]
}

/// Rotate the GCRF state to TEME and format its osculating elements with B* = 0.
pub fn osculating_tle(
    position: [f64; 3],
    velocity: [f64; 3],
    julian_date: f64,
    satellite_number: i64,
    classification: char,
) -> Result<(String, String), String> {
    let mu = TLE_EARTH_MU;
    // Invert the SGP4 import rotation for both quasi-inertial vectors.
    let jd_tt = math_native::utc_jd_to_tt_jd_native(julian_date).map_err(str::to_owned)?;
    let to_teme = frames_native::gcrf_to_teme_matrix_native(jd_tt);
    let c = classical_from_rv(
        frames_native::transform_vector_native(position, to_teme),
        frames_native::transform_vector_native(velocity, to_teme),
        mu,
    )?;
    let mean_motion = (mu / (c[0] * c[0] * c[0])).sqrt() * 86400.0 / TWO_PI;
    format_tle(
        julian_date,
        c[2],
        c[3],
        c[1],
        c[4],
        mean_anomaly_from_true(c[1], c[5]),
        mean_motion,
        0.0,
        satellite_number,
        classification,
    )
}

/// `B* = 0.5 rho0 (sum Cd A / 4) / m` with `rho0 = 0.15696615 kg/m^2/ER`.
pub fn average_bstar(areas: &[f64], drag_coefficients: &[f64], mass: f64) -> Result<f64, String> {
    if mass.is_nan() || mass <= 0.0 {
        return Err("satellite mass must be positive to derive B*".into());
    }
    if areas.len() != drag_coefficients.len() {
        return Err("panel arrays must have matching sizes".into());
    }
    let total: f64 = areas.iter().zip(drag_coefficients).map(|(a, c)| a * c).sum();
    let value = 0.5 * RHO0 * (total / 4.0) / mass;
    if !value.is_finite() {
        return Err("bstar must be finite".into());
    }
    Ok(value)
}

/// Fixed-point fit of SGP4 mean elements to a GCRF state (0.2.2 `_fit_tle`).
/// The Python binding calls [`fit_tle_from_epoch`] directly, so this
/// convenience wrapper exists for the in-crate tests only.
#[cfg(test)]
pub fn fit_tle(
    position: [f64; 3],
    velocity: [f64; 3],
    julian_date: f64,
    bstar: f64,
    fit_iterations: usize,
    fit_tol_m: f64,
) -> Result<TleFit, String> {
    fit_tle_from_epoch(position, velocity, julian_date, bstar, fit_iterations, fit_tol_m, 0.0)
}

pub(crate) fn fit_tle_from_epoch(
    position: [f64; 3],
    velocity: [f64; 3],
    julian_date: f64,
    bstar: f64,
    fit_iterations: usize,
    fit_tol_m: f64,
    residual_s: f64,
) -> Result<TleFit, String> {
    let mu = TLE_EARTH_MU;
    if !bstar.is_finite() {
        return Err("bstar must be finite".into());
    }
    if fit_iterations == 0 {
        return Err("fit_iterations must be a positive integer".into());
    }
    if !fit_tol_m.is_finite() || fit_tol_m <= 0.0 {
        return Err("fit_tol_m must be finite and positive".into());
    }
    // Keep target, mean elements and trial states in the same TEME frame.
    let jd_tt = math_native::utc_jd_to_tt_jd_native(julian_date).map_err(str::to_owned)?;
    let to_teme = frames_native::gcrf_to_teme_matrix_native(jd_tt);
    let position = frames_native::transform_vector_native(position, to_teme);
    let velocity = frames_native::transform_vector_native(velocity, to_teme);
    let target = equinoctial_from_rv(position, velocity, mu)?;
    let mut mean = target;
    let mut best = TleFit {
        lines: (String::new(), String::new()),
        residual_m: f64::INFINITY,
        passes: 0,
    };
    let trial = |mean| -> Result<_, String> {
        let c = classical_from_equinoctial(mean);
        if !(c[0].is_finite() && c[0] > 0.0 && (0.0..1.0).contains(&c[1])) {
            return Err("SGP4 mean-element fit left the elliptic range; the orbit is not \
                        representable by a TLE"
                .into());
        }
        let mean_motion = (mu / (c[0] * c[0] * c[0])).sqrt() * 86400.0 / TWO_PI;
        let lines = format_tle(julian_date, c[2], c[3], c[1], c[4], c[5], mean_motion, bstar, 99999, 'U')?;
        let record = tle_record(&lines.0, &lines.1, true)?;
        let tsince = (julian_date - record.elements.epoch_jd) * 1440.0 + residual_s / 60.0;
        let (code, r_km, v_km_s) = sgp4_teme(&record, tsince);
        if code != 0 {
            return Err(format!("TLE fit failed: {}", sgp4_error_message(code)));
        }
        let r = r_km.map(|x| 1000.0 * x);
        let v = v_km_s.map(|x| 1000.0 * x);
        let residual = norm([r[0] - position[0], r[1] - position[1], r[2] - position[2]]);
        if !residual.is_finite() || !v.iter().all(|x| x.is_finite()) {
            return Err("TLE fit failed: non-finite SGP4 state".into());
        }
        Ok((lines, r, v, residual))
    };
    let mut refining = false;
    for k in 1..=fit_iterations {
        // A failed correction does not invalidate an earlier TLE.
        let (lines, r, v, residual) = match trial(mean) {
            Ok(candidate) => candidate,
            Err(_) if best.passes > 0 => break,
            Err(error) => return Err(error),
        };
        if residual < best.residual_m {
            best = TleFit {
                lines,
                residual_m: residual,
                passes: k,
            };
        }
        if refining {
            break;
        }
        // Try one more correction for mean-element precision, keeping the best fit.
        refining = residual < fit_tol_m;
        let Ok(osc) = equinoctial_from_rv(r, v, mu) else {
            break;
        };
        let mut delta = [0.0; 6];
        for i in 0..6 {
            delta[i] = target[i] - osc[i];
        }
        delta[5] = py_mod(delta[5] + PI, TWO_PI) - PI;
        for i in 0..6 {
            mean[i] += delta[i];
        }
    }
    Ok(best)
}
