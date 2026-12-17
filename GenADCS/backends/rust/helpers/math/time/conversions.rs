// Julian dates in the named time scale (UTC, TAI, TT, TDB, UT1).
// See docs/source/CONVENTIONS.md.
const SECS: f64 = 86400.0;

/// UTC Julian date and TAI-UTC seconds per row, from the table all backends share.
fn leap_seconds() -> &'static [(f64, f64)] {
    static TABLE: std::sync::OnceLock<Vec<(f64, f64)>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        include_str!("../../../../shared/leap_seconds.inc")
            .lines()
            .filter(|line| line.starts_with('{'))
            .map(|line| {
                let (jd, offset) = line.trim_matches(&['{', '}', ','][..]).split_once(',').unwrap();
                (jd.trim().parse().unwrap(), offset.trim().parse().unwrap())
            })
            .collect()
    })
}

pub fn tai_offset_native(jd: f64) -> Result<f64, &'static str> {
    let leaps = leap_seconds();
    if !jd.is_finite() || jd < leaps[0].0 {
        return Err("UTC/TAI conversion is supported from 1972-01-01");
    }
    Ok(leaps.iter().filter(|(e, _)| jd >= *e).last().unwrap().1)
}
/// Annual and semiannual approximation to TDB - TT in seconds.
/// The coefficients follow Kaplan, USNO Circular 179 (2005), eq. 2.6
/// (arXiv:astro-ph/0602086), terms 1 and 3. The phase uses the
/// GenADCS approximation for the Earth's mean anomaly g.
pub fn tdb_tt_native(t: f64) -> f64 {
    let g = (357.53 + 0.9856003 * (t - 2451545.0)).to_radians();
    0.001657 * g.sin() + 0.000014 * (2. * g).sin()
}
pub fn calendar_to_jd_native(year: i32, month: i32, day: i32, hour: i32, minute: i32, second: f64) -> f64 {
    let (mut y, mut m) = (year, month);
    if m <= 2 {
        y -= 1;
        m += 12
    }
    let a = y.div_euclid(100);
    let b = 2 - a + a.div_euclid(4);
    ((365.25 * (y + 4716) as f64).floor()
        + (30.6001 * (m + 1) as f64).floor()
        + day as f64
        + b as f64
        - 1524.5)
        + (hour as f64 * 3600. + minute as f64 * 60. + second) / SECS
}
pub fn jd_to_calendar_native(jd: f64) -> (i32, i32, i32, i32, i32, f64) {
    let zf = (jd + 0.5).floor();
    let f = jd + 0.5 - zf;
    let z = zf as i32;
    let alpha = ((z as f64 - 1867216.25) / 36524.25).floor() as i32;
    let a = z + 1 + alpha - alpha.div_euclid(4);
    let b = a + 1524;
    let c = ((b as f64 - 122.1) / 365.25).floor() as i32;
    let d = (365.25 * c as f64).floor() as i32;
    let e = ((b - d) as f64 / 30.6001).floor() as i32;
    let dayf = (b - d - (30.6001 * e as f64).floor() as i32) as f64 + f;
    let day = dayf.floor() as i32;
    let month = if e < 14 { e - 1 } else { e - 13 };
    let year = if month > 2 { c - 4716 } else { c - 4715 };
    let mut s = (dayf - day as f64) * SECS;
    let h = (s / 3600.).floor() as i32;
    s -= h as f64 * 3600.;
    let m = (s / 60.).floor() as i32;
    s -= m as f64 * 60.;
    (year, month, day, h, m, s)
}
pub fn utc_jd_to_tai_jd_native(jd: f64) -> Result<f64, &'static str> {
    Ok(jd + tai_offset_native(jd)? / SECS)
}
pub fn tai_jd_to_utc_jd_native(jd: f64) -> Result<f64, &'static str> {
    let mut u = jd - 10. / SECS;
    for _ in 0..3 {
        u = jd - tai_offset_native(u)? / SECS
    }
    Ok(u)
}
pub fn tai_jd_to_tt_jd_native(jd: f64) -> f64 {
    jd + 32.184 / SECS
}
pub fn tt_jd_to_tai_jd_native(jd: f64) -> f64 {
    jd - 32.184 / SECS
}
pub fn utc_jd_to_tt_jd_native(jd: f64) -> Result<f64, &'static str> {
    Ok(tai_jd_to_tt_jd_native(utc_jd_to_tai_jd_native(jd)?))
}
pub fn tt_jd_to_utc_jd_native(jd: f64) -> Result<f64, &'static str> {
    tai_jd_to_utc_jd_native(tt_jd_to_tai_jd_native(jd))
}
pub fn utc_jd_to_ut1_jd_native(jd: f64, dut1_seconds: f64) -> f64 {
    jd + dut1_seconds / SECS
}
pub fn ut1_jd_to_utc_jd_native(jd: f64, dut1_seconds: f64) -> f64 {
    jd - dut1_seconds / SECS
}
pub fn tt_jd_to_tdb_jd_native(jd: f64) -> f64 {
    jd + tdb_tt_native(jd) / SECS
}
pub fn tdb_jd_to_tt_jd_native(jd: f64) -> f64 {
    let mut t = jd;
    for _ in 0..3 {
        t = jd - tdb_tt_native(t) / SECS
    }
    t
}
pub fn utc_jd_to_tdb_jd_native(jd: f64) -> Result<f64, &'static str> {
    Ok(tt_jd_to_tdb_jd_native(utc_jd_to_tt_jd_native(jd)?))
}
pub fn tdb_jd_to_utc_jd_native(jd: f64) -> Result<f64, &'static str> {
    tt_jd_to_utc_jd_native(tdb_jd_to_tt_jd_native(jd))
}
pub fn tai_jd_to_ut1_jd_native(jd: f64, d: f64) -> Result<f64, &'static str> {
    Ok(utc_jd_to_ut1_jd_native(tai_jd_to_utc_jd_native(jd)?, d))
}
pub fn ut1_jd_to_tai_jd_native(jd: f64, d: f64) -> Result<f64, &'static str> {
    utc_jd_to_tai_jd_native(ut1_jd_to_utc_jd_native(jd, d))
}
pub fn tt_jd_to_ut1_jd_native(jd: f64, d: f64) -> Result<f64, &'static str> {
    Ok(utc_jd_to_ut1_jd_native(tt_jd_to_utc_jd_native(jd)?, d))
}
pub fn ut1_jd_to_tt_jd_native(jd: f64, d: f64) -> Result<f64, &'static str> {
    utc_jd_to_tt_jd_native(ut1_jd_to_utc_jd_native(jd, d))
}
pub fn tai_jd_to_tdb_jd_native(jd: f64) -> Result<f64, &'static str> {
    Ok(tt_jd_to_tdb_jd_native(tai_jd_to_tt_jd_native(jd)))
}
pub fn tdb_jd_to_tai_jd_native(jd: f64) -> f64 {
    tt_jd_to_tai_jd_native(tdb_jd_to_tt_jd_native(jd))
}
pub fn ut1_jd_to_tdb_jd_native(jd: f64, d: f64) -> Result<f64, &'static str> {
    utc_jd_to_tdb_jd_native(ut1_jd_to_utc_jd_native(jd, d))
}
pub fn tdb_jd_to_ut1_jd_native(jd: f64, d: f64) -> Result<f64, &'static str> {
    Ok(utc_jd_to_ut1_jd_native(tdb_jd_to_utc_jd_native(jd)?, d))
}
pub fn jd_to_utc_calendar_fields_native(jd: f64) -> (i32, i32, i32, f64) {
    let (y, m, d, h, mi, s) = jd_to_calendar_native(jd);
    (y, m, d, h as f64 * 3600. + mi as f64 * 60. + s)
}
pub fn day_of_year_native(year: i32, month: i32, day: i32) -> i32 {
    let lengths = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut n = day;
    for i in 0..(month - 1).max(0) as usize {
        if i < 12 {
            n += lengths[i]
        }
    }
    if month > 2 && year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) {
        n += 1
    }
    n
}
