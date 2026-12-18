/// Convert a proleptic Gregorian calendar date and time of day to a Julian date in the same time
/// scale.
#[pyfunction]
#[pyo3(signature=(year,month,day,hour=0,minute=0,second=0.0))]
fn calendar_to_jd(year: i32, month: i32, day: i32, hour: i32, minute: i32, second: f64) -> f64{
    calendar_to_jd_native(year, month, day, hour, minute, second)
}

/// Convert a Julian date to (year, month, day, hour, minute, second) in the same time scale.
#[pyfunction]
fn jd_to_calendar(jd: f64) -> (i32, i32, i32, i32, i32, f64){
    jd_to_calendar_native(jd)
}

/// Convert a Julian date from UTC to TAI with the bundled leap-second table. Raises ValueError
/// before 1972-01-01.
#[pyfunction]
fn utc_jd_to_tai_jd(utc_jd: f64) -> PyResult<f64> {
    utc_jd_to_tai_jd_native(utc_jd).map_err(PyValueError::new_err)
}

/// Convert a Julian date from TAI to UTC with the bundled leap-second table.
#[pyfunction]
fn tai_jd_to_utc_jd(tai_jd: f64) -> PyResult<f64> {
    tai_jd_to_utc_jd_native(tai_jd).map_err(PyValueError::new_err)
}

/// Convert a Julian date from TAI to TT, which is TAI + 32.184 s.
#[pyfunction]
fn tai_jd_to_tt_jd(tai_jd: f64) -> f64 {
    tai_jd_to_tt_jd_native(tai_jd)
}

/// Convert a Julian date from TT to TAI, which is TT - 32.184 s.
#[pyfunction]
fn tt_jd_to_tai_jd(tt_jd: f64) -> f64 {
    tt_jd_to_tai_jd_native(tt_jd)
}

/// Convert a Julian date from UTC to TT with the bundled leap-second table.
#[pyfunction]
fn utc_jd_to_tt_jd(utc_jd: f64) -> PyResult<f64> {
    utc_jd_to_tt_jd_native(utc_jd).map_err(PyValueError::new_err)
}

/// Convert a Julian date from TT to UTC with the bundled leap-second table.
#[pyfunction]
fn tt_jd_to_utc_jd(tt_jd: f64) -> PyResult<f64> {
    tt_jd_to_utc_jd_native(tt_jd).map_err(PyValueError::new_err)
}

/// Convert a Julian date from UTC to UT1. The second argument is DUT1 = UT1 - UTC in s.
#[pyfunction]
fn utc_jd_to_ut1_jd(utc_jd: f64, dut1_seconds: f64) -> f64 {
    utc_jd_to_ut1_jd_native(utc_jd, dut1_seconds)
}

/// Convert a Julian date from UT1 to UTC. The second argument is DUT1 = UT1 - UTC in s.
#[pyfunction]
fn ut1_jd_to_utc_jd(ut1_jd: f64, dut1_seconds: f64) -> f64 {
    ut1_jd_to_utc_jd_native(ut1_jd, dut1_seconds)
}

/// Convert a Julian date from TT to TDB with a two-term periodic approximation of TDB - TT.
#[pyfunction]
fn tt_jd_to_tdb_jd(tt_jd: f64) -> f64 {
    tt_jd_to_tdb_jd_native(tt_jd)
}

/// Convert a Julian date from TDB to TT by iterating the two-term periodic approximation of TDB -
/// TT.
#[pyfunction]
fn tdb_jd_to_tt_jd(tdb_jd: f64) -> f64 {
    tdb_jd_to_tt_jd_native(tdb_jd)
}

/// Convert a Julian date from UTC to TDB with the bundled leap-second table and the two-term
/// periodic approximation of TDB - TT.
#[pyfunction]
fn utc_jd_to_tdb_jd(utc_jd: f64) -> PyResult<f64> {
    utc_jd_to_tdb_jd_native(utc_jd).map_err(PyValueError::new_err)
}

/// Convert a Julian date from TDB to UTC with the bundled leap-second table and the two-term
/// periodic approximation of TDB - TT.
#[pyfunction]
fn tdb_jd_to_utc_jd(tdb_jd: f64) -> PyResult<f64> {
    tdb_jd_to_utc_jd_native(tdb_jd).map_err(PyValueError::new_err)
}

/// Convert a Julian date from TAI to UT1. The second argument is DUT1 = UT1 - UTC in s.
#[pyfunction]
fn tai_jd_to_ut1_jd(tai_jd: f64, dut1_seconds: f64) -> PyResult<f64> {
    tai_jd_to_ut1_jd_native(tai_jd, dut1_seconds).map_err(PyValueError::new_err)
}

/// Convert a Julian date from UT1 to TAI. The second argument is DUT1 = UT1 - UTC in s.
#[pyfunction]
fn ut1_jd_to_tai_jd(ut1_jd: f64, dut1_seconds: f64) -> PyResult<f64> {
    ut1_jd_to_tai_jd_native(ut1_jd, dut1_seconds).map_err(PyValueError::new_err)
}

/// Convert a Julian date from TT to UT1. The second argument is DUT1 = UT1 - UTC in s.
#[pyfunction]
fn tt_jd_to_ut1_jd(tt_jd: f64, dut1_seconds: f64) -> PyResult<f64> {
    tt_jd_to_ut1_jd_native(tt_jd, dut1_seconds).map_err(PyValueError::new_err)
}

/// Convert a Julian date from UT1 to TT. The second argument is DUT1 = UT1 - UTC in s.
#[pyfunction]
fn ut1_jd_to_tt_jd(ut1_jd: f64, dut1_seconds: f64) -> PyResult<f64> {
    ut1_jd_to_tt_jd_native(ut1_jd, dut1_seconds).map_err(PyValueError::new_err)
}

/// Convert a Julian date from TAI to TDB with the two-term periodic approximation of TDB - TT.
#[pyfunction]
fn tai_jd_to_tdb_jd(tai_jd: f64) -> PyResult<f64> {
    tai_jd_to_tdb_jd_native(tai_jd).map_err(PyValueError::new_err)
}

/// Convert a Julian date from TDB to TAI with the two-term periodic approximation of TDB - TT.
#[pyfunction]
fn tdb_jd_to_tai_jd(tdb_jd: f64) -> f64 {
    tdb_jd_to_tai_jd_native(tdb_jd)
}

/// Convert a Julian date from UT1 to TDB. The second argument is DUT1 = UT1 - UTC in s.
#[pyfunction]
fn ut1_jd_to_tdb_jd(ut1_jd: f64, dut1_seconds: f64) -> PyResult<f64> {
    ut1_jd_to_tdb_jd_native(ut1_jd, dut1_seconds).map_err(PyValueError::new_err)
}

/// Convert a Julian date from TDB to UT1. The second argument is DUT1 = UT1 - UTC in s.
#[pyfunction]
fn tdb_jd_to_ut1_jd(tdb_jd: f64, dut1_seconds: f64) -> PyResult<f64> {
    tdb_jd_to_ut1_jd_native(tdb_jd, dut1_seconds).map_err(PyValueError::new_err)
}

/// Convert a Julian date to (year, month, day, seconds since midnight).
#[pyfunction]
fn jd_to_utc_calendar_fields(jd: f64) -> (i32, i32, i32, f64){
    jd_to_utc_calendar_fields_native(jd)
}

/// Return the day number within the year of a Gregorian date, with 1 January as day 1. Raises
/// ValueError for a date that does not exist.
#[pyfunction]
fn day_of_year(year: i32, month: i32, day: i32) -> i32{
    day_of_year_native(year, month, day)
}

