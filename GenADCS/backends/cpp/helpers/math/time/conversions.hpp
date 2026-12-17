// Julian dates in the named time scale (UTC, TAI, TT, TDB, UT1).
// See docs/source/CONVENTIONS.md.
#ifndef ADCS_OMNI_HELPERS_TIME_CONVERSIONS_HPP
#define ADCS_OMNI_HELPERS_TIME_CONVERSIONS_HPP

#include <tuple>

namespace omni::time {
/// @brief Convert a proleptic Gregorian calendar date/time to Julian Date.
double calendar_to_jd(int year, int month, int day, int hour = 0,
                      int minute = 0, double second = 0.0);
/// @brief Convert a Julian Date to (year, month, day, hour, minute, second).
std::tuple<int, int, int, int, int, double> jd_to_calendar(double jd);
/// @brief Convert UTC Julian Date to TAI Julian Date.
double utc_jd_to_tai_jd(double utc_jd);
/// @brief Convert TAI Julian Date to UTC Julian Date.
double tai_jd_to_utc_jd(double tai_jd);
/// @brief Convert TAI Julian Date to TT Julian Date.
double tai_jd_to_tt_jd(double tai_jd);
/// @brief Convert TT Julian Date to TAI Julian Date.
double tt_jd_to_tai_jd(double tt_jd);
/// @brief Convert UTC Julian Date to TT Julian Date.
double utc_jd_to_tt_jd(double utc_jd);
/// @brief Convert TT Julian Date to UTC Julian Date.
double tt_jd_to_utc_jd(double tt_jd);
/// @brief Convert UTC Julian Date to UT1 Julian Date given DUT1 = UT1 - UTC (s).
double utc_jd_to_ut1_jd(double utc_jd, double dut1_seconds);
/// @brief Convert UT1 Julian Date to UTC Julian Date given DUT1 = UT1 - UTC (s).
double ut1_jd_to_utc_jd(double ut1_jd, double dut1_seconds);
/// @brief Convert TDB Julian Date to TT Julian Date.
double tdb_jd_to_tt_jd(double tdb_jd);
/// @brief Convert UTC Julian Date to TDB Julian Date.
double utc_jd_to_tdb_jd(double utc_jd);
/// @brief Convert TDB Julian Date to UTC Julian Date.
double tdb_jd_to_utc_jd(double tdb_jd);
/// @brief Convert TAI Julian Date to UT1 Julian Date given DUT1 (s).
double tai_jd_to_ut1_jd(double tai_jd, double dut1_seconds);
/// @brief Convert UT1 Julian Date to TAI Julian Date given DUT1 (s).
double ut1_jd_to_tai_jd(double ut1_jd, double dut1_seconds);
/// @brief Convert TT Julian Date to UT1 Julian Date given DUT1 (s).
double tt_jd_to_ut1_jd(double tt_jd, double dut1_seconds);
/// @brief Convert UT1 Julian Date to TT Julian Date given DUT1 (s).
double ut1_jd_to_tt_jd(double ut1_jd, double dut1_seconds);
/// @brief Convert TT Julian Date to TDB Julian Date.
double tt_jd_to_tdb_jd(double tt_jd);
/// @brief Convert TAI Julian Date to TDB Julian Date.
double tai_jd_to_tdb_jd(double tai_jd);
/// @brief Convert TDB Julian Date to TAI Julian Date.
double tdb_jd_to_tai_jd(double tdb_jd);
/// @brief Convert UT1 Julian Date to TDB Julian Date given DUT1 (s).
double ut1_jd_to_tdb_jd(double ut1_jd, double dut1_seconds);
/// @brief Convert TDB Julian Date to UT1 Julian Date given DUT1 (s).
double tdb_jd_to_ut1_jd(double tdb_jd, double dut1_seconds);
/// @brief Convert a UTC Julian Date to (year, month, day, seconds_of_day).
std::tuple<int, int, int, double> jd_to_utc_calendar_fields(double jd);
/// @brief Compute the 1-based day of year for a Gregorian calendar date.
int day_of_year(int year, int month, int day);
} // namespace omni::time

#endif // ADCS_OMNI_HELPERS_TIME_CONVERSIONS_HPP
