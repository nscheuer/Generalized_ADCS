#include "conversions.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace timeconv = omni::time;

void bind_time_conversions(py::module_ &module) {
  module.def("calendar_to_jd", &timeconv::calendar_to_jd, py::arg("year"), py::arg("month"),
             py::arg("day"), py::arg("hour") = 0, py::arg("minute") = 0, py::arg("second") = 0.0,
             "Convert a proleptic Gregorian calendar date and time of day to a Julian date in the "
             "same time scale.");
  module.def("jd_to_calendar", &timeconv::jd_to_calendar, py::arg("jd"),
             "Convert a Julian date to (year, month, day, hour, minute, second) in the same time "
             "scale.");
  module.def("utc_jd_to_tai_jd", &timeconv::utc_jd_to_tai_jd, py::arg("utc_jd"),
             "Convert a Julian date from UTC to TAI with the bundled leap-second table. Raises "
             "ValueError before 1972-01-01.");
  module.def("tai_jd_to_utc_jd", &timeconv::tai_jd_to_utc_jd, py::arg("tai_jd"),
             "Convert a Julian date from TAI to UTC with the bundled leap-second table.");
  module.def("tai_jd_to_tt_jd", &timeconv::tai_jd_to_tt_jd, py::arg("tai_jd"),
             "Convert a Julian date from TAI to TT, which is TAI + 32.184 s.");
  module.def("tt_jd_to_tai_jd", &timeconv::tt_jd_to_tai_jd, py::arg("tt_jd"),
             "Convert a Julian date from TT to TAI, which is TT - 32.184 s.");
  module.def("utc_jd_to_tt_jd", &timeconv::utc_jd_to_tt_jd, py::arg("utc_jd"),
             "Convert a Julian date from UTC to TT with the bundled leap-second table.");
  module.def("tt_jd_to_utc_jd", &timeconv::tt_jd_to_utc_jd, py::arg("tt_jd"),
             "Convert a Julian date from TT to UTC with the bundled leap-second table.");
  module.def("utc_jd_to_ut1_jd", &timeconv::utc_jd_to_ut1_jd, py::arg("utc_jd"),
             py::arg("dut1_seconds"),
             "Convert a Julian date from UTC to UT1. The second argument is DUT1 = UT1 - UTC in "
             "s.");
  module.def("ut1_jd_to_utc_jd", &timeconv::ut1_jd_to_utc_jd, py::arg("ut1_jd"),
             py::arg("dut1_seconds"),
             "Convert a Julian date from UT1 to UTC. The second argument is DUT1 = UT1 - UTC in "
             "s.");
  module.def("tdb_jd_to_tt_jd", &timeconv::tdb_jd_to_tt_jd, py::arg("tdb_jd"),
             "Convert a Julian date from TDB to TT by iterating the two-term periodic "
             "approximation of TDB - TT.");
  module.def("utc_jd_to_tdb_jd", &timeconv::utc_jd_to_tdb_jd, py::arg("utc_jd"),
             "Convert a Julian date from UTC to TDB with the bundled leap-second table and the "
             "two-term periodic approximation of TDB - TT.");
  module.def("tdb_jd_to_utc_jd", &timeconv::tdb_jd_to_utc_jd, py::arg("tdb_jd"),
             "Convert a Julian date from TDB to UTC with the bundled leap-second table and the "
             "two-term periodic approximation of TDB - TT.");
  module.def("tai_jd_to_ut1_jd", &timeconv::tai_jd_to_ut1_jd, py::arg("tai_jd"),
             py::arg("dut1_seconds"),
             "Convert a Julian date from TAI to UT1. The second argument is DUT1 = UT1 - UTC in "
             "s.");
  module.def("ut1_jd_to_tai_jd", &timeconv::ut1_jd_to_tai_jd, py::arg("ut1_jd"),
             py::arg("dut1_seconds"),
             "Convert a Julian date from UT1 to TAI. The second argument is DUT1 = UT1 - UTC in "
             "s.");
  module.def("tt_jd_to_ut1_jd", &timeconv::tt_jd_to_ut1_jd, py::arg("tt_jd"),
             py::arg("dut1_seconds"),
             "Convert a Julian date from TT to UT1. The second argument is DUT1 = UT1 - UTC in s.");
  module.def("ut1_jd_to_tt_jd", &timeconv::ut1_jd_to_tt_jd, py::arg("ut1_jd"),
             py::arg("dut1_seconds"),
             "Convert a Julian date from UT1 to TT. The second argument is DUT1 = UT1 - UTC in s.");
  module.def("tt_jd_to_tdb_jd", &timeconv::tt_jd_to_tdb_jd, py::arg("tt_jd"),
             "Convert a Julian date from TT to TDB with a two-term periodic approximation of TDB "
             "- TT.");
  module.def("tai_jd_to_tdb_jd", &timeconv::tai_jd_to_tdb_jd, py::arg("tai_jd"),
             "Convert a Julian date from TAI to TDB with the two-term periodic approximation of "
             "TDB - TT.");
  module.def("tdb_jd_to_tai_jd", &timeconv::tdb_jd_to_tai_jd, py::arg("tdb_jd"),
             "Convert a Julian date from TDB to TAI with the two-term periodic approximation of "
             "TDB - TT.");
  module.def("ut1_jd_to_tdb_jd", &timeconv::ut1_jd_to_tdb_jd, py::arg("ut1_jd"),
             py::arg("dut1_seconds"),
             "Convert a Julian date from UT1 to TDB. The second argument is DUT1 = UT1 - UTC in "
             "s.");
  module.def("tdb_jd_to_ut1_jd", &timeconv::tdb_jd_to_ut1_jd, py::arg("tdb_jd"),
             py::arg("dut1_seconds"),
             "Convert a Julian date from TDB to UT1. The second argument is DUT1 = UT1 - UTC in "
             "s.");
  module.def("jd_to_utc_calendar_fields", &timeconv::jd_to_utc_calendar_fields, py::arg("jd"),
             "Convert a Julian date to (year, month, day, seconds since midnight).");
  module.def("day_of_year", &timeconv::day_of_year, py::arg("year"), py::arg("month"),
             py::arg("day"),
             "Return the day number within the year of a Gregorian date, with 1 January as day 1. "
             "Raises ValueError for a date that does not exist.");
}
