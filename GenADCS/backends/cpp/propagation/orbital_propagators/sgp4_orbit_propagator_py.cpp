#include "sgp4_orbit_propagator.hpp"
#include "tle.hpp"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <tuple>
#include <utility>

namespace py = pybind11;
using omni::propagation::SGP4OrbitPropagator;

namespace {
char classification_char(const std::string &value) {
  if (value.size() != 1)
    throw py::value_error("classification must be 'U', 'C', or 'S'");
  return value[0];
}
} // namespace

void bind_sgp4_orbit_propagator(py::module_ &m) {
  py::class_<SGP4OrbitPropagator>(m, "SGP4OrbitPropagator",
                                  "Native SGP4 propagator holding an initialised record.")
      .def(py::init([](double dt, const std::string &line1, const std::string &line2) {
             return SGP4OrbitPropagator(dt, omni::propagation::tle_record(line1, line2));
           }),
           py::arg("dt"), py::arg("line1"), py::arg("line2"),
           "Set the SGP4 step dt (s) and parse the two TLE lines.")
      .def_property_readonly("dt", &SGP4OrbitPropagator::dt)
      .def_property_readonly("epoch_jd", [](const SGP4OrbitPropagator &self) {
        return self.record().elements.epoch_jd;
      })
      .def("step", &SGP4OrbitPropagator::step, py::arg("state"),
           py::arg("julian_date"), py::arg("residual_s") = 0.0,
           "Advance the GCRF orbit one step from a UTC Julian date.")
      .def("integrate",
           [](const SGP4OrbitPropagator &self, const Eigen::VectorXd &state,
              double julian_date, double tf, int record_every, double residual_s) {
             return self.integrate(state, julian_date, tf, record_every, {}, residual_s);
           },
           py::arg("state"), py::arg("julian_date"), py::arg("tf"),
           py::arg("record_every") = 1, py::arg("residual_s") = 0.0,
           "Propagate the GCRF orbit for tf seconds from a UTC Julian date.");
  m.def("sgp4_tle_teme",
        [](const std::string &line1, const std::string &line2, double tsince,
           bool verify_checksum) {
          const auto record =
              omni::propagation::tle_record(line1, line2, verify_checksum);
          Eigen::Vector3d r, v;
          const int code = omni::propagation::sgp4_teme(record, tsince, r, v);
          return std::make_tuple(code, r, v);
        },
        py::arg("line1"), py::arg("line2"), py::arg("tsince"),
        py::arg("verify_checksum") = true,
        "Return SGP4 status and TEME position (km) and velocity (km/s) at tsince minutes.");
  m.def("sgp4_tle_gcrf",
        [](const std::string &line1, const std::string &line2, double jd_utc) {
          const auto record = omni::propagation::tle_record(line1, line2);
          Eigen::Vector3d r, v;
          const int code = omni::propagation::sgp4_gcrf(record, jd_utc, r, v);
          return std::make_tuple(code, r, v);
        },
        py::arg("line1"), py::arg("line2"), py::arg("jd_utc"),
        "Return SGP4 status and GCRF position (m) and velocity (m/s) at UTC Julian date jd_utc.");
  m.def("parse_tle",
        [](const std::string &line1, const std::string &line2, bool verify_checksum) {
          const auto t = omni::propagation::parse_tle(line1, line2, verify_checksum);
          py::dict out;
          out["satnum"] = t.satnum;
          out["classification"] = std::string(1, t.classification);
          out["epoch_jd"] = t.elements.epoch_jd;
          out["bstar"] = t.elements.bstar;
          out["ndot"] = t.elements.ndot;
          out["nddot"] = t.elements.nddot;
          out["ecco"] = t.elements.ecco;
          out["argpo"] = t.elements.argpo;
          out["inclo"] = t.elements.inclo;
          out["mo"] = t.elements.mo;
          out["no_kozai"] = t.elements.no_kozai;
          out["nodeo"] = t.elements.nodeo;
          return out;
        },
        py::arg("line1"), py::arg("line2"), py::arg("verify_checksum") = true,
        "Parse two TLE lines into mean elements with a UTC Julian date epoch.");
  m.def("tle_checksum", &omni::propagation::tle_checksum, py::arg("line"),
  "Compute the checksum digit for one TLE line.");
  m.def("tle_bstar_field", &omni::propagation::tle_bstar_field, py::arg("value"),
  "Format a B* drag term (inverse Earth radii) for a TLE.");
  m.def("format_tle",
        [](double epoch_jd, double inclination, double ascending_node,
           double eccentricity, double argument_of_periapsis,
           double mean_anomaly, double mean_motion_rev_per_day, double bstar,
           int satellite_number, const std::string &classification) {
          return omni::propagation::format_tle(
              epoch_jd, inclination, ascending_node, eccentricity,
              argument_of_periapsis, mean_anomaly, mean_motion_rev_per_day,
              bstar, satellite_number, classification_char(classification));
        },
        py::arg("epoch_jd"), py::arg("inclination"), py::arg("ascending_node"),
        py::arg("eccentricity"), py::arg("argument_of_periapsis"),
        py::arg("mean_anomaly"), py::arg("mean_motion_rev_per_day"),
        py::kw_only(), py::arg("bstar") = 0.0,
        py::arg("satellite_number") = 99999, py::arg("classification") = "U",
        "Format a TLE from UTC Julian date, angles (rad) and mean motion (rev/day).");
  m.def("average_bstar", &omni::propagation::average_bstar, py::arg("areas"),
        py::arg("drag_coefficients"), py::arg("mass"),
        "Estimate B* from panel areas (m^2), drag coefficients and spacecraft mass (kg).");
  m.def("fit_tle",
        [](const Eigen::Vector3d &position, const Eigen::Vector3d &velocity,
           double julian_date, double bstar, int fit_iterations, double fit_tol_m,
           double residual_s) {
          const auto fit = omni::propagation::fit_tle(
              position, velocity, julian_date, bstar, fit_iterations, fit_tol_m,
              omni::propagation::kTleEarthMu, residual_s);
          return std::make_tuple(fit.lines, fit.residual_m, fit.passes);
        },
        py::arg("position"), py::arg("velocity"), py::arg("julian_date"),
        py::arg("bstar") = 0.0, py::arg("fit_iterations") = 20,
        py::arg("fit_tol_m") = 20.0, py::arg("residual_s") = 0.0,
        "Fit a TLE to GCRF position (m) and velocity (m/s) at the supplied UTC Julian date.");
}
