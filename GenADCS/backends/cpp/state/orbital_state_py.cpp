#include "python_conversions.hpp"
using namespace omni::state_bindings;

namespace {
py::object cached_body_position(py::object self, py::object body) {
  const OrbitalState &orbit = self.cast<const OrbitalState &>();
  py::object ephemeris = ephemeris_object(orbit.ephemeris);
  if (!py::hasattr(self, "_cached_python_positions") ||
      self.attr("_cached_python_julian_date").cast<double>() !=
          orbit.julian_date ||
      !py::object(self.attr("_cached_python_ephemeris")).is(ephemeris)) {
    self.attr("_cached_python_positions") = py::dict();
    self.attr("_cached_python_julian_date") = orbit.julian_date;
    self.attr("_cached_python_ephemeris") = ephemeris;
  }
  py::dict cache = self.attr("_cached_python_positions");
  py::str key = py::str(body);
  if (!cache.contains(key)) {
    cache[key] = body_position(self.cast<OrbitalState &>(), body);
  }
  return py::reinterpret_borrow<py::object>(cache[key]);
}
} // namespace
void bind_orbital_state(py::module_ &m) {
  py::class_<OrbitalState>(m, "OrbitalState", py::dynamic_attr())
      .def(py::init([](py::object p, py::object v, double jd, py::object e) {
             return orbital(p, v, jd, e);
           }),
           py::arg("_position"), py::arg("_velocity"), py::arg("julian_date"),
           py::arg("ephemeris") = py::none())
      .def_static(
          "from_cartesian",
          [](py::object p, py::object v, double jd, py::object e) {
            return orbital(p, v, jd, e);
          },
          py::arg("position"), py::arg("velocity"), py::arg("julian_date"),
          py::arg("ephemeris") = py::none())
      .def_static(
          "from_keplerian",
          [](double a, double e, double i, double node, double periapsis,
             double anomaly, double jd, py::object ephemeris) {
            KeplerianElements elements;
            elements << a, e, i, node, periapsis, anomaly;
            return orbital(py::none(), py::none(), jd, ephemeris, elements);
          },
          py::arg("semi_major_axis"), py::arg("eccentricity"),
          py::arg("inclination"), py::arg("ascending_node"),
          py::arg("argument_of_periapsis"), py::arg("true_anomaly"),
          py::arg("julian_date"), py::arg("ephemeris") = py::none())
      .def_property(
          "_position",
          [](const OrbitalState &s) -> py::object {
            return s.position ? py::object(to_array(*s.position)) : py::none();
          },
          [](OrbitalState &s, py::object v) {
            s.position = optional_vector(v, "position");
          })
      .def_property(
          "_velocity",
          [](const OrbitalState &s) -> py::object {
            return s.velocity ? py::object(to_array(*s.velocity)) : py::none();
          },
          [](OrbitalState &s, py::object v) {
            s.velocity = optional_vector(v, "velocity");
          })
      .def_property_readonly("position",
                             [](const OrbitalState &s) {
                               return to_array(s.cartesian_position());
                             })
      .def_property_readonly("velocity",
                             [](const OrbitalState &s) {
                               return to_array(s.cartesian_velocity());
                             })
      .def(
          "to_keplerian",
          [](const OrbitalState &s, double mu) {
            const KeplerianElements e = s.to_keplerian(mu);
            return py::make_tuple(e[0], e[1], e[2], e[3], e[4], e[5]);
          },
          py::kw_only(), py::arg("mu") = kEarthMu)
      .def_readwrite("julian_date", &OrbitalState::julian_date)
      .def_readwrite("_sgp4_epoch", &OrbitalState::sgp4_epoch)
      .def_property(
          "ephemeris",
          [](const OrbitalState &s) { return ephemeris_object(s.ephemeris); },
          [](OrbitalState &s, py::handle value) {
            s.ephemeris = provider(value);
          })
      .def_property(
          "_body_positions",
          [](const OrbitalState &s) {
            py::dict result;
            for (const auto &entry : s.body_positions) {
              result[py::str(entry.first)] = to_array(entry.second);
            }
            return result;
          },
          [](OrbitalState &s, py::dict values) {
            s.body_positions.clear();
            s.body_positions_julian_date = s.julian_date;
            s.body_positions_ephemeris = s.ephemeris;
            for (const auto &entry : values) {
              s.body_positions.emplace(py::cast<std::string>(entry.first),
                                       fixed<3>(entry.second, "body position"));
            }
          })
      .def_property_readonly("_keplerian_elements",
                             [](const OrbitalState &s) -> py::object {
                               return s.keplerian_elements
                                          ? py::cast(*s.keplerian_elements)
                                          : py::none();
                             })
      .def("body_position", &cached_body_position, py::arg("body"))
      .def_property_readonly("sun_position",
                             [](py::object self) {
                               return cached_body_position(self,
                                                           py::str("sun"));
                             })
      .def_property_readonly("earth_position",
                             [](py::object self) {
                               return cached_body_position(self,
                                                           py::str("earth"));
                             })
      .def_property_readonly("moon_position",
                             [](py::object self) {
                               return cached_body_position(self,
                                                           py::str("moon"));
                             })
      .def_static(
          "from_tle",
          [](const std::string &line1, const std::string &line2,
             std::optional<double> jd, py::object ephemeris) {
            const OrbitalState native = OrbitalState::from_tle(line1, line2, jd);
            return orbital(py::cast(*native.position), py::cast(*native.velocity),
                           native.julian_date, ephemeris);
          },
          py::arg("line1"), py::arg("line2"), py::arg("julian_date") = py::none(),
          py::arg("ephemeris") = py::none())
      .def(
          "to_tle",
          [](const OrbitalState &s, int satellite_number,
             const std::string &classification) {
            if (classification.size() != 1)
              throw py::value_error("classification must be 'U', 'C', or 'S'");
            return s.to_tle(satellite_number, classification[0]);
          },
          py::kw_only(), py::arg("satellite_number") = 99999,
          py::arg("classification") = "U")
      .def_static("from_python", &orbital_from_python, py::arg("state"))
      .def("to_python", [](const OrbitalState &s) { return to_python(s); });
}
