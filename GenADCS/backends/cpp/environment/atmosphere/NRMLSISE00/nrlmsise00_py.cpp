#include "atmosphere/atmospheric_model.hpp"
#include "environment.hpp"
#include "gravity/j_gravity_model.hpp"
#include "native_models.hpp"
#include "planetary_body/planetary_body.hpp"
#include "nrlmsise00.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace py = pybind11;
namespace env = omni::environment;

namespace {
std::array<double, 7> history_from_python(const py::object &value) {
  std::array<double, 7> result{};
  result.fill(-1.0);
  if (!value.is_none()) {
    const auto sequence = py::cast<py::sequence>(value);
    if (sequence.size() != 7) {
      throw py::value_error("ap_array must contain seven Ap values");
    }
    for (py::ssize_t i = 0; i < 7; ++i) {
      result[static_cast<std::size_t>(i)] = py::cast<double>(sequence[i]);
    }
    // Checked before the mode selection: a NaN first entry would select daily Ap.
    for (const double entry : result) {
      if (!std::isfinite(entry)) {
        throw py::value_error("ap_array must contain finite values");
      }
    }
  }
  return result;
}

} // namespace
void bind_atmosphere_NRMLSISE00_nrlmsise00(py::module_ &module) {
  auto density_geodetic = [](int doy, double sec, double alt, double lat,
                             double lon, double f107, double f107a, double ap,
                             bool effective, py::object history) {
    return env::nrlmsise_density_geodetic(doy, sec, alt, lat, lon, f107, f107a,
                                          ap, effective,
                                          history_from_python(history));
  };
  auto density_inertial = [](const Eigen::Vector3d &p, double jd, double f107,
                             double f107a, double ap, bool effective,
                             py::object history) {
    return env::nrlmsise_density(p, jd, f107, f107a, ap, effective,
                                 history_from_python(history));
  };
  module.def("nrlmsise00_density_geodetic", density_geodetic, py::arg("day_of_year_utc"),
             py::arg("seconds_utc"), py::arg("altitude_km"), py::arg("latitude_deg"),
             py::arg("longitude_deg"), py::arg("f107") = 150.0, py::arg("f107a") = 150.0,
             py::arg("ap") = 4.0, py::arg("effective_density") = true,
             py::arg("ap_array") = py::none(),
             "Return the NRLMSISE-00 mass density (kg/m^3) at a geodetic point and a UTC time. "
             "day_of_year_utc counts from 1 and seconds_utc is the second of that day. "
             "altitude_km is the geodetic altitude in km; latitude_deg and longitude_deg are in "
             "degrees. f107 is the F10.7 flux of the previous day and f107a its centered 81-day "
             "mean (sfu); ap is the daily Ap index. effective_density includes anomalous oxygen "
             "(the drag density). A seven-value ap_array selects the storm-time Ap history.");
  module.def("nrlmsise00_density", density_inertial,
             py::arg("position_inertial_m"), py::arg("epoch_jd"),
             py::arg("f107") = 150.0, py::arg("f107a") = 150.0,
             py::arg("ap") = 4.0, py::arg("effective_density") = true,
             py::arg("ap_array") = py::none(),
             "Return the NRLMSISE-00 mass density (kg/m^3) at a GCRF position (m) and a Julian "
             "date (UTC). f107 is the F10.7 flux of the previous day and f107a its centered "
             "81-day mean (sfu); ap is the daily Ap index. effective_density includes anomalous "
             "oxygen (the drag density). A seven-value ap_array selects the storm-time Ap "
             "history.");
  auto optional_index = [](double value) -> py::object {
    return std::isfinite(value) ? py::object(py::float_(value)) : py::none();
  };
  auto pin = [](const std::optional<double> &value, const char *name) {
    if (value && !std::isfinite(*value)) {
      throw py::value_error(std::string(name) + " must be finite");
    }
    return value ? *value : env::SpaceWeatherIndices::unpinned;
  };
  py::class_<env::Nrlmsise00, env::AtmosphericModel, std::shared_ptr<env::Nrlmsise00>>(
      module, "NRLMSISE00",
      "NRLMSISE-00 atmospheric density model with pinned, recorded or fallback F10.7, F10.7A and "
      "Ap indices.")
      .def(py::init([pin](std::optional<double> f107, std::optional<double> f107a,
                          std::optional<double> ap,
                          std::shared_ptr<env::SpaceWeather> space_weather) {
             env::SpaceWeatherIndices settings;
             settings.record = std::move(space_weather);
             settings.pinned = {pin(f107, "f107"), pin(f107a, "f107a"),
                                pin(ap, "ap")};
             return std::make_shared<env::Nrlmsise00>(std::move(settings));
           }),
           py::kw_only(), py::arg("f107") = py::none(), py::arg("f107a") = py::none(),
           py::arg("ap") = py::none(), py::arg("space_weather") = py::none(),
           "Choose how the solar and geomagnetic indices are found; all arguments are "
           "keyword-only. f107 and f107a (sfu) and ap pin single indices. space_weather is a "
           "SpaceWeather record that supplies the indices of the UTC day. An index that is "
           "neither pinned nor recorded falls back to 150 sfu for F10.7 and F10.7A and to 4 for "
           "Ap.")
      .def_property_readonly("f107",
                             [optional_index](const env::Nrlmsise00 &self) {
                               return optional_index(self.settings().pinned[0]);
                             })
      .def_property_readonly("f107a",
                             [optional_index](const env::Nrlmsise00 &self) {
                               return optional_index(self.settings().pinned[1]);
                             })
      .def_property_readonly("ap",
                             [optional_index](const env::Nrlmsise00 &self) {
                               return optional_index(self.settings().pinned[2]);
                             })
      .def_property_readonly(
          "space_weather",
          [](const env::Nrlmsise00 &self) {
            return std::const_pointer_cast<env::SpaceWeather>(
                self.settings().record);
          })
      .def(
          "indices",
          [](const env::Nrlmsise00 &self, double jd) {
            const auto values = self.indices(jd);
            return py::make_tuple(values.f107, values.f107a, values.ap);
          },
          py::arg("epoch_jd"),
          "Return the F10.7, F10.7A and daily Ap values (f107, f107a, ap) that the model uses at "
          "a Julian date (UTC).")
      .def(
          "density",
          [](const env::Nrlmsise00 &self, const Eigen::Vector3d &p, double jd,
             std::optional<double> f107, std::optional<double> f107a,
             std::optional<double> ap, bool effective, py::object history) {
            const auto values = self.indices(jd);
            const auto &pinned = self.settings().pinned;
            if (self.settings().record) {
              // 0.2.2 warned per call; the Python helper owns the messages.
              auto pin = [](const std::optional<double> &given, double own) {
                if (given) {
                  return py::object(py::float_(*given));
                }
                return std::isfinite(own) ? py::object(py::float_(own))
                                          : py::object(py::none());
              };
              py::module_::import("GenADCS.backends.shared.space_weather")
                  .attr("warn_space_weather_use")(
                      py::cast(&self, py::return_value_policy::reference),
                      jd, jd,
                      py::make_tuple(pin(f107, pinned[0]),
                                     pin(f107a, pinned[1]),
                                     pin(ap, pinned[2])));
            }
            return env::nrlmsise_density(
                p, jd, f107.value_or(values.f107),
                f107a.value_or(values.f107a), ap.value_or(values.ap),
                effective, history_from_python(history));
          },
          py::arg("position_inertial_m"), py::arg("epoch_jd"), py::arg("f107") = py::none(),
          py::arg("f107a") = py::none(), py::arg("ap") = py::none(),
          py::arg("effective_density") = true, py::arg("ap_array") = py::none(),
          "Return the NRLMSISE-00 mass density (kg/m^3) at a GCRF position (m) and a Julian date "
          "(UTC) with the indices of this model. f107, f107a or ap given here replace the model "
          "value for this call only. effective_density includes anomalous oxygen (the drag "
          "density) and a seven-value ap_array selects the storm-time Ap history. With a "
          "space-weather record the call can warn about indices that are outside the record or "
          "estimated.")
      .def_static("density_geodetic", density_geodetic,
                  "Density at a geodetic point with explicit indices "
                  "(default 150/150/4); ignores the model's settings.",
                  py::arg("day_of_year_utc"), py::arg("seconds_utc"),
                  py::arg("altitude_km"), py::arg("latitude_deg"),
                  py::arg("longitude_deg"), py::arg("f107") = 150.0,
                  py::arg("f107a") = 150.0, py::arg("ap") = 4.0,
                  py::arg("effective_density") = true,
                  py::arg("ap_array") = py::none());
  // Used for indices that are neither pinned nor recorded (0.2.2 names).
  py::object model = module.attr("NRLMSISE00");
  model.attr("FALLBACK_F107") = 150.0;
  model.attr("FALLBACK_F107A") = 150.0;
  model.attr("FALLBACK_AP") = 4.0;
  module.attr("NRMLSISE") = module.attr("NRLMSISE00");
}
