#include "space_weather.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace env = omni::environment;

namespace {
py::array_t<double> as_array(const std::vector<double> &values) {
  return py::array_t<double>(static_cast<py::ssize_t>(values.size()),
                             values.data());
}
std::vector<double> as_vector(const py::object &values) {
  auto array =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          values);
  if (!array) {
    throw py::value_error("space-weather indices must be numeric arrays");
  }
  return {array.data(), array.data() + array.size()};
}
std::vector<bool> as_flags(const py::object &values) {
  if (values.is_none()) {
    return {};
  }
  auto array =
      py::array_t<bool, py::array::c_style | py::array::forcecast>::ensure(
          values);
  if (!array) {
    throw py::value_error("estimated must be a boolean array");
  }
  return std::vector<bool>(array.data(), array.data() + array.size());
}
py::array_t<bool> flags_array(const std::vector<bool> &values) {
  py::array_t<bool> out(static_cast<py::ssize_t>(values.size()));
  auto view = out.mutable_unchecked<1>();
  for (std::size_t i = 0; i < values.size(); ++i) {
    view(static_cast<py::ssize_t>(i)) = values[i];
  }
  return out;
}
} // namespace

void bind_atmosphere_space_weather(py::module_ &module) {
  auto make = [](double start_jd, const py::object &f107,
                 const py::object &f107a, const py::object &ap,
                 const py::object &estimated) {
    try {
      return std::make_shared<env::SpaceWeather>(
          start_jd, as_vector(f107), as_vector(f107a), as_vector(ap),
          as_flags(estimated));
    } catch (const std::invalid_argument &error) {
      throw py::value_error(error.what());
    }
  };
  py::class_<env::SpaceWeather, std::shared_ptr<env::SpaceWeather>>(
      module, "SpaceWeather",
      "Daily record of the F10.7, F10.7A and Ap indices used by NRLMSISE00. Row i covers the UTC "
      "day that starts at start_jd + i.")
      .def(py::init(make), py::arg("start_jd"), py::arg("f107"), py::arg("f107a"), py::arg("ap"),
           py::arg("estimated") = py::none(),
           "Create a record from aligned daily arrays. start_jd is the Julian date (UTC) of 00:00 "
           "on the first day. f107 is the F10.7 flux of the previous day for each day (sfu), "
           "f107a the centered 81-day mean F10.7 (sfu) and ap the daily Ap. estimated flags the "
           "days whose F10.7 was interpolated or predicted; None means all were observed.")
      .def_static("from_arrays", make, py::arg("start_jd"), py::arg("f107"), py::arg("f107a"),
                  py::arg("ap"), py::arg("estimated") = py::none(),
                  "Create a record from aligned daily arrays. The arguments are those of the "
                  "constructor.")
      .def_static(
          "from_csv",
          [](const std::filesystem::path &path) {
            try {
              return std::make_shared<env::SpaceWeather>(
                  env::SpaceWeather::from_csv(path));
            } catch (const std::invalid_argument &error) {
              throw py::value_error(error.what());
            } catch (const std::runtime_error &error) {
              throw py::value_error(error.what());
            }
          },
          py::arg("path"),
          "Read a record from a CelesTrak SW-All.csv style file. Raises ValueError for a "
          "file that cannot be read as consecutive daily rows.")
      .def_property_readonly("start_jd", &env::SpaceWeather::start_jd)
      .def_property_readonly("end_jd", &env::SpaceWeather::end_jd)
      .def_property_readonly(
          "f107",
          [](const env::SpaceWeather &self) { return as_array(self.f107()); })
      .def_property_readonly(
          "f107a",
          [](const env::SpaceWeather &self) { return as_array(self.f107a()); })
      .def_property_readonly(
          "ap",
          [](const env::SpaceWeather &self) { return as_array(self.ap()); })
      .def_property_readonly("estimated",
                             [](const env::SpaceWeather &self) {
                               return flags_array(self.estimated());
                             })
      .def("covers", &env::SpaceWeather::covers, py::arg("epoch_jd"),
           "Return whether the record holds the UTC day that contains the Julian date epoch_jd.")
      .def(
          "indices",
          [](const env::SpaceWeather &self, double jd) {
            if (!self.covers(jd)) {
              throw py::value_error(
                  "epoch is outside the space-weather record");
            }
            const auto values = self.indices(jd);
            return py::make_tuple(values.f107, values.f107a, values.ap);
          },
          py::arg("epoch_jd"),
          "Return the recorded values (f107, f107a, ap) of the UTC day that contains the Julian "
          "date epoch_jd. Raises ValueError outside the record.")
      .def("__repr__", [](const env::SpaceWeather &self) {
        const auto start =
            py::repr(py::float_(self.start_jd())).cast<std::string>();
        return "SpaceWeather(start_jd=" + start +
               ", days=" + std::to_string(self.size()) + ")";
      });
}
