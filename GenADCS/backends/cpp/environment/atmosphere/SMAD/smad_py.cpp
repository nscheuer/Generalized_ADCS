#include "atmosphere/SMAD/smad.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace py = pybind11;
namespace env = omni::environment;

namespace {
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

Eigen::VectorXd to_vector(const Array &values) {
  Eigen::VectorXd result(values.size());
  for (py::ssize_t i = 0; i < values.size(); ++i) {
    result[i] = values.data()[i];
  }
  return result;
}

std::shared_ptr<env::SMADAtmosphere> make_smad(const py::object &altitude,
                                               const py::object &rho) {
  Eigen::VectorXd altitude_km, density;
  py::ssize_t altitude_ndim = 1, rho_ndim = 1;
  if (altitude.is_none()) {
    altitude_km = env::SMADAtmosphere().altitude_range();
  } else {
    const Array values = altitude.cast<Array>();
    altitude_ndim = values.ndim();
    altitude_km = to_vector(values);
  }
  if (rho.is_none()) {
    density = env::SMADAtmosphere().rho_range();
  } else {
    const Array values = rho.cast<Array>();
    rho_ndim = values.ndim();
    density = to_vector(values);
  }
  if (altitude_ndim != 1 || rho_ndim != 1) {
    throw py::value_error("altitude and density samples must be finite, "
                          "positive, and strictly ordered");
  }
  try {
    return std::make_shared<env::SMADAtmosphere>(std::move(altitude_km),
                                                 std::move(density));
  } catch (const std::invalid_argument &error) {
    throw py::value_error(error.what());
  }
}

py::array_t<double> vector_to_array(const Eigen::VectorXd &values) {
  py::array_t<double> result(values.size());
  for (Eigen::Index i = 0; i < values.size(); ++i) {
    result.mutable_data()[i] = values[i];
  }
  return result;
}
} // namespace

void bind_atmosphere_SMAD_smad(py::module_ &module) {
  py::class_<env::SMADAtmosphere, env::AtmosphericModel, std::shared_ptr<env::SMADAtmosphere>>(
      module, "SMADAtmosphere",
      "Tabulated atmosphere from Space Mission Analysis and Design: the density is interpolated "
      "log-linearly in altitude between table nodes and decays exponentially above the last node.")
      .def(py::init(&make_smad), py::arg("altitude_range") = py::none(),
           py::arg("rho_range") = py::none(),
           "Create the model from node altitudes altitude_range (km, strictly increasing) and "
           "node densities rho_range (kg/m^3, positive). Either argument defaults to the SMAD "
           "table.")
      .def(
          "density",
          [](const env::SMADAtmosphere &self, const Array &position,
             const py::object &epoch_jd) -> py::object {
            static_cast<void>(epoch_jd);
            if ((position.ndim() != 1 && position.ndim() != 2) ||
                position.shape(position.ndim() - 1) != 3) {
              throw py::value_error(
                  "position_inertial_m must have shape (3,) or (N, 3)");
            }
            const double *data = position.data();
            if (position.ndim() == 1) {
              return py::float_(self.density(
                  Eigen::Vector3d(data[0], data[1], data[2]), 0.0));
            }
            const py::ssize_t rows = position.shape(0);
            py::array_t<double> result(rows);
            for (py::ssize_t i = 0; i < rows; ++i) {
              result.mutable_data()[i] = self.density(
                  Eigen::Vector3d(data[3 * i], data[3 * i + 1],
                                  data[3 * i + 2]),
                  0.0);
            }
            return result;
          },
          py::arg("position_inertial_m"), py::arg("epoch_jd") = py::none(),
          "Return the density (kg/m^3) at an Earth-centered position (m) of shape (3,), or at "
          "each row of an array of shape (n, 3). The altitude is the distance from the Earth "
          "center minus 6378.1363 km. epoch_jd is not used.")
      .def(
          "interpolate",
          [](const env::SMADAtmosphere &self,
             const Array &altitude_km) -> py::object {
            if (altitude_km.ndim() == 0) {
              return py::float_(self.interpolate(altitude_km.data()[0]));
            }
            py::array_t<double> result(std::vector<py::ssize_t>(
                altitude_km.shape(), altitude_km.shape() + altitude_km.ndim()));
            for (py::ssize_t i = 0; i < altitude_km.size(); ++i) {
              result.mutable_data()[i] =
                  self.interpolate(altitude_km.data()[i]);
            }
            return result;
          },
          py::arg("altitude_km"),
          "Return the density (kg/m^3) at one altitude (km) or at each altitude of an array.")
      .def_property_readonly(
          "altitude_range",
          [](const env::SMADAtmosphere &self) { return vector_to_array(self.altitude_range()); })
      .def_property_readonly(
          "rho_range",
          [](const env::SMADAtmosphere &self) { return vector_to_array(self.rho_range()); })
      .def_property_readonly(
          "log_density",
          [](const env::SMADAtmosphere &self) { return vector_to_array(self.log_density()); })
      .def("__repr__", [](const env::SMADAtmosphere &self) {
        return "SMADAtmosphere(n=" +
               std::to_string(self.altitude_range().size()) + ")";
      });
  module.attr("SMAD_ALTITUDE_KM") =
      vector_to_array(env::SMADAtmosphere().altitude_range());
  module.attr("SMAD_DENSITY_KG_M3") =
      vector_to_array(env::SMADAtmosphere().rho_range());
  module.attr("SMAD_EARTH_RADIUS_KM") = env::smad_earth_radius_km;
}
