#include "atmosphere/atmospheric_model.hpp"
#include "environment.hpp"
#include "gravity/j_gravity_model.hpp"
#include "native_models.hpp"
#include "planetary_body/planetary_body.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <array>
#include <string>
#include <typeinfo>
#include <utility>

namespace py = pybind11;
namespace env = omni::environment;

namespace {
// The base model has no density. Raise NotImplementedError, as Python and Rust do.
[[noreturn]] void density_not_implemented() {
  PyErr_SetString(PyExc_NotImplementedError,
                  "AtmosphericModel density is not implemented; select NRLMSISE00");
  throw py::error_already_set();
}
} // namespace

void bind_atmosphere_atmospheric_model(py::module_ &module) {
  py::class_<env::AtmosphericModel, std::shared_ptr<env::AtmosphericModel>>(
      module, "AtmosphericModel", "Base class of the atmospheric density models.")
      .def(
          "density",
          [](const env::AtmosphericModel &self, const Eigen::Vector3d &position_inertial_m,
             double epoch_jd) {
            if (typeid(self) == typeid(env::AtmosphericModel)) {
              density_not_implemented();
            }
            return self.density(position_inertial_m, epoch_jd);
          },
          py::arg("position_inertial_m"), py::arg("epoch_jd"),
          "Raise NotImplementedError: the base model has no density. Use a concrete model such "
          "as NRLMSISE00 or SMADAtmosphere.")
      .def_static(
          "velocity", &env::co_rotating_atmosphere_velocity, py::arg("position_inertial_m"),
          py::arg("epoch_jd"),
          py::arg("angular_velocity_inertial_rad_s") =
              Eigen::Vector3d(0.0, 0.0, omni::frames::kEarthRotationRateRadPerS),
          "Return the velocity of an atmosphere that rotates rigidly with the Earth, in inertial "
          "coordinates (m/s): the cross product of angular_velocity_inertial_rad_s and the "
          "Earth-centered inertial position (m). The default angular velocity is the Earth "
          "rotation rate about the inertial z axis. epoch_jd is not used.");
  module.def(
      "atmospheric_density",
      [](const Eigen::Vector3d &, double) -> double { density_not_implemented(); },
      py::arg("position_inertial_m"), py::arg("epoch_jd"),
      "Raise NotImplementedError: the base atmospheric model has no density. Use a concrete "
      "model such as NRLMSISE00 or SMADAtmosphere.");
  module.def("co_rotating_atmosphere_velocity", &env::co_rotating_atmosphere_velocity,
             py::arg("position_inertial_m"), py::arg("epoch_jd"),
             py::arg("angular_velocity_inertial_rad_s") =
                 Eigen::Vector3d(0.0, 0.0, omni::frames::kEarthRotationRateRadPerS),
             "Return the velocity of an atmosphere that rotates rigidly with the Earth, in "
             "inertial coordinates (m/s): the cross product of angular_velocity_inertial_rad_s "
             "and the Earth-centered inertial position (m). The default angular velocity is the "
             "Earth rotation rate about the inertial z axis. epoch_jd is not used.");
}
