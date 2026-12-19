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
#include <utility>

namespace py = pybind11;
namespace env = omni::environment;

void bind_magnetic_field_model_magnetic_field_model(py::module_ &module) {
  py::class_<env::MagneticFieldModel, std::shared_ptr<env::MagneticFieldModel>>(
      module, "MagneticFieldModel",
      "Base class of the geomagnetic field models. A model returns the magnetic field in GCRF axes "
      "(tesla) at a GCRF position (m) and a Julian date (UTC).")
      .def("field", &env::MagneticFieldModel::field, py::arg("position_inertial_m"),
           py::arg("epoch_jd"),
           "Return the magnetic field in GCRF axes (tesla) at a GCRF position (m) and a Julian "
           "date (UTC). Same as field_inertial_tesla.")
      .def("field_inertial_tesla", &env::MagneticFieldModel::field_inertial_tesla,
           py::arg("position_inertial_m"), py::arg("epoch_jd"),
           "Return the magnetic field in GCRF axes (tesla) at a GCRF position (m) and a Julian "
           "date (UTC).")
      .def("field_and_rate_inertial_tesla", &env::MagneticFieldModel::field_and_rate_inertial_tesla,
           py::arg("position_inertial_m"), py::arg("velocity_inertial_m_s"), py::arg("epoch_jd"),
           "Return the magnetic field in GCRF axes (tesla) and its time derivative (tesla/s) for "
           "a spacecraft at a GCRF position (m) with a GCRF velocity (m/s) at a Julian date "
           "(UTC). The rate combines the field gradient along the Earth-fixed velocity, the Earth "
           "rotation and the secular variation.");
}
