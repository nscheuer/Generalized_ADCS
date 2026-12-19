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

void bind_magnetic_field_model_wmm_wmm(py::module_ &module) {
  py::class_<env::WMM, env::MagneticFieldModel, std::shared_ptr<env::WMM>>(
      module, "WMM", "NOAA World Magnetic Model WMM2025 with the bundled coefficients.")
      .def(py::init<>(), "Load the bundled WMM2025 coefficients.")
      .def("field", &env::WMM::field, py::arg("position_inertial_m"), py::arg("epoch_jd"),
           "Return the magnetic field in GCRF axes (tesla) at a GCRF position (m) and a Julian "
           "date (UTC). Same as field_inertial_tesla.")
      .def("field_inertial_tesla", &env::WMM::field_inertial_tesla, py::arg("position_inertial_m"),
           py::arg("epoch_jd"),
           "Return the magnetic field in GCRF axes (tesla) at a GCRF position (m) and a Julian "
           "date (UTC).");
}
