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
      module, "WMM")
      .def(py::init<>())
      .def("field", &env::WMM::field, py::arg("position_inertial_m"), py::arg("epoch_jd"))
      .def("field_inertial_tesla", &env::WMM::field_inertial_tesla, py::arg("position_inertial_m"),
           py::arg("epoch_jd"));
}
