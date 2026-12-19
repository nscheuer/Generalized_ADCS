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

void bind_gravity_j3(py::module_ &module) {
  py::class_<env::J3, env::JGravityModel, std::shared_ptr<env::J3>>(
      module, "J3", "Earth gravity model with the central term and the J3 zonal harmonic.")
      .def(py::init<>(), "Create the model with the EGM2008 J3 coefficient.");
  module.attr("J3").attr("degree") = 3;
}
