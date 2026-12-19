#include "zonal.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using omni::dynamics::M;
using omni::dynamics::QuatVector;
using omni::dynamics::V;

void bind_zonal_model_zonal(py::module_ &m) {
  m.def("zonal_gravity_force", &omni::dynamics::zonal, py::arg("position_i"), py::arg("mass"),
        py::arg("epoch_jd"), py::arg("gravitational_parameter"), py::arg("reference_radius"),
        py::arg("zonal_coefficients"));
}
