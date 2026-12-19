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
        py::arg("zonal_coefficients"),
        "Return the central plus zonal (J2 to J6) gravity force in inertial coordinates (N). "
        "position_i is the inertial position from the center of the body (m), mass is in kg, "
        "gravitational_parameter in m^3/s^2 and reference_radius in m. zonal_coefficients holds "
        "the five values J2, J3, J4, J5, J6. epoch_jd is not used.");
}
