#include "static.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using omni::dynamics::M;
using omni::dynamics::QuatVector;
using omni::dynamics::V;

void bind_residual_dipole_model_static(py::module_ &m) {
  m.def(
      "static_residual_dipole_torque",
      [](const V &dipole, const V &field, const QuatVector &q) {
        return omni::dynamics::residual_dipole(dipole, field, q);
      },
      py::arg("dipole_b"), py::arg("magnetic_field_i"), py::arg("q_b_from_i"),
      "Return the torque of a residual magnetic dipole in body axes (N m): the cross product of "
      "the dipole and the magnetic field. The arguments are the dipole in body axes (A m^2), "
      "the magnetic field in inertial coordinates (tesla) and the scalar-first quaternion from "
      "inertial to body axes.");
}
