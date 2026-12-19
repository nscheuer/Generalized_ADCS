#include "projected_area.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using omni::dynamics::M;
using omni::dynamics::QuatVector;
using omni::dynamics::V;

void bind_srp_model_projected_area(py::module_ &m) {
  m.def(
      "projected_area_srp_force",
      [](const V &p, const V &s, const QuatVector &q, const Eigen::MatrixXd &n,
         const Eigen::VectorXd &a, const Eigen::MatrixXd &optical,
         double light) {
        return omni::dynamics::srp(p, s, q, n, a, optical, Eigen::MatrixXd(),
                                   light, false);
      },
      py::arg("position_i"), py::arg("sun_position_i"), py::arg("q_b_from_i"), py::arg("normals_b"),
      py::arg("areas"), py::arg("optical_coefficients"), py::arg("illumination") = 1.0,
      "Return the solar radiation pressure force in inertial coordinates (N), summed over flat "
      "panels. position_i and sun_position_i are the spacecraft and Sun positions from the same "
      "origin in inertial coordinates (m) and q_b_from_i the scalar-first quaternion from "
      "inertial to body axes. normals_b holds the unit outward panel normals in body axes with "
      "shape (n, 3), areas the panel areas (m^2) and optical_coefficients the (specular, "
      "diffuse, absorptive) fractions of every panel with shape (n, 3). illumination is the lit "
      "fraction of the Sun from 0 (eclipse) to 1. The pressure is 1361 W/m^2 divided by the "
      "speed of light at 1 au and scales with the inverse square of the distance to the Sun.");
  m.def(
      "projected_area_srp_torque",
      [](const V &p, const V &s, const QuatVector &q, const Eigen::MatrixXd &n,
         const Eigen::MatrixXd &arms, const Eigen::VectorXd &a, const Eigen::MatrixXd &optical,
         double light) { return omni::dynamics::srp(p, s, q, n, a, optical, arms, light, true); },
      py::arg("position_i"), py::arg("sun_position_i"), py::arg("q_b_from_i"), py::arg("normals_b"),
      py::arg("arms_b"), py::arg("areas"), py::arg("optical_coefficients"),
      py::arg("illumination") = 1.0,
      "Return the solar radiation pressure torque about the center of mass in body axes (N m), "
      "summed over flat panels. The arguments are those of projected_area_srp_force plus "
      "arms_b, the panel centers of pressure relative to the center of mass in body axes (m) "
      "with shape (n, 3).");
}
