#include "projected_area.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using omni::dynamics::M;
using omni::dynamics::QuatVector;
using omni::dynamics::V;

void bind_drag_model_projected_area(py::module_ &m) {
  m.def(
      "projected_area_drag_force",
      [](const V &v, const QuatVector &q, double rho, const Eigen::MatrixXd &n,
         const Eigen::VectorXd &a, const Eigen::VectorXd &cd) {
        if (n.rows() != a.size() || cd.size() != a.size()) {
          throw py::value_error("panel arrays must have matching row counts");
        }
        return omni::dynamics::drag(v, q, rho, n, a, cd, Eigen::MatrixXd(), false);
      },
      py::arg("velocity_relative_i"), py::arg("q_b_from_i"), py::arg("density"),
      py::arg("normals_b"), py::arg("areas"), py::arg("drag_coefficients"),
      "Return the aerodynamic drag force in inertial coordinates (N), summed over flat panels. "
      "The arguments are the velocity relative to the atmosphere in inertial coordinates (m/s), "
      "the scalar-first quaternion from inertial to body axes, the atmospheric mass density "
      "(kg/m^3), the unit outward panel normals in body axes with shape (n, 3), the panel areas "
      "(m^2) and the panel drag coefficients.");
  m.def(
      "projected_area_drag_torque",
      [](const V &v, const QuatVector &q, double rho, const Eigen::MatrixXd &n,
         const Eigen::MatrixXd &arms, const Eigen::VectorXd &a, const Eigen::VectorXd &cd) {
        if (n.rows() != a.size() || arms.rows() != a.size() || cd.size() != a.size()) {
          throw py::value_error("panel arrays must have matching row counts");
        }
        return omni::dynamics::drag(v, q, rho, n, a, cd, arms, true);
      },
      py::arg("velocity_relative_i"), py::arg("q_b_from_i"), py::arg("density"),
      py::arg("normals_b"), py::arg("arms_b"), py::arg("areas"), py::arg("drag_coefficients"),
      "Return the aerodynamic drag torque about the center of mass in body axes (N m), summed "
      "over flat panels. The arguments are those of projected_area_drag_force plus arms_b, the "
      "panel centers of pressure relative to the center of mass in body axes (m) with shape (n, "
      "3).");
}
