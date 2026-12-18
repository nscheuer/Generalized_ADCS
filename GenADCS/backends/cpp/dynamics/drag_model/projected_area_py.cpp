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
      py::arg("normals_b"), py::arg("areas"), py::arg("drag_coefficients"));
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
      py::arg("normals_b"), py::arg("arms_b"), py::arg("areas"), py::arg("drag_coefficients"));
}
