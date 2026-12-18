#include "sentman.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using omni::dynamics::QuatVector;
using omni::dynamics::SentmanParameters;
using omni::dynamics::V;

namespace {
SentmanParameters parameters(double t_inf, double t_wall, double alpha,
                             double m_amu) {
  return SentmanParameters{t_inf, t_wall, alpha, m_amu};
}
} // namespace

void bind_drag_model_sentman(py::module_ &m) {
  m.def(
      "validate_sentman_parameters",
      [](double t_inf, double t_wall, double alpha, double m_amu) {
        omni::dynamics::validate_sentman_parameters(parameters(t_inf, t_wall, alpha, m_amu));
        return py::make_tuple(t_inf, t_wall, alpha, m_amu);
      },
      py::arg("gas_temperature"), py::arg("wall_temperature"), py::arg("accommodation"),
      py::arg("molecular_mass_amu"));
  m.def("sentman_speed_ratio", &omni::dynamics::sentman_speed_ratio, py::arg("speed"),
        py::arg("gas_temperature"), py::arg("molecular_mass_amu"));
  m.def("sentman_reemission_ratio", &omni::dynamics::sentman_reemission_ratio, py::arg("speed"),
        py::arg("wall_temperature"), py::arg("accommodation"), py::arg("molecular_mass_amu"));
  m.def(
      "sentman_drag_coefficients",
      [](const V &v_b, const Eigen::MatrixXd &n, double t_inf, double t_wall, double alpha,
         double m_amu) {
        return omni::dynamics::sentman_coefficients(v_b, n,
                                                    parameters(t_inf, t_wall, alpha, m_amu));
      },
      py::arg("velocity_b"), py::arg("normals_b"), py::arg("gas_temperature"),
      py::arg("wall_temperature"), py::arg("accommodation"), py::arg("molecular_mass_amu"));
  m.def(
      "sentman_face_forces",
      [](const V &v_b, double rho, const Eigen::MatrixXd &n, const Eigen::VectorXd &a, double t_inf,
         double t_wall, double alpha, double m_amu) {
        return omni::dynamics::sentman_face_forces(v_b, rho, n, a,
                                                   parameters(t_inf, t_wall, alpha, m_amu));
      },
      py::arg("velocity_b"), py::arg("density"), py::arg("normals_b"), py::arg("areas"),
      py::arg("gas_temperature"), py::arg("wall_temperature"), py::arg("accommodation"),
      py::arg("molecular_mass_amu"));
  m.def(
      "sentman_drag_force",
      [](const V &v, const QuatVector &q, double rho, const Eigen::MatrixXd &n,
         const Eigen::VectorXd &a, double t_inf, double t_wall, double alpha, double m_amu) {
        return omni::dynamics::sentman_drag(v, q, rho, n, a, Eigen::MatrixXd(),
                                            parameters(t_inf, t_wall, alpha, m_amu), false);
      },
      py::arg("velocity_relative_i"), py::arg("q_b_from_i"), py::arg("density"),
      py::arg("normals_b"), py::arg("areas"), py::arg("gas_temperature"),
      py::arg("wall_temperature"), py::arg("accommodation"), py::arg("molecular_mass_amu"));
  m.def(
      "sentman_drag_torque",
      [](const V &v, const QuatVector &q, double rho, const Eigen::MatrixXd &n,
         const Eigen::MatrixXd &arms, const Eigen::VectorXd &a, double t_inf, double t_wall,
         double alpha, double m_amu) {
        return omni::dynamics::sentman_drag(v, q, rho, n, a, arms,
                                            parameters(t_inf, t_wall, alpha, m_amu), true);
      },
      py::arg("velocity_relative_i"), py::arg("q_b_from_i"), py::arg("density"),
      py::arg("normals_b"), py::arg("arms_b"), py::arg("areas"), py::arg("gas_temperature"),
      py::arg("wall_temperature"), py::arg("accommodation"), py::arg("molecular_mass_amu"));
}
