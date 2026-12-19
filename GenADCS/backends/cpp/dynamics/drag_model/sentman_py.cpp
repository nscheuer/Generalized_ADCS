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
      py::arg("molecular_mass_amu"),
      "Check the Sentman gas-surface parameters and return them as a tuple. Raises ValueError "
      "unless all are finite, the gas temperature (K) and the molecular mass (amu) are "
      "positive, the wall temperature (K) is not negative and the accommodation coefficient "
      "lies between 0 and 1.");
  m.def("sentman_speed_ratio", &omni::dynamics::sentman_speed_ratio, py::arg("speed"),
        py::arg("gas_temperature"), py::arg("molecular_mass_amu"),
        "Return the speed ratio S = speed / sqrt(2 k T / m) for a flow speed (m/s), the "
        "free-stream gas temperature T (K) and the mean molecular mass m (amu).");
  m.def("sentman_reemission_ratio", &omni::dynamics::sentman_reemission_ratio, py::arg("speed"),
        py::arg("wall_temperature"), py::arg("accommodation"), py::arg("molecular_mass_amu"),
        "Return the re-emission speed divided by the flow speed. The arguments are the flow speed "
        "(m/s), the wall temperature (K), the energy accommodation coefficient (0 to 1) and the "
        "mean molecular mass (amu). Raises ValueError unless speed is positive and finite.");
  m.def(
      "sentman_drag_coefficients",
      [](const V &v_b, const Eigen::MatrixXd &n, double t_inf, double t_wall, double alpha,
         double m_amu) {
        return omni::dynamics::sentman_coefficients(v_b, n,
                                                    parameters(t_inf, t_wall, alpha, m_amu));
      },
      py::arg("velocity_b"), py::arg("normals_b"), py::arg("gas_temperature"),
      py::arg("wall_temperature"), py::arg("accommodation"), py::arg("molecular_mass_amu"),
      "Return the Sentman drag and lift coefficients of every panel as two arrays of length n, "
      "each referenced to the area of its own panel. velocity_b is the velocity relative to the "
      "atmosphere in body axes (m/s) and normals_b the unit outward panel normals in body axes "
      "with shape (n, 3). Temperatures are in K and the molecular mass in amu.");
  m.def(
      "sentman_face_forces",
      [](const V &v_b, double rho, const Eigen::MatrixXd &n, const Eigen::VectorXd &a, double t_inf,
         double t_wall, double alpha, double m_amu) {
        return omni::dynamics::sentman_face_forces(v_b, rho, n, a,
                                                   parameters(t_inf, t_wall, alpha, m_amu));
      },
      py::arg("velocity_b"), py::arg("density"), py::arg("normals_b"), py::arg("areas"),
      py::arg("gas_temperature"), py::arg("wall_temperature"), py::arg("accommodation"),
      py::arg("molecular_mass_amu"),
      "Return the Sentman force on every panel in body axes (N) with shape (n, 3). velocity_b "
      "is the velocity relative to the atmosphere in body axes (m/s). The density is in kg/m^3, "
      "the panel areas in m^2, the temperatures in K and the molecular mass in amu.");
  m.def(
      "sentman_drag_force",
      [](const V &v, const QuatVector &q, double rho, const Eigen::MatrixXd &n,
         const Eigen::VectorXd &a, double t_inf, double t_wall, double alpha, double m_amu) {
        return omni::dynamics::sentman_drag(v, q, rho, n, a, Eigen::MatrixXd(),
                                            parameters(t_inf, t_wall, alpha, m_amu), false);
      },
      py::arg("velocity_relative_i"), py::arg("q_b_from_i"), py::arg("density"),
      py::arg("normals_b"), py::arg("areas"), py::arg("gas_temperature"),
      py::arg("wall_temperature"), py::arg("accommodation"), py::arg("molecular_mass_amu"),
      "Return the Sentman free-molecular aerodynamic force in inertial coordinates (N). The "
      "arguments are the velocity relative to the atmosphere in inertial coordinates (m/s), the "
      "scalar-first quaternion from inertial to body axes, the atmospheric mass density "
      "(kg/m^3), the unit outward panel normals in body axes with shape (n, 3), the panel areas "
      "(m^2), the gas and wall temperatures (K), the energy accommodation coefficient (0 to 1) "
      "and the mean molecular mass (amu).");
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
      py::arg("wall_temperature"), py::arg("accommodation"), py::arg("molecular_mass_amu"),
      "Return the Sentman free-molecular aerodynamic torque about the center of mass in body "
      "axes (N m). The arguments are those of sentman_drag_force plus arms_b, the panel centers "
      "of pressure relative to the center of mass in body axes (m) with shape (n, 3).");
}
