#include "attitude_determination.hpp"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <set>
#include <string>

namespace py = pybind11;
using namespace omni::hardware::estimator;

void bind_estimator_determination(py::module_ &m) {
  m.def("quest", &quest, py::arg("bodies"), py::arg("references"), py::arg("weights"),
        "Return the QUEST attitude from weighted direction pairs as the scalar-first Hamilton "
        "quaternion q with body = R(q) reference. bodies and references are (n, 3) arrays of "
        "directions in body and reference axes (normalized per pair) and weights holds n positive "
        "weights. Raises ValueError when no two pairs are non-parallel in both frames.");
  m.def("triad", &triad, py::arg("b1"), py::arg("b2"), py::arg("r1"), py::arg("r2"),
        "Return the TRIAD rotation matrix A with b = A r from two direction pairs. b1 and b2 are "
        "directions in body axes and r1 and r2 the same directions in reference axes; the first "
        "pair is reproduced exactly. Raises ValueError when either pair is parallel.");

  py::class_<AttitudeQUEST, AttitudeEstimator>(
      m, "AttitudeQUEST",
      "Non-recursive QUEST attitude determination from pairs of body-frame and reference-frame "
      "directions.")
      .def(py::init([](const py::object &weights, std::set<std::string> record) {
             std::optional<Eigen::VectorXd> w;
             if (!weights.is_none()) {
               w = weights.cast<Eigen::VectorXd>();
             }
             return AttitudeQUEST(std::move(w), std::move(record));
           }),
           py::arg("weights") = py::none(), py::kw_only(),
           py::arg("record") = std::set<std::string>{},
           "Create the estimator. weights holds one positive weight per direction pair for "
           "resolve, or one per sensor of the ADCS subsystem in a simulation; None weights all "
           "equally. record names the diagnostic fields to record.")
      .def("resolve", &AttitudeQUEST::resolve, py::arg("bodies"), py::arg("references"),
           "Return the unit scalar-first Hamilton quaternion that maps references onto bodies. "
           "bodies and references are (n, 3) arrays with n of 2 or more; each row is a finite "
           "nonzero direction in body or reference axes and need not have unit length.")
      .def_property_readonly(
          "weights", [](const AttitudeQUEST &self) -> py::object {
            if (!self.weights.has_value()) {
              return py::none();
            }
            return py::cast(*self.weights);
          });

  py::class_<AttitudeREQUEST, AttitudeEstimator>(
      m, "AttitudeREQUEST",
      "Recursive QUEST (REQUEST) attitude determination that keeps the directions of earlier "
      "ticks, turned with the gyroscope rate and faded by rho.")
      .def(py::init([](double rho, const py::object &weights, std::set<std::string> record) {
             std::optional<Eigen::VectorXd> w;
             if (!weights.is_none()) {
               w = weights.cast<Eigen::VectorXd>();
             }
             return AttitudeREQUEST(rho, std::move(w), std::move(record));
           }),
           py::arg("rho") = 1.0, py::arg("weights") = py::none(), py::kw_only(),
           py::arg("record") = std::set<std::string>{},
           "Create the estimator. rho is the fading factor of the memory per update, greater than "
           "0 and at most 1. weights holds one positive weight per sensor of the ADCS subsystem; "
           "None weights all equally. record names the diagnostic fields to record.")
      .def_readonly("rho", &AttitudeREQUEST::rho)
      .def_property_readonly(
          "weights", [](const AttitudeREQUEST &self) -> py::object {
            if (!self.weights.has_value()) {
              return py::none();
            }
            return py::cast(*self.weights);
          });

  py::class_<AttitudeTRIAD, AttitudeEstimator>(
      m, "AttitudeTRIAD",
      "Non-recursive TRIAD attitude determination from two pairs of body-frame and reference-frame "
      "directions.")
      .def(py::init<std::set<std::string>>(), py::kw_only(),
           py::arg("record") = std::set<std::string>{},
           "Create the estimator. record names the diagnostic fields to record.")
      .def("resolve", &AttitudeTRIAD::resolve, py::arg("b1"), py::arg("b2"), py::arg("r1"),
           py::arg("r2"),
           "Return the unit scalar-first Hamilton quaternion that maps references onto bodies. b1 "
           "and b2 are finite nonzero directions in body axes and r1 and r2 the same directions "
           "in reference axes. Raises ValueError when either pair is parallel.");
}
