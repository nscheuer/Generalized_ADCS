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
  m.def("quest", &quest, py::arg("bodies"), py::arg("references"),
        py::arg("weights"));
  m.def("triad", &triad, py::arg("b1"), py::arg("b2"), py::arg("r1"),
        py::arg("r2"));

  py::class_<AttitudeQUEST, AttitudeEstimator>(m, "AttitudeQUEST")
      .def(py::init([](const py::object &weights, std::set<std::string> record) {
             std::optional<Eigen::VectorXd> w;
             if (!weights.is_none()) {
               w = weights.cast<Eigen::VectorXd>();
             }
             return AttitudeQUEST(std::move(w), std::move(record));
           }),
           py::arg("weights") = py::none(), py::kw_only(),
           py::arg("record") = std::set<std::string>{})
      .def("resolve", &AttitudeQUEST::resolve, py::arg("bodies"),
           py::arg("references"))
      .def_property_readonly(
          "weights", [](const AttitudeQUEST &self) -> py::object {
            if (!self.weights.has_value()) {
              return py::none();
            }
            return py::cast(*self.weights);
          });

  py::class_<AttitudeREQUEST, AttitudeEstimator>(m, "AttitudeREQUEST")
      .def(py::init([](double rho, const py::object &weights,
                       std::set<std::string> record) {
             std::optional<Eigen::VectorXd> w;
             if (!weights.is_none()) {
               w = weights.cast<Eigen::VectorXd>();
             }
             return AttitudeREQUEST(rho, std::move(w), std::move(record));
           }),
           py::arg("rho") = 1.0, py::arg("weights") = py::none(),
           py::kw_only(), py::arg("record") = std::set<std::string>{})
      .def_readonly("rho", &AttitudeREQUEST::rho)
      .def_property_readonly(
          "weights", [](const AttitudeREQUEST &self) -> py::object {
            if (!self.weights.has_value()) {
              return py::none();
            }
            return py::cast(*self.weights);
          });

  py::class_<AttitudeTRIAD, AttitudeEstimator>(m, "AttitudeTRIAD")
      .def(py::init<std::set<std::string>>(), py::kw_only(),
           py::arg("record") = std::set<std::string>{})
      .def("resolve", &AttitudeTRIAD::resolve, py::arg("b1"), py::arg("b2"),
           py::arg("r1"), py::arg("r2"));
}
