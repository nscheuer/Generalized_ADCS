#include "base.hpp"
#include "saturation_py.hpp"
#include <optional>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>
namespace py = pybind11;
using namespace omni::hardware::estimator;
void bind_estimator_base(py::module_ &m) {
  py::class_<State>(m, "State")
      .def(py::init<Eigen::Vector4d, Eigen::Vector3d, Eigen::MatrixXd>(), py::arg("quaternion"),
           py::arg("rate"), py::arg("covariance"))
      .def_readwrite("quaternion", &State::quaternion)
      .def_readwrite("rate", &State::rate)
      .def_readwrite("covariance", &State::covariance);
  py::class_<AttitudeEstimator>(m, "AttitudeEstimator", saturation_help)
      .def(py::init([](Eigen::Vector4d q, Eigen::Vector3d w, Eigen::MatrixXd p, py::object a,
                       std::set<std::string> record, std::string propagation,
                       std::optional<Eigen::Matrix3d> inertia,
                       std::vector<std::string> disturbance_torques,
                       std::optional<Eigen::VectorXd> control_noise,
                       const std::string &saturation_policy,
                       std::optional<double> saturation_inflation) {
             Eigen::Matrix3d psd;
             if (py::isinstance<py::float_>(a) || py::isinstance<py::int_>(a)) {
               psd = Eigen::Matrix3d::Identity() * a.cast<double>();
             } else {
               psd = a.cast<Eigen::Matrix3d>();
             }
             auto filter =
                 AttitudeEstimator(q, w, p, psd, record,
                                   PropagationOptions::make(propagation, inertia,
                                                            disturbance_torques, control_noise));
             filter.saturation = SaturationSettings(saturation_policy, saturation_inflation);
             return filter;
           }),
           py::arg("quaternion"), py::arg("rate"), py::arg("covariance"),
           py::arg("acceleration_psd"), py::kw_only(), py::arg("record") = std::set<std::string>{},
           py::arg("propagation") = "dynamics",
           py::arg("inertia") = std::optional<Eigen::Matrix3d>{},
           py::arg("disturbance_torques") = std::vector<std::string>{},
           py::arg("control_noise") = std::optional<Eigen::VectorXd>{},
           py::arg("saturation_policy") = "discard",
           py::arg("saturation_inflation") = std::optional<double>{})
      .def_readonly("quaternion", &AttitudeEstimator::quaternion)
      .def_readonly("rate", &AttitudeEstimator::rate)
      .def_readonly("covariance", &AttitudeEstimator::covariance)
      .def_readonly("acceleration_psd", &AttitudeEstimator::acceleration_psd)
      .def_readonly("record", &AttitudeEstimator::record)
      .def_property_readonly("saturation_policy",
                             [](const AttitudeEstimator &self) { return self.saturation.name; })
      .def_property_readonly(
          "saturation_inflation",
          [](const AttitudeEstimator &self) { return self.saturation.inflation; })
      .def_property_readonly(
          "propagation",
          [](const AttitudeEstimator &self) { return self.options.propagation_name(); })
      .def_property_readonly("inertia",
                             [](const AttitudeEstimator &self) { return self.options.inertia; })
      .def_property_readonly("disturbance_torques",
                             [](const AttitudeEstimator &self) {
                               return py::tuple(py::cast(
                                   self.options.disturbance_torques));
                             })
      .def_property_readonly(
          "control_noise", [](const AttitudeEstimator &self) { return self.options.control_noise; })
      .def("prepare", [](const AttitudeEstimator &self) {
        auto s = self.prepare();
        return py::make_tuple(s.quaternion, s.rate, s.covariance,
                              self.acceleration_psd);
      });
}
