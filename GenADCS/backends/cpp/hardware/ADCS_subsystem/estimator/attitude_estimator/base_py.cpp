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
  py::class_<State>(m, "State",
                    "Attitude filter state: quaternion, body rate and error covariance.")
      .def(py::init<Eigen::Vector4d, Eigen::Vector3d, Eigen::MatrixXd>(), py::arg("quaternion"),
           py::arg("rate"), py::arg("covariance"),
           "Create a state. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) from "
           "GCRF to body axes, rate the body angular velocity relative to GCRF, in body axes "
           "(rad/s), and covariance the error covariance of the filter that uses the state.")
      .def_readwrite("quaternion", &State::quaternion)
      .def_readwrite("rate", &State::rate)
      .def_readwrite("covariance", &State::covariance);
  py::class_<AttitudeEstimator>(
      m, "AttitudeEstimator",
      (std::string("Validated initial estimate and propagation options shared by the "
                   "attitude estimators."
                   "\n\n") +
       saturation_help)
          .c_str())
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
           py::arg("saturation_inflation") = std::optional<double>{},
           (std::string(
                "Create the shared configuration. quaternion is the scalar-first Hamilton "
                "quaternion "
                "(w, x, y, z) from GCRF to body axes (normalized on input), rate the body angular "
                "velocity relative to GCRF, in body axes (rad/s), covariance the initial error "
                "covariance (symmetric, positive semidefinite) and acceleration_psd the white "
                "angular-acceleration spectral density in rad^2/s^3 (a scalar or a 3 x 3 matrix). "
                "propagation is dynamics (rigid-body model) or constant_rate. inertia is the "
                "estimator "
                "inertia in kg m^2 including the wheel rotors (None uses the simulated "
                "satellite's), "
                "disturbance_torques names the modelled disturbance torques and control_noise is "
                "the "
                "one-sigma command noise per actuator, wheels in N m then magnetorquers in A m^2. "
                "record names the diagnostic fields to record."
                "\n\n") +
            saturation_help)
               .c_str())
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
                               return py::tuple(py::cast(self.options.disturbance_torques));
                             })
      .def_property_readonly(
          "control_noise", [](const AttitudeEstimator &self) { return self.options.control_noise; })
      .def(
          "prepare",
          [](const AttitudeEstimator &self) {
            auto s = self.prepare();
            return py::make_tuple(s.quaternion, s.rate, s.covariance, self.acceleration_psd);
          },
          "Return (quaternion, rate, covariance, acceleration_psd) of the configured initial "
          "estimate as independent arrays for one simulation run.");
}
