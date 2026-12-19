#include "attitude_ekf.hpp"
#include "saturation_py.hpp"
#include "skipped_updates_py.hpp"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace omni::hardware::estimator;

void bind_estimator_ekf(py::module_ &m) {
  m.def("sample_ekf", counted_sample(&AttitudeEKF::sample), py::arg("estimator"), py::arg("times"),
        py::arg("truth"), py::arg("readings"), py::arg("sensors"), py::arg("interval"),
        py::arg("fields"));
  py::class_<AttitudeEKF, AttitudeEstimator>(m, "AttitudeEKF", saturation_help)
      .def(py::init([](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, py::object acceleration_psd,
                       std::set<std::string> record, std::string propagation,
                       std::optional<Eigen::Matrix3d> inertia,
                       std::vector<std::string> disturbance_torques,
                       std::optional<Eigen::VectorXd> control_noise,
                       const std::string &saturation_policy,
                       std::optional<double> saturation_inflation) {
             Eigen::Matrix3d psd;
             if (py::isinstance<py::float_>(acceleration_psd) ||
                 py::isinstance<py::int_>(acceleration_psd)) {
               psd = Eigen::Matrix3d::Identity() *
                     acceleration_psd.cast<double>();
             } else {
               psd = acceleration_psd.cast<Eigen::Matrix3d>();
             }
             auto filter =
                 AttitudeEKF(q, w, p, psd, record,
                             PropagationOptions::make(propagation, inertia, disturbance_torques,
                                                      control_noise));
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
           py::arg("saturation_inflation") = std::optional<double>{});
  m.def(
      "ekf_predict",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, Eigen::Matrix3d acceleration_psd,
         double dt) {
        const State state{q, w, p};
        const State result = AttitudeEKF::predict(state, acceleration_psd, dt);
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("acceleration_psd"), py::arg("dt"));
  m.def(
      "ekf_constant_rate_transition",
      [](const Eigen::Vector4d &q, const Eigen::Vector3d &w, double dt) {
        const EKFTransition t = AttitudeEKF::constant_rate_transition(q, w, dt);
        return py::make_tuple(t.quaternion, t.f);
      },
      py::arg("quaternion"), py::arg("rate"), py::arg("dt"));
  m.def(
      "ekf_correct",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, Eigen::Vector3d residual,
         Eigen::Matrix<double, 3, 7> h, Eigen::Matrix3d covariance) {
        const auto result = AttitudeEKF::correct({q, w, p}, residual, h, covariance).state;
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("residual"), py::arg("h"),
      py::arg("covariance"));
  m.def(
      "ekf_correct_gyro",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, Eigen::Vector3d measured_rate,
         Eigen::Matrix3d mounting, Eigen::Matrix3d covariance) {
        const auto result =
            AttitudeEKF::correct_gyro({q, w, p}, measured_rate, mounting, covariance).state;
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("measured_rate"), py::arg("mounting"),
      py::arg("covariance"));
  m.def(
      "ekf_correct_star_tracker",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, Eigen::Vector4d measured,
         Eigen::Vector4d mounting, Eigen::Matrix3d covariance) {
        const auto result =
            AttitudeEKF::correct_star_tracker({q, w, p}, measured, mounting, covariance).state;
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("measured_quaternion"),
      py::arg("mounting_quaternion"), py::arg("covariance"));
  m.def(
      "ekf_step",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, Eigen::Matrix3d acceleration_psd,
         double dt, const Eigen::VectorXd &readings, const std::vector<Sensor> &sensors) {
        const CountedSensors counted(sensors);
        const State result =
            AttitudeEKF::step({q, w, p}, acceleration_psd, dt, readings, counted.sensors());
        counted.warn();
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("acceleration_psd"), py::arg("dt"),
      py::arg("readings"), py::arg("sensor_config"));
  m.def("ekf_tracker_residual", &AttitudeEKF::tracker_residual, py::arg("quaternion"),
        py::arg("measured"), py::arg("mounting_quaternion"));
  m.def("ekf_tracker_jacobian", &AttitudeEKF::tracker_jacobian, py::arg("quaternion"),
        py::arg("residual"), py::arg("mounting_quaternion"));
}
