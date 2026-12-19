#include "attitude_batched_ukf.hpp"
#include "saturation_py.hpp"
#include "skipped_updates_py.hpp"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace omni::hardware::estimator;

void bind_estimator_batched_ukf(py::module_ &m) {
  m.def("sample_batched_ukf", counted_sample(&AttitudeBatchedUKF::sample), py::arg("estimator"),
        py::arg("times"), py::arg("truth"), py::arg("readings"), py::arg("sensors"),
        py::arg("interval"), py::arg("fields"),
        "Run the batched UKF over a recorded trajectory and return a dict of the requested "
        "diagnostic fields with one row per time. times are elapsed seconds in nondecreasing "
        "order, truth rows start with the true quaternion and body rate, readings rows hold the "
        "flat sensor readings and sensors is the list of Sensor entries. The filter updates at "
        "rows whose time is a multiple of interval (s) and predicts at constant body rate.");
  py::class_<AttitudeBatchedUKF, AttitudeEstimator>(
      m, "AttitudeBatchedUKF",
      (std::string(
           "Multiplicative unscented Kalman filter for attitude and body rate that stacks the "
           "gyroscope, magnetometer, star tracker and coarse Sun sensor readings into one update "
           "and "
           "then applies each fine Sun or fine Earth reading on its own."
           "\n\n") +
       saturation_help)
          .c_str())
      .def(
          py::init([](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, py::object acceleration_psd,
                      double alpha, double beta, double kappa, std::set<std::string> record,
                      std::string propagation, std::optional<Eigen::Matrix3d> inertia,
                      std::vector<std::string> disturbance_torques,
                      std::optional<Eigen::VectorXd> control_noise,
                      const std::string &saturation_policy,
                      std::optional<double> saturation_inflation) {
            Eigen::Matrix3d psd;
            if (py::isinstance<py::float_>(acceleration_psd) ||
                py::isinstance<py::int_>(acceleration_psd)) {
              psd = Eigen::Matrix3d::Identity() * acceleration_psd.cast<double>();
            } else {
              psd = acceleration_psd.cast<Eigen::Matrix3d>();
            }
            auto filter = AttitudeBatchedUKF(
                q, w, p, psd, alpha, beta, kappa, record,
                PropagationOptions::make(propagation, inertia, disturbance_torques, control_noise));
            filter.saturation = SaturationSettings(saturation_policy, saturation_inflation);
            return filter;
          }),
          py::arg("quaternion"), py::arg("rate"), py::arg("covariance"),
          py::arg("acceleration_psd"), py::kw_only(), py::arg("alpha") = 1.0, py::arg("beta") = 2.0,
          py::arg("kappa") = 0.0, py::arg("record") = std::set<std::string>{},
          py::arg("propagation") = "dynamics",
          py::arg("inertia") = std::optional<Eigen::Matrix3d>{},
          py::arg("disturbance_torques") = std::vector<std::string>{},
          py::arg("control_noise") = std::optional<Eigen::VectorXd>{},
          py::arg("saturation_policy") = "discard",
          py::arg("saturation_inflation") = std::optional<double>{},
          (std::string(
               "Create the filter. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) "
               "from GCRF to body axes, rate the body angular velocity in body axes (rad/s), "
               "covariance the 6 x 6 covariance of the body-frame attitude error (rad^2) and the "
               "rate "
               "error ((rad/s)^2), and acceleration_psd the white angular-acceleration spectral "
               "density in rad^2/s^3 (a scalar or a 3 x 3 matrix). alpha, beta and kappa are the "
               "parameters of the scaled unscented transform. record names the diagnostic fields "
               "to "
               "record. propagation, inertia, disturbance_torques and control_noise set the "
               "process "
               "model as in AttitudeEstimator."
               "\n\n") +
           saturation_help)
              .c_str())
      .def_property_readonly_static("COVARIANCE_SIZE",
                                    [](py::object) { return AttitudeBatchedUKF::COVARIANCE_SIZE; })
      .def_readonly("alpha", &AttitudeBatchedUKF::alpha)
      .def_readonly("beta", &AttitudeBatchedUKF::beta)
      .def_readonly("kappa", &AttitudeBatchedUKF::kappa)
      .def_readonly("ukf_params", &AttitudeBatchedUKF::ukf_params);
  m.def(
      "batched_ukf_predict",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Matrix3d acceleration_psd,
         double dt, double alpha, double beta, double kappa) {
        const State result =
            AttitudeBatchedUKF::predict({q, w, p}, acceleration_psd, dt, alpha, beta, kappa);
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("acceleration_psd"), py::arg("dt"),
      py::arg("alpha") = 1.0, py::arg("beta") = 2.0, py::arg("kappa") = 0.0,
      "Propagate a UKF state over dt seconds through its sigma points at constant body rate and "
      "return (q, w, p). q is the scalar-first quaternion from GCRF to body axes, w the body "
      "rate in body axes (rad/s), p the 6 x 6 covariance of the body-frame attitude error "
      "(rad^2) and the rate error, and acceleration_psd the 3 x 3 white angular-acceleration "
      "spectral density in rad^2/s^3. alpha, beta and kappa are the parameters of the scaled "
      "unscented transform.");
  m.def(
      "batched_ukf_step",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Matrix3d acceleration_psd,
         double dt, const Eigen::VectorXd &readings, const std::vector<Sensor> &sensors,
         double alpha, double beta, double kappa) {
        const CountedSensors counted(sensors);
        const State result = AttitudeBatchedUKF::step({q, w, p}, acceleration_psd, dt, readings,
                                                      counted.sensors(), alpha, beta, kappa);
        counted.warn();
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("acceleration_psd"), py::arg("dt"),
      py::arg("readings"), py::arg("sensors"), py::arg("alpha") = 1.0, py::arg("beta") = 2.0,
      py::arg("kappa") = 0.0,
      "Predict a UKF state over dt seconds at constant body rate, apply the valid gyroscope, "
      "magnetometer, star tracker and coarse Sun sensor readings as one stacked update, then "
      "each fine Sun or fine Earth reading on its own, and return (q, w, p). readings is the "
      "flat reading vector and sensors the list of Sensor entries.");
}
