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
        py::arg("fields"),
        "Run the EKF over a recorded trajectory and return a dict of the requested diagnostic "
        "fields with one row per time. times are elapsed seconds in nondecreasing order, truth "
        "rows start with the true quaternion and body rate, readings rows hold the flat sensor "
        "readings and sensors is the list of Sensor entries. The filter updates at rows whose "
        "time is a multiple of interval (s) and predicts at constant body rate.");
  py::class_<AttitudeEKF, AttitudeEstimator>(
      m, "AttitudeEKF",
      (std::string("Extended Kalman filter on the full state of quaternion (scalar first) and body "
                   "rate, with a "
                   "7 x 7 covariance."
                   "\n\n") +
       saturation_help)
          .c_str())
      .def(
          py::init([](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, py::object acceleration_psd,
                      std::set<std::string> record, std::string propagation,
                      std::optional<Eigen::Matrix3d> inertia,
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
            auto filter = AttitudeEKF(
                q, w, p, psd, record,
                PropagationOptions::make(propagation, inertia, disturbance_torques, control_noise));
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
               "Create the filter. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) "
               "from GCRF to body axes, rate the body angular velocity in body axes (rad/s), "
               "covariance the 7 x 7 covariance of the quaternion components and the rate, and "
               "acceleration_psd the white angular-acceleration spectral density in rad^2/s^3 (a "
               "scalar or a 3 x 3 matrix). record names the diagnostic fields to record. "
               "propagation, "
               "inertia, disturbance_torques and control_noise set the process model as in "
               "AttitudeEstimator."
               "\n\n") +
           saturation_help)
              .c_str());
  m.def(
      "ekf_predict",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, Eigen::Matrix3d acceleration_psd,
         double dt) {
        const State state{q, w, p};
        const State result = AttitudeEKF::predict(state, acceleration_psd, dt);
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("acceleration_psd"), py::arg("dt"),
      "Propagate an EKF state over dt seconds at constant body rate and return (q, w, p). q is "
      "the scalar-first quaternion from GCRF to body axes, w the body rate in body axes "
      "(rad/s), p the 7 x 7 covariance of the quaternion components and the rate, and "
      "acceleration_psd the 3 x 3 white angular-acceleration spectral density in rad^2/s^3.");
  m.def(
      "ekf_constant_rate_transition",
      [](const Eigen::Vector4d &q, const Eigen::Vector3d &w, double dt) {
        const EKFTransition t = AttitudeEKF::constant_rate_transition(q, w, dt);
        return py::make_tuple(t.quaternion, t.f);
      },
      "Mean and exact 7 x 7 transition of the constant-rate EKF prediction over dt seconds: the "
      "propagated scalar-first quaternion (GCRF to body) and the derivative of the propagated "
      "(quaternion, rate) with respect to the prior ones, for body rate in rad/s.",
      py::arg("quaternion"), py::arg("rate"), py::arg("dt"));
  m.def(
      "ekf_correct",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, Eigen::Vector3d residual,
         Eigen::Matrix<double, 3, 7> h, Eigen::Matrix3d covariance) {
        const auto result = AttitudeEKF::correct({q, w, p}, residual, h, covariance).state;
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("residual"), py::arg("h"),
      py::arg("covariance"),
      "Apply one Kalman correction to an EKF state and return (q, w, p). residual is the "
      "3-vector measurement residual, h its 3 x 7 Jacobian with respect to the quaternion and "
      "the rate and covariance the 3 x 3 measurement noise covariance. The update uses the "
      "Joseph form and normalizes the quaternion.");
  m.def(
      "ekf_correct_gyro",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, Eigen::Vector3d measured_rate,
         Eigen::Matrix3d mounting, Eigen::Matrix3d covariance) {
        const auto result =
            AttitudeEKF::correct_gyro({q, w, p}, measured_rate, mounting, covariance).state;
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("measured_rate"), py::arg("mounting"),
      py::arg("covariance"),
      "Correct an EKF state with a gyroscope reading and return (q, w, p). measured_rate is the "
      "rate in sensor axes (rad/s), mounting the 3 x 3 rotation matrix from body to sensor axes "
      "and covariance the 3 x 3 rate noise covariance in sensor axes.");
  m.def(
      "ekf_correct_star_tracker",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix7 p, Eigen::Vector4d measured,
         Eigen::Vector4d mounting, Eigen::Matrix3d covariance) {
        const auto result =
            AttitudeEKF::correct_star_tracker({q, w, p}, measured, mounting, covariance).state;
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("measured_quaternion"),
      py::arg("mounting_quaternion"), py::arg("covariance"),
      "Correct an EKF state with a star tracker reading and return (q, w, p). "
      "measured_quaternion is the scalar-first quaternion from GCRF to sensor axes, "
      "mounting_quaternion the scalar-first quaternion from body to sensor axes and covariance "
      "the 3 x 3 rotation-vector noise covariance in sensor axes (rad^2).");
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
      py::arg("readings"), py::arg("sensor_config"),
      "Predict an EKF state over dt seconds at constant body rate, then apply each valid "
      "reading in sensor order, and return (q, w, p). readings is the flat reading vector and "
      "sensor_config the list of Sensor entries. A non-finite reading is skipped; a finite "
      "reading that cannot be used raises a warning.");
  m.def("ekf_tracker_residual", &AttitudeEKF::tracker_residual, py::arg("quaternion"),
        py::arg("measured"), py::arg("mounting_quaternion"),
        "Return the EKF star-tracker residual Log(z conj(M q)) as a rotation vector in sensor "
        "axes (rad). quaternion is the scalar-first Hamilton quaternion q from GCRF to body axes, "
        "measured the tracker reading z, taken in the hemisphere of M q, and mounting_quaternion "
        "the scalar-first quaternion M from body to sensor axes (normalized here).");
  m.def("ekf_tracker_jacobian", &AttitudeEKF::tracker_jacobian, py::arg("quaternion"),
        py::arg("residual"), py::arg("mounting_quaternion"),
        "Return the 3 x 4 matrix H = -d residual / d q of ekf_tracker_residual with respect to "
        "the four raw quaternion components, through the normalization. residual is "
        "ekf_tracker_residual at quaternion.");
}
