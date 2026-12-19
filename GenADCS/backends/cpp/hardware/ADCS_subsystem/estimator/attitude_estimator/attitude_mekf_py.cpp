#include "attitude_mekf.hpp"
#include "direction_correction.hpp"
#include "saturation_py.hpp"
#include "skipped_updates_py.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace omni::hardware::estimator;
void bind_estimator_mekf(py::module_ &m) {
  m.def("sample", counted_sample(&AttitudeMEKF::sample), py::arg("estimator"), py::arg("times"),
        py::arg("truth"), py::arg("readings"), py::arg("sensors"), py::arg("interval"),
        py::arg("fields"),
        "Run the MEKF over a recorded trajectory and return a dict of the requested diagnostic "
        "fields with one row per time. times are elapsed seconds in nondecreasing order, truth "
        "rows start with the true quaternion and body rate, readings rows hold the flat sensor "
        "readings and sensors is the list of Sensor entries. The filter updates at rows whose "
        "time is a multiple of interval (s) and predicts at constant body rate.");
  py::class_<Sensor>(m, "Sensor",
                     "One sensor entry of the attitude filters: type code, mounting, bias, noise "
                     "and reading offset.")
      .def(py::init<>(),
           "Create an entry with code -1 (unset), identity mounting and zero bias and noise; set "
           "the fields before use. code is 0 gyroscope, 1 magnetometer, 2 star tracker, 3 coarse "
           "Sun sensor, 4 fine Sun sensor or 5 fine Earth sensor. orientation and misalignment "
           "are scalar-first quaternions from body to sensor axes, applied in that order. offset "
           "is the index of the first reading of the sensor in the readings vector and reference "
           "the inertial reference vector of a direction sensor.")
      .def_readwrite("code", &Sensor::code)
      .def_readwrite("orientation", &Sensor::orientation)
      .def_readwrite("misalignment", &Sensor::misalignment)
      .def_readwrite("bias", &Sensor::bias)
      .def_readwrite("noise_cholesky", &Sensor::noise_cholesky)
      .def_readwrite("enabled", &Sensor::enabled)
      .def_readwrite("estimate_bias", &Sensor::estimate_bias)
      .def_readwrite("offset", &Sensor::offset)
      .def_readwrite("reference", &Sensor::reference)
      .def_readwrite("normal", &Sensor::normal)
      .def_readwrite("fov", &Sensor::fov)
      .def_readwrite("sensitivity", &Sensor::sensitivity)
      .def_readwrite("saturation", &Sensor::saturation)
      .def_readwrite("noise_std", &Sensor::noise_std);
  py::class_<AttitudeMEKF, AttitudeEstimator>(
      m, "AttitudeMEKF",
      (std::string(
           "Multiplicative extended Kalman filter for attitude and body rate with gyroscope, "
           "magnetometer, Sun sensor, Earth sensor and star tracker corrections."
           "\n\n") +
       saturation_help)
          .c_str())
      .def(
          py::init(
              [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, py::object a, py::iterable record,
                 std::string propagation, std::optional<Eigen::Matrix3d> inertia,
                 std::vector<std::string> disturbance_torques,
                 std::optional<Eigen::VectorXd> control_noise, const std::string &saturation_policy,
                 std::optional<double> saturation_inflation) {
                Eigen::Matrix3d psd;
                if (py::isinstance<py::float_>(a) || py::isinstance<py::int_>(a)) {
                  psd = Eigen::Matrix3d::Identity() * a.cast<double>();
                } else {
                  psd = a.cast<Eigen::Matrix3d>();
                }
                std::set<std::string> fields;
                for (const auto name : record)
                  fields.insert(py::cast<std::string>(name));
                auto filter =
                    AttitudeMEKF(q, w, p, psd, std::move(fields),
                                 PropagationOptions::make(propagation, inertia, disturbance_torques,
                                                          control_noise));
                filter.saturation = SaturationSettings(saturation_policy, saturation_inflation);
                return filter;
              }),
          py::arg("quaternion"), py::arg("rate"), py::arg("covariance"),
          py::arg("acceleration_psd"), py::kw_only(), py::arg("record") = py::tuple(),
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
               "density in rad^2/s^3 (a scalar or a 3 x 3 matrix). record names the diagnostic "
               "fields "
               "to record. propagation, inertia, disturbance_torques and control_noise set the "
               "process model as in AttitudeEstimator."
               "\n\n") +
           saturation_help)
              .c_str());
  m.def(
      "predict",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Matrix3d a, double dt) {
        auto s = AttitudeMEKF::predict({q, w, p}, a, dt);
        return py::make_tuple(s.quaternion, s.rate, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("acceleration_psd"), py::arg("dt"),
      "Propagate a MEKF state over dt seconds at constant body rate and return (q, w, p). q is "
      "the scalar-first quaternion from GCRF to body axes, w the body rate in body axes "
      "(rad/s), p the 6 x 6 covariance of the body-frame attitude error (rad^2) and the rate "
      "error, and acceleration_psd the 3 x 3 white angular-acceleration spectral density in "
      "rad^2/s^3.");
  m.def(
      "correct",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Vector3d residual,
         Eigen::Matrix<double, 3, 6> h, Eigen::Matrix3d r) {
        auto s = AttitudeMEKF::correct({q, w, p}, residual, h, r).state;
        return py::make_tuple(s.quaternion, s.rate, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("residual"), py::arg("h"),
      py::arg("covariance"),
      "Apply one Kalman correction to a MEKF state and return (q, w, p). residual is the "
      "3-vector measurement residual, h its 3 x 6 Jacobian with respect to the attitude and "
      "rate errors and covariance the 3 x 3 measurement noise covariance. The update uses the "
      "Joseph form and resets the attitude error into q.");
  m.def(
      "correct_gyro",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Vector3d measured,
         Eigen::Matrix3d mounting, Eigen::Matrix3d r) {
        auto s = AttitudeMEKF::correct_gyro({q, w, p}, measured, mounting, r).state;
        return py::make_tuple(s.quaternion, s.rate, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("measured_rate"), py::arg("mounting"),
      py::arg("covariance"),
      "Correct a MEKF state with a gyroscope reading and return (q, w, p). measured_rate is the "
      "rate in sensor axes (rad/s), mounting the 3 x 3 rotation matrix from body to sensor axes "
      "and covariance the 3 x 3 rate noise covariance in sensor axes.");
  m.def(
      "correct_star_tracker",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Vector4d measured,
         Eigen::Vector4d mounting, Eigen::Matrix3d r) {
        auto s = AttitudeMEKF::correct_star_tracker({q, w, p}, measured, mounting, r).state;
        return py::make_tuple(s.quaternion, s.rate, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("measured_quaternion"),
      py::arg("mounting_quaternion"), py::arg("covariance"),
      "Correct a MEKF state with a star tracker reading and return (q, w, p). "
      "measured_quaternion is the scalar-first quaternion from GCRF to sensor axes, "
      "mounting_quaternion the scalar-first quaternion from body to sensor axes and covariance "
      "the 3 x 3 rotation-vector noise covariance in sensor axes (rad^2).");
  m.def(
      "step",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Matrix3d a, double dt,
         Eigen::VectorXd readings, std::vector<Sensor> sensors) {
        const CountedSensors counted(std::move(sensors));
        auto s = AttitudeMEKF::step({q, w, p}, a, dt, readings, counted.sensors());
        counted.warn();
        return py::make_tuple(s.quaternion, s.rate, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("acceleration_psd"), py::arg("dt"),
      py::arg("readings"), py::arg("sensor_config"),
      "Predict a MEKF state over dt seconds at constant body rate, then apply each valid "
      "reading in sensor order, and return (q, w, p). readings is the flat reading vector and "
      "sensor_config the list of Sensor entries. A non-finite reading is skipped; a finite "
      "reading that cannot be used raises a warning.");
  m.def("direction_prediction", &direction_prediction, py::arg("sensor"), py::arg("quaternion"),
        py::arg("clipped") = true, py::arg("fov_gate") = true,
        "Return the predicted reading of a magnetometer, coarse Sun sensor or fine Sun or Earth "
        "sensor at the scalar-first attitude quaternion from GCRF to body axes, with the sensor "
        "bias added. With clipped false the coarse Sun sensor value is left before its cosine "
        "cut-off and output clip. With fov_gate true a fine sensor whose target is outside its "
        "field of view gives NaN.");
  m.def("direction_attitude_jacobian", &direction_attitude_jacobian, py::arg("sensor"),
        py::arg("quaternion"), py::arg("expected"), py::arg("clipped"), py::arg("full"),
        "Return the Jacobian of direction_prediction with respect to the left attitude error e at "
        "Exp(e) q, one row per reading and three columns. expected is the prediction at "
        "quaternion; a row that a saturation or clip holds constant is zero. With full true the "
        "columns are the four raw quaternion components, through the normalization.");
  m.def("direction_bias_jacobian", &direction_bias_jacobian, py::arg("sensor"), py::arg("expected"),
        "Return the diagonal of the derivative of the clipped prediction of a direction sensor "
        "with respect to its bias: one per reading inside the limits and zero where a saturation "
        "or clip holds the reading. expected is the clipped prediction with the bias estimate.");
  m.def("mekf_tracker_residual", &AttitudeMEKF::tracker_residual, py::arg("quaternion"),
        py::arg("measured"), py::arg("mounting_quaternion"),
        "Return the MEKF star-tracker residual Log(z conj(M q)) as a rotation vector in sensor "
        "axes (rad). quaternion is the scalar-first Hamilton quaternion q from GCRF to body axes, "
        "measured the tracker reading z and mounting_quaternion the scalar-first quaternion M "
        "from body to sensor axes (normalized here).");
  m.def("mekf_tracker_jacobian", &AttitudeMEKF::tracker_jacobian, py::arg("residual"),
        py::arg("mounting_quaternion"),
        "Return the 3 x 3 matrix H = -d residual / d e of mekf_tracker_residual with respect to "
        "the left attitude error e in Exp(e) q. residual is mekf_tracker_residual at the "
        "same attitude.");
}
