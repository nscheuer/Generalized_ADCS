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
        py::arg("fields"));
  py::class_<Sensor>(m, "Sensor")
      .def(py::init<>())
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
      .def_readwrite("saturation_policy", &Sensor::saturation_policy)
      .def_readwrite("saturation_inflation", &Sensor::saturation_inflation)
      .def_readwrite("noise_std", &Sensor::noise_std);
  py::class_<AttitudeMEKF, AttitudeEstimator>(m, "AttitudeMEKF", saturation_help)
      .def(py::init([](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, py::object a,
                       py::iterable record, std::string propagation,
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
           py::arg("saturation_inflation") = std::optional<double>{});
  m.def(
      "predict",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Matrix3d a, double dt) {
        auto s = AttitudeMEKF::predict({q, w, p}, a, dt);
        return py::make_tuple(s.quaternion, s.rate, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("acceleration_psd"), py::arg("dt"));
  m.def(
      "correct",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Vector3d residual,
         Eigen::Matrix<double, 3, 6> h, Eigen::Matrix3d r) {
        auto s = AttitudeMEKF::correct({q, w, p}, residual, h, r).state;
        return py::make_tuple(s.quaternion, s.rate, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("residual"), py::arg("h"),
      py::arg("covariance"));
  m.def(
      "correct_gyro",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Vector3d measured,
         Eigen::Matrix3d mounting, Eigen::Matrix3d r) {
        auto s = AttitudeMEKF::correct_gyro({q, w, p}, measured, mounting, r).state;
        return py::make_tuple(s.quaternion, s.rate, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("measured_rate"), py::arg("mounting"),
      py::arg("covariance"));
  m.def(
      "correct_star_tracker",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, Eigen::Vector4d measured,
         Eigen::Vector4d mounting, Eigen::Matrix3d r) {
        auto s = AttitudeMEKF::correct_star_tracker({q, w, p}, measured, mounting, r).state;
        return py::make_tuple(s.quaternion, s.rate, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("measured_quaternion"),
      py::arg("mounting_quaternion"), py::arg("covariance"));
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
      py::arg("readings"), py::arg("sensor_config"));
  m.def("direction_prediction", &direction_prediction, py::arg("sensor"), py::arg("quaternion"),
        py::arg("clipped") = true, py::arg("fov_gate") = true);
  m.def("direction_attitude_jacobian", &direction_attitude_jacobian, py::arg("sensor"),
        py::arg("quaternion"), py::arg("expected"), py::arg("clipped"), py::arg("full"));
  m.def("direction_bias_jacobian", &direction_bias_jacobian, py::arg("sensor"),
        py::arg("expected"));
  m.def("mekf_tracker_residual", &AttitudeMEKF::tracker_residual, py::arg("quaternion"),
        py::arg("measured"), py::arg("mounting_quaternion"));
  m.def("mekf_tracker_jacobian", &AttitudeMEKF::tracker_jacobian, py::arg("residual"),
        py::arg("mounting_quaternion"));
}
