#include "attitude_sequential_ukf.hpp"
#include "saturation_py.hpp"
#include "skipped_updates_py.hpp"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace omni::hardware::estimator;

void bind_estimator_sequential_ukf(py::module_ &m) {
  m.def("sample_ukf", counted_sample(&AttitudeSequentialUKF::sample), py::arg("estimator"),
        py::arg("times"), py::arg("truth"), py::arg("readings"), py::arg("sensors"),
        py::arg("interval"), py::arg("fields"));
  py::class_<AttitudeSequentialUKF, AttitudeEstimator>(m, "AttitudeSequentialUKF", saturation_help)
      .def(
          py::init([](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p, py::object acceleration_psd,
                      double alpha, double beta, double kappa, bool fine_sensor_underweighting,
                      std::set<std::string> record, bool fine_sensor_no_reading_update,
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
            auto filter = AttitudeSequentialUKF(
                q, w, p, psd, alpha, beta, kappa, record, fine_sensor_underweighting,
                fine_sensor_no_reading_update,
                PropagationOptions::make(propagation, inertia, disturbance_torques, control_noise));
            filter.saturation = SaturationSettings(saturation_policy, saturation_inflation);
            return filter;
          }),
          py::arg("quaternion"), py::arg("rate"), py::arg("covariance"),
          py::arg("acceleration_psd"), py::kw_only(), py::arg("alpha") = 1.0, py::arg("beta") = 2.0,
          py::arg("kappa") = 0.0, py::arg("fine_sensor_underweighting") = true,
          py::arg("record") = std::set<std::string>{},
          py::arg("fine_sensor_no_reading_update") = false, py::arg("propagation") = "dynamics",
          py::arg("inertia") = std::optional<Eigen::Matrix3d>{},
          py::arg("disturbance_torques") = std::vector<std::string>{},
          py::arg("control_noise") = std::optional<Eigen::VectorXd>{},
          py::arg("saturation_policy") = "discard",
          py::arg("saturation_inflation") = std::optional<double>{})
      .def_property_readonly_static(
          "COVARIANCE_SIZE", [](py::object) { return AttitudeSequentialUKF::COVARIANCE_SIZE; })
      .def_readonly("alpha", &AttitudeSequentialUKF::alpha)
      .def_readonly("beta", &AttitudeSequentialUKF::beta)
      .def_readonly("kappa", &AttitudeSequentialUKF::kappa)
      .def_readonly("ukf_params", &AttitudeSequentialUKF::ukf_params)
      .def_readonly("fine_sensor_underweighting",
                    &AttitudeSequentialUKF::fine_sensor_underweighting)
      .def_readonly("fine_sensor_no_reading_update",
                    &AttitudeSequentialUKF::fine_sensor_no_reading_update);
  m.def(
      "ukf_predict",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p,
         Eigen::Matrix3d acceleration_psd, double dt, double alpha, double beta,
         double kappa) {
        const State result = AttitudeSequentialUKF::predict(
            {q, w, p}, acceleration_psd, dt, alpha, beta, kappa);
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("acceleration_psd"),
      py::arg("dt"), py::arg("alpha") = 1.0, py::arg("beta") = 2.0,
      py::arg("kappa") = 0.0);
  m.def(
      "ukf_step",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Matrix6 p,
         Eigen::Matrix3d acceleration_psd, double dt,
         const Eigen::VectorXd &readings, const std::vector<Sensor> &sensors,
         double alpha, double beta, double kappa,
         bool fine_sensor_underweighting, bool no_reading_update,
         bool sun_lit) {
        const CountedSensors counted(sensors);
        const State result = AttitudeSequentialUKF::step(
            {q, w, p}, acceleration_psd, dt, readings, counted.sensors(), alpha, beta, kappa,
            fine_sensor_underweighting, no_reading_update, sun_lit);
        counted.warn();
        return py::make_tuple(result.quaternion, result.rate, result.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("p"), py::arg("acceleration_psd"),
      py::arg("dt"), py::arg("readings"), py::arg("sensors"),
      py::arg("alpha") = 1.0, py::arg("beta") = 2.0, py::arg("kappa") = 0.0,
      py::arg("fine_sensor_underweighting") = true,
      py::arg("no_reading_update") = false, py::arg("sun_lit") = false);
}
