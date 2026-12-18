#include "../../../helpers/math/rotations/sensor_kernels_py.hpp"
#include "../adcs_subsystem.hpp"
#include "accelerometer.hpp"
#include "bias_model_py.hpp"
#include "coarse_sun_sensor.hpp"
#include "fine_earth_sensor.hpp"
#include "fine_sun_sensor.hpp"
#include "gyroscope.hpp"
#include "magnetometer.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace hardware = omni::hardware;
namespace native_sensors = omni::hardware::sensors;

namespace {
template <typename Values>
py::array_t<double> vector_array(const Values &values) {
  py::array_t<double> result(static_cast<py::ssize_t>(values.size()));
  auto out = result.mutable_unchecked<1>();
  for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(values.size()); ++i) {
    out(i) = values[static_cast<std::size_t>(i)];
  }
  return result;
}

using CSS = native_sensors::CoarseSunSensor;

CSS::V read_position(py::handle position) {
  return native_sensors::kernels::read_vector3(position, "position");
}

template <typename Matrix>
py::array_t<double> matrix_array(const Matrix &values) {
  py::array_t<double> result({3, 3});
  auto out = result.mutable_unchecked<2>();
  for (py::ssize_t i = 0; i < 3; ++i) {
    for (py::ssize_t j = 0; j < 3; ++j) {
      out(i, j) =
          values[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    }
  }
  return result;
}
} // namespace

void bind_sensors_coarse_sun_sensor(py::module_ &module) {
  py::class_<native_sensors::CoarseSunSensor>(
      module, "CoarseSunSensor",
      "Photodiode with its normal in sensor axes.\n\n"
      "Position is in body-frame metres. The scalar-first quaternions orientation "
      "and misalignment map body axes to sensor axes in that order. Supply "
      "fov_half_angle in radians and noise_variance as the variance of one scalar "
      "reading.")
      .def(py::init([](py::object p, py::object q, py::object m, py::object n,
                       double sensitivity, double saturation, double variance,
                       py::object bias, double fov, bool estimate_bias,
                       double albedo, double earth_radius) {
             namespace sensor_bias = native_sensors::sensor_bias;
             return sensor_bias::with_model(
                 native_sensors::CoarseSunSensor(
                     native_sensors::kernels::read_vector3(p, "position"),
                     native_sensors::kernels::read_quaternion(q, "orientation"),
                     native_sensors::kernels::read_quaternion(m,
                                                              "misalignment"),
                     native_sensors::kernels::read_vector3(n, "normal"),
                     sensitivity, saturation, variance,
                     sensor_bias::is_model(bias) ? 0.0 : py::cast<double>(bias),
                     fov, estimate_bias, albedo, earth_radius),
                 bias);
           }),
           py::arg("position"), py::arg("orientation"), py::arg("misalignment"),
           py::arg("normal"), py::arg("sensitivity"),
           py::arg("saturation_value"), py::arg("noise_variance"),
           py::arg("bias"), py::arg("fov_half_angle"),
           py::arg("estimate_bias") = false, py::kw_only(),
           py::arg("albedo") = 0.0,
           py::arg("earth_radius") = native_sensors::EARTH_RADIUS_M,
           "Create a photocell with body-frame position (m) and half-angle in radians.")
      .def_property_readonly("position",
                             [](const native_sensors::CoarseSunSensor &s) {
                               return vector_array(s.position);
                             })
      .def_property_readonly("orientation",
                             [](const native_sensors::CoarseSunSensor &s) {
                               return vector_array(s.orientation);
                             })
      .def_property_readonly("misalignment",
                             [](const native_sensors::CoarseSunSensor &s) {
                               return vector_array(s.misalignment);
                             })
      .def_property_readonly("normal",
                             [](const native_sensors::CoarseSunSensor &s) {
                               return vector_array(s.normal);
                             })
      .def_readonly("sensitivity",
                    &native_sensors::CoarseSunSensor::sensitivity)
      .def_readonly("saturation_value",
                    &native_sensors::CoarseSunSensor::saturation_value)
      .def_readonly("noise_variance",
                    &native_sensors::CoarseSunSensor::noise_variance)
      .def_readonly("noise_std", &native_sensors::CoarseSunSensor::noise_std)
      .def_readonly("bias", &native_sensors::CoarseSunSensor::bias)
      .def_readonly("fov_half_angle",
                    &native_sensors::CoarseSunSensor::fov_half_angle)
      .def_property(
          "albedo", [](const CSS &s) { return s.albedo; },
          [](CSS &s, double value) { s.set_earthshine(value, s.earth_radius); })
      .def_property(
          "earth_radius", [](const CSS &s) { return s.earth_radius; },
          [](CSS &s, double value) { s.set_earthshine(s.albedo, value); })
      .def(
          "earthshine_measurement",
          [](const CSS &s, py::handle sun, py::handle q, py::handle position) {
            return s.earthshine_measurement(
                native_sensors::kernels::read_vector3(sun, "sun_inertial"),
                native_sensors::kernels::read_quaternion(q, "attitude"),
                read_position(position));
          },
          py::arg("sun_inertial"), py::arg("attitude"), py::arg("position"),
          "Return reflected sunlight for an inertial Sun vector and spacecraft position (m).")
      .def_readwrite("enabled", &native_sensors::CoarseSunSensor::enabled)
      .def_readwrite("estimate_bias", &native_sensors::CoarseSunSensor::estimate_bias)
      .def_readwrite("seed", &native_sensors::CoarseSunSensor::seed)
      .def(
          "noiseless_biasfree_measurement",
          [](const CSS &s, py::handle sun, py::handle q, py::object position) {
            const auto sv =
                native_sensors::kernels::read_vector3(sun, "sun_inertial");
            const auto qv =
                native_sensors::kernels::read_quaternion(q, "attitude");
            return position.is_none()
                       ? s.noiseless_biasfree_measurement(sv, qv)
                       : s.noiseless_biasfree_measurement(sv, qv, read_position(position));
          },
          py::arg("sun_inertial"), py::arg("attitude"),
          py::arg("position") = py::none(),
          "Return the photocell output without noise or bias for an inertial Sun vector.")
      .def(
          "noiseless_biased_measurement",
          [](const CSS &s, py::handle sun, py::handle q, py::object position) {
            const auto sv =
                native_sensors::kernels::read_vector3(sun, "sun_inertial");
            const auto qv =
                native_sensors::kernels::read_quaternion(q, "attitude");
            return position.is_none()
                       ? s.noiseless_biased_measurement(sv, qv)
                       : s.noiseless_biased_measurement(sv, qv, read_position(position));
          },
          py::arg("sun_inertial"), py::arg("attitude"),
          py::arg("position") = py::none(),
          "Return the photocell output with bias only for an inertial Sun vector.")
      .def(
          "noisy_biasfree_measurement",
          [](CSS &s, py::handle sun, py::handle q, py::object position) {
            const auto sv =
                native_sensors::kernels::read_vector3(sun, "sun_inertial");
            const auto qv =
                native_sensors::kernels::read_quaternion(q, "attitude");
            return position.is_none()
                       ? s.noisy_biasfree_measurement(sv, qv)
                       : s.noisy_biasfree_measurement(sv, qv, read_position(position));
          },
          py::arg("sun_inertial"), py::arg("attitude"),
          py::arg("position") = py::none(),
          "Return the photocell output with noise only for an inertial Sun vector.")
      .def(
          "noisy_biased_measurement",
          [](CSS &s, py::handle sun, py::handle q, py::object position) {
            const auto sv =
                native_sensors::kernels::read_vector3(sun, "sun_inertial");
            const auto qv =
                native_sensors::kernels::read_quaternion(q, "attitude");
            return position.is_none()
                       ? s.noisy_biased_measurement(sv, qv)
                       : s.noisy_biased_measurement(sv, qv, read_position(position));
          },
          py::arg("sun_inertial"), py::arg("attitude"),
          py::arg("position") = py::none(),
          "Return the photocell output with noise and bias for an inertial Sun vector.")
      .def("jacobian_bias", &native_sensors::CoarseSunSensor::jacobian_bias,
           "Return the measurement Jacobian with respect to the sensor bias.")
      .def(
          "jacobian_relative_quaternion",
          [](const CSS &s, py::handle sun, py::handle q, py::handle d,
             py::object position) {
            const auto sv =
                native_sensors::kernels::read_vector3(sun, "sun_inertial");
            const auto qv =
                native_sensors::kernels::read_quaternion(q, "attitude");
            const auto dv = native_sensors::kernels::read_quaternion(d, "delta_quaternion");
            return vector_array(
                position.is_none()
                    ? s.jacobian_relative_quaternion(sv, qv, dv)
                    : s.jacobian_relative_quaternion(sv, qv, dv, read_position(position)));
          },
          py::arg("sun_inertial"), py::arg("attitude"), py::arg("delta_quaternion"),
          py::arg("position") = py::none(),
          "Return the measurement Jacobian for the attitude error quaternion vector part.")
      .def(
          "jacobian_relative_mrp",
          [](const CSS &s, py::handle sun, py::handle q, py::handle d,
             py::object position) {
            const auto sv =
                native_sensors::kernels::read_vector3(sun, "sun_inertial");
            const auto qv =
                native_sensors::kernels::read_quaternion(q, "attitude");
            const auto dv = native_sensors::kernels::read_vector3(d, "delta_mrp");
            return vector_array(
                position.is_none()
                    ? s.jacobian_relative_mrp(sv, qv, dv)
                    : s.jacobian_relative_mrp(sv, qv, dv, read_position(position)));
          },
          py::arg("sun_inertial"), py::arg("attitude"), py::arg("delta_mrp"),
          py::arg("position") = py::none(),
          "Return the measurement Jacobian for a body attitude error in MRPs.")
      .def(
          "jacobian_relative_angle_vector",
          [](const CSS &s, py::handle sun, py::handle q, py::handle d,
             py::object position) {
            const auto sv =
                native_sensors::kernels::read_vector3(sun, "sun_inertial");
            const auto qv =
                native_sensors::kernels::read_quaternion(q, "attitude");
            const auto dv = native_sensors::kernels::read_vector3(d, "delta_angle");
            return vector_array(
                position.is_none()
                    ? s.jacobian_relative_angle_vector(sv, qv, dv)
                    : s.jacobian_relative_angle_vector(sv, qv, dv, read_position(position)));
          },
          py::arg("sun_inertial"), py::arg("attitude"), py::arg("delta_angle"),
          py::arg("position") = py::none(),
          "Return the measurement Jacobian for a body rotation vector (rad).")
      .def(
          "availability",
          [](const native_sensors::CoarseSunSensor &s, py::handle sun,
             py::handle q, bool visible) {
            return s.availability(
                native_sensors::kernels::read_vector3(sun, "sun_inertial"),
                native_sensors::kernels::read_quaternion(q, "attitude"),
                visible);
          },
          py::arg("sun_inertial"), py::arg("attitude"),
          py::arg("sun_visible") = true,
          "Check sensor enablement and any applicable visibility limits.")
      .def(
          "fisher_information_matrix",
          [](const native_sensors::CoarseSunSensor &s, py::handle sun,
             py::handle q, bool visible) {
            return matrix_array(s.fisher_information_matrix(
                native_sensors::kernels::read_vector3(sun, "sun_inertial"),
                native_sensors::kernels::read_quaternion(q, "attitude"),
                visible));
          },
          py::arg("sun_inertial"), py::arg("attitude"),
          py::arg("sun_visible") = true,
          "Return the Fisher information matrix for the body attitude error.");
  py::class_<native_sensors::CoarseSunSensor> sensor(
      module.attr("CoarseSunSensor"));
  native_sensors::sensor_bias::bind(sensor);
}
