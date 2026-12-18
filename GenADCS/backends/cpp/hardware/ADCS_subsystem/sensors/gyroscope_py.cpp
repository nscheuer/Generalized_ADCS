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

void bind_sensors_gyroscope(py::module_ &module) {
  py::class_<native_sensors::Gyroscope>(
      module, "Gyroscope",
      "Body angular rate in sensor axes (rad/s).\n\n"
      "Position is in body-frame metres. The scalar-first quaternions orientation "
      "and misalignment map body axes to sensor axes in that order. Supply noise "
      "as a 3 x 3 covariance per reading. Bias and saturation_value are in rad/s "
      "per axis.")
      .def(py::init([](py::object position, py::object orientation,
                       py::object misalignment, double saturation_value,
                       py::object noise, py::object bias, bool estimate_bias) {
             namespace sensor_bias = native_sensors::sensor_bias;
             return sensor_bias::with_model(
                 native_sensors::Gyroscope(
                     native_sensors::kernels::read_vector3(position,
                                                           "position"),
                     native_sensors::kernels::read_quaternion(orientation,
                                                              "orientation"),
                     native_sensors::kernels::read_quaternion(misalignment,
                                                              "misalignment"),
                     saturation_value,
                     native_sensors::kernels::read_matrix(noise, "noise"),
                     sensor_bias::is_model(bias)
                         ? native_sensors::Gyroscope::V{}
                         : native_sensors::kernels::read_vector3(bias, "bias"),
                     estimate_bias),
                 bias);
           }),
           py::arg("position"), py::arg("orientation"), py::arg("misalignment"),
           py::arg("saturation_value"), py::arg("noise"), py::arg("bias"),
           py::arg("estimate_bias") = false,
           "Create a gyroscope with body-frame position (m) and saturation in rad/s.")
      .def_property_readonly("position",
                             [](const native_sensors::Gyroscope &s) {
                               return vector_array(s.position);
                             })
      .def_property_readonly("orientation",
                             [](const native_sensors::Gyroscope &s) {
                               return vector_array(s.orientation);
                             })
      .def_property_readonly("misalignment",
                             [](const native_sensors::Gyroscope &s) {
                               return vector_array(s.misalignment);
                             })
      .def_readonly("saturation_value",
                    &native_sensors::Gyroscope::saturation_value)
      .def_property_readonly("noise",
                             [](const native_sensors::Gyroscope &s) {
                               return matrix_array(s.noise);
                             })
      .def_property_readonly("noise_cholesky",
                             [](const native_sensors::Gyroscope &s) {
                               return matrix_array(s.noise_cholesky);
                             })
      .def_property_readonly("bias",
                             [](const native_sensors::Gyroscope &s) {
                               return vector_array(s.bias);
                             })
      .def_readwrite("enabled", &native_sensors::Gyroscope::enabled)
      .def_readwrite("estimate_bias", &native_sensors::Gyroscope::estimate_bias)
      .def_readwrite("seed", &native_sensors::Gyroscope::seed)
      .def("noiseless_biasfree_measurement",
           [](const native_sensors::Gyroscope &s, py::object rate) {
             return native_sensors::kernels::array_vector(
                 s.noiseless_biasfree_measurement(
                     native_sensors::kernels::read_vector3(
                         rate, "angular_velocity_body")));
           },
           py::arg("angular_velocity_body"),
           "Return the sensor-frame rate (rad/s) without noise or bias for a body rate.")
      .def("noiseless_biased_measurement",
           [](const native_sensors::Gyroscope &s, py::object rate) {
             return native_sensors::kernels::array_vector(
                 s.noiseless_biased_measurement(
                     native_sensors::kernels::read_vector3(
                         rate, "angular_velocity_body")));
           },
           py::arg("angular_velocity_body"),
           "Return the sensor-frame rate (rad/s) with bias only for a body rate.")
      .def("noisy_biasfree_measurement",
           [](native_sensors::Gyroscope &s, py::object rate) {
             return native_sensors::kernels::array_vector(
                 s.noisy_biasfree_measurement(
                     native_sensors::kernels::read_vector3(
                         rate, "angular_velocity_body")));
           },
           py::arg("angular_velocity_body"),
           "Return the sensor-frame rate (rad/s) with noise only for a body rate.")
      .def("noisy_biased_measurement",
           [](native_sensors::Gyroscope &s, py::object rate) {
             return native_sensors::kernels::array_vector(
                 s.noisy_biased_measurement(
                     native_sensors::kernels::read_vector3(
                         rate, "angular_velocity_body")));
           },
           py::arg("angular_velocity_body"),
           "Return the sensor-frame rate (rad/s) with noise and bias for a body rate.")
      .def("jacobian_angular_velocity",
           [](const native_sensors::Gyroscope &s) {
             return matrix_array(s.jacobian_angular_velocity());
           },
           "Return the sensor rate Jacobian with respect to body rate (rad/s).")
      .def("jacobian_bias",
           [](const native_sensors::Gyroscope &s) {
             return matrix_array(s.jacobian_bias());
           },
           "Return the measurement Jacobian with respect to the sensor bias.")
      .def("availability", &native_sensors::Gyroscope::availability,
           "Check sensor enablement and any applicable visibility limits.");
  py::class_<native_sensors::Gyroscope> sensor(module.attr("Gyroscope"));
  native_sensors::sensor_bias::bind(sensor);
}
