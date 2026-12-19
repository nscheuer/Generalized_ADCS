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

void bind_sensors_accelerometer(py::module_ &module) {
  py::class_<native_sensors::Accelerometer>(
      module, "Accelerometer",
      "Specific force (acceleration minus gravity) in sensor axes (m/s^2).\n\n"
      "Position is in body-frame metres. The scalar-first quaternions orientation "
      "and misalignment map body axes to sensor axes in that order. Supply noise "
      "as a 3 x 3 covariance per reading. Bias and saturation_value are in m/s^2 "
      "per axis.")
      .def(py::init([](py::object position, py::object orientation,
                       py::object misalignment, double saturation,
                       py::object noise, py::object bias, bool estimate_bias) {
             namespace sensor_bias = native_sensors::sensor_bias;
             return sensor_bias::with_model(
                 native_sensors::Accelerometer(
                     native_sensors::kernels::read_vector3(position,
                                                           "position"),
                     native_sensors::kernels::read_quaternion(orientation,
                                                              "orientation"),
                     native_sensors::kernels::read_quaternion(misalignment,
                                                              "misalignment"),
                     saturation,
                     native_sensors::kernels::read_matrix(noise, "noise"),
                     sensor_bias::is_model(bias)
                         ? native_sensors::Accelerometer::V{}
                         : native_sensors::kernels::read_vector3(bias, "bias"),
                     estimate_bias),
                 bias);
           }),
           py::arg("position"), py::arg("orientation"), py::arg("misalignment"),
           py::arg("saturation_value"), py::arg("noise"), py::arg("bias"),
           py::arg("estimate_bias") = false,
           "Create an accelerometer with body-frame position (m) and sensor noise covariance.")
      .def_property_readonly("position",
                             [](const native_sensors::Accelerometer &s) {
                               return vector_array(s.position);
                             })
      .def_property_readonly("orientation",
                             [](const native_sensors::Accelerometer &s) {
                               return vector_array(s.orientation);
                             })
      .def_property_readonly("misalignment",
                             [](const native_sensors::Accelerometer &s) {
                               return vector_array(s.misalignment);
                             })
      .def_readonly("saturation_value",
                    &native_sensors::Accelerometer::saturation_value)
      .def_property_readonly("noise",
                             [](const native_sensors::Accelerometer &s) {
                               return matrix_array(s.noise);
                             })
      .def_property_readonly("noise_cholesky",
                             [](const native_sensors::Accelerometer &s) {
                               return matrix_array(s.noise_cholesky);
                             })
      .def_property_readonly("bias",
                             [](const native_sensors::Accelerometer &s) {
                               return vector_array(s.bias);
                             })
      .def_readwrite("enabled", &native_sensors::Accelerometer::enabled)
      .def_readwrite("estimate_bias", &native_sensors::Accelerometer::estimate_bias)
      .def_readwrite("seed", &native_sensors::Accelerometer::seed)
      .def("noiseless_biasfree_measurement",
           [](const native_sensors::Accelerometer &s, py::object a,
              py::object g, py::object q) {
             return vector_array(s.noiseless_biasfree_measurement(
                 native_sensors::kernels::read_vector3(a,
                                                       "acceleration_inertial"),
                 native_sensors::kernels::read_vector3(g, "gravity_inertial"),
                 native_sensors::kernels::read_quaternion(q, "attitude")));
           },
           py::arg("acceleration_inertial"), py::arg("gravity_inertial"),
           py::arg("attitude"),
           "Return sensor-frame specific force (m/s^2) without noise or bias.")
      .def("noiseless_biased_measurement",
           [](const native_sensors::Accelerometer &s, py::object a,
              py::object g, py::object q) {
             return vector_array(s.noiseless_biased_measurement(
                 native_sensors::kernels::read_vector3(a,
                                                       "acceleration_inertial"),
                 native_sensors::kernels::read_vector3(g, "gravity_inertial"),
                 native_sensors::kernels::read_quaternion(q, "attitude")));
           },
           py::arg("acceleration_inertial"), py::arg("gravity_inertial"),
           py::arg("attitude"),
           "Return sensor-frame specific force (m/s^2) with bias only.")
      .def("noisy_biasfree_measurement",
           [](native_sensors::Accelerometer &s, py::object a, py::object g,
              py::object q) {
             return vector_array(s.noisy_biasfree_measurement(
                 native_sensors::kernels::read_vector3(a,
                                                       "acceleration_inertial"),
                 native_sensors::kernels::read_vector3(g, "gravity_inertial"),
                 native_sensors::kernels::read_quaternion(q, "attitude")));
           },
           py::arg("acceleration_inertial"), py::arg("gravity_inertial"),
           py::arg("attitude"),
           "Return sensor-frame specific force (m/s^2) with noise only.")
      .def("noisy_biased_measurement",
           [](native_sensors::Accelerometer &s, py::object a, py::object g,
              py::object q) {
             return vector_array(s.noisy_biased_measurement(
                 native_sensors::kernels::read_vector3(a,
                                                       "acceleration_inertial"),
                 native_sensors::kernels::read_vector3(g, "gravity_inertial"),
                 native_sensors::kernels::read_quaternion(q, "attitude")));
           },
           py::arg("acceleration_inertial"), py::arg("gravity_inertial"),
           py::arg("attitude"),
           "Return sensor-frame specific force (m/s^2) with noise and bias.")
      .def("jacobian_relative_quaternion",
           [](const native_sensors::Accelerometer &s, py::object a,
              py::object g, py::object q, py::object d) {
             return matrix_array(s.jacobian_relative_quaternion(
                 native_sensors::kernels::read_vector3(a,
                                                       "acceleration_inertial"),
                 native_sensors::kernels::read_vector3(g, "gravity_inertial"),
                 native_sensors::kernels::read_quaternion(q, "attitude"),
                 native_sensors::kernels::read_quaternion(d,
                                                          "delta_quaternion")));
           },
           py::arg("acceleration_inertial"), py::arg("gravity_inertial"),
           py::arg("attitude"), py::arg("delta_quaternion"),
           "Return the measurement Jacobian for the attitude error quaternion vector part.")
      .def("jacobian_relative_mrp",
           [](const native_sensors::Accelerometer &s, py::object a,
              py::object g, py::object q, py::object d) {
             return matrix_array(s.jacobian_relative_mrp(
                 native_sensors::kernels::read_vector3(a,
                                                       "acceleration_inertial"),
                 native_sensors::kernels::read_vector3(g, "gravity_inertial"),
                 native_sensors::kernels::read_quaternion(q, "attitude"),
                 native_sensors::kernels::read_vector3(d, "delta_mrp")));
           },
           py::arg("acceleration_inertial"), py::arg("gravity_inertial"),
           py::arg("attitude"), py::arg("delta_mrp"),
           "Return the measurement Jacobian for a body attitude error in MRPs.")
      .def("jacobian_relative_angle_vector",
           [](const native_sensors::Accelerometer &s, py::object a,
              py::object g, py::object q, py::object d) {
             return matrix_array(s.jacobian_relative_angle_vector(
                 native_sensors::kernels::read_vector3(a,
                                                       "acceleration_inertial"),
                 native_sensors::kernels::read_vector3(g, "gravity_inertial"),
                 native_sensors::kernels::read_quaternion(q, "attitude"),
                 native_sensors::kernels::read_vector3(d, "delta_angle")));
           },
           py::arg("acceleration_inertial"), py::arg("gravity_inertial"),
           py::arg("attitude"), py::arg("delta_angle"),
           "Return the measurement Jacobian for a body rotation vector (rad).")
      .def("jacobian_bias",
           [](const native_sensors::Accelerometer &s) {
             return matrix_array(s.jacobian_bias());
           },
           "Return the measurement Jacobian with respect to the sensor bias.")
      .def("availability", &native_sensors::Accelerometer::availability,
           "Check sensor enablement and any applicable visibility limits.")
      .def(py::pickle(
          [](const native_sensors::Accelerometer &s) {
            return py::make_tuple(
                s.position, s.orientation, s.misalignment, s.saturation_value,
                s.noise, s.bias, s.enabled, s.seed,
                native_sensors::sensor_bias::model_state(s.bias_model));
          },
          [](py::tuple state) {
            if (state.size() != 8 && state.size() != 9) {
              throw py::value_error("invalid accelerometer state");
            }
            native_sensors::Accelerometer sensor(
                state[0].cast<native_sensors::Accelerometer::V>(),
                state[1].cast<native_sensors::Accelerometer::QuatArray>(),
                state[2].cast<native_sensors::Accelerometer::QuatArray>(), state[3].cast<double>(),
                state[4].cast<native_sensors::Accelerometer::M>(),
                state[5].cast<native_sensors::Accelerometer::V>());
            sensor.enabled = state[6].cast<bool>();
            sensor.seed = state[7].cast<std::uint64_t>();
            if (state.size() == 9) {
              const auto bias = sensor.bias;
              sensor.set_bias_model(
                  native_sensors::sensor_bias::model_from_state(
                      state[8].cast<py::tuple>()));
              sensor.bias = bias;
            }
            return sensor;
          }));
  py::class_<native_sensors::Accelerometer> sensor(
      module.attr("Accelerometer"));
  native_sensors::sensor_bias::bind(sensor);
}
