#pragma once

#include "../../../helpers/math/rotations/sensor_kernels_py.hpp"
#include <pybind11/pybind11.h>

namespace omni::hardware::sensors {
namespace py = pybind11;

template <typename Values>
py::array_t<double> fine_angles(const Values &values) {
  py::array_t<double> result(2);
  auto out = result.mutable_unchecked<1>();
  out(0) = values[0];
  out(1) = values[1];
  return result;
}

template <typename Matrix>
py::array_t<double> fine_jacobian(const Matrix &values) {
  py::array_t<double> result({2, 3});
  auto out = result.mutable_unchecked<2>();
  for (py::ssize_t i = 0; i < 2; ++i) {
    for (py::ssize_t j = 0; j < 3; ++j) {
      out(i, j) = values[i][j];
    }
  }
  return result;
}

// Both sensors share a measurement model. The inertial direction argument
// must match each sensor's Python API, including when called by keyword.
template <typename Sensor, typename... Options>
void bind_fine_measurements(py::class_<Sensor, Options...> &sensor,
                            const char *direction_name) {
  sensor
      .def("noiseless_biasfree_measurement",
           [direction_name](const Sensor &s, py::handle direction,
                            py::handle attitude) {
             return fine_angles(s.noiseless_biasfree_measurement(
                 kernels::read_vector3(direction, direction_name),
                 kernels::read_quaternion(attitude, "attitude")));
           },
           py::arg(direction_name), py::arg("attitude"),
           "Return two sensor angles (rad) without noise or bias for an inertial direction.")
      .def("noiseless_biased_measurement",
           [direction_name](const Sensor &s, py::handle direction,
                            py::handle attitude) {
             return fine_angles(s.noiseless_biased_measurement(
                 kernels::read_vector3(direction, direction_name),
                 kernels::read_quaternion(attitude, "attitude")));
           },
           py::arg(direction_name), py::arg("attitude"),
           "Return two sensor angles (rad) with bias only for an inertial direction.")
      .def("noisy_biasfree_measurement",
           [direction_name](Sensor &s, py::handle direction, py::handle attitude) {
             return fine_angles(s.noisy_biasfree_measurement(
                 kernels::read_vector3(direction, direction_name),
                 kernels::read_quaternion(attitude, "attitude")));
           },
           py::arg(direction_name), py::arg("attitude"),
           "Return two sensor angles (rad) with noise only for an inertial direction.")
      .def("noisy_biased_measurement",
           [direction_name](Sensor &s, py::handle direction, py::handle attitude) {
             return fine_angles(s.noisy_biased_measurement(
                 kernels::read_vector3(direction, direction_name),
                 kernels::read_quaternion(attitude, "attitude")));
           },
           py::arg(direction_name), py::arg("attitude"),
           "Return two sensor angles (rad) with noise and bias for an inertial direction.")
      .def("jacobian_relative_quaternion",
           [direction_name](const Sensor &s, py::handle direction,
                            py::handle attitude, py::handle delta) {
             return fine_jacobian(s.jacobian_relative_quaternion(
                 kernels::read_vector3(direction, direction_name),
                 kernels::read_quaternion(attitude, "attitude"),
                 kernels::read_quaternion(delta, "delta_quaternion")));
           },
           py::arg(direction_name), py::arg("attitude"), py::arg("delta_quaternion"),
           "Return the measurement Jacobian for the attitude error quaternion vector part.")
      .def("jacobian_relative_mrp",
           [direction_name](const Sensor &s, py::handle direction,
                            py::handle attitude, py::handle delta) {
             return fine_jacobian(s.jacobian_relative_mrp(
                 kernels::read_vector3(direction, direction_name),
                 kernels::read_quaternion(attitude, "attitude"),
                 kernels::read_vector3(delta, "delta_mrp")));
           },
           py::arg(direction_name), py::arg("attitude"), py::arg("delta_mrp"),
           "Return the measurement Jacobian for a body attitude error in MRPs.")
      .def("jacobian_relative_angle_vector",
           [direction_name](const Sensor &s, py::handle direction,
                            py::handle attitude, py::handle delta) {
             return fine_jacobian(s.jacobian_relative_angle_vector(
                 kernels::read_vector3(direction, direction_name),
                 kernels::read_quaternion(attitude, "attitude"),
                 kernels::read_vector3(delta, "delta_angle")));
           },
           py::arg(direction_name), py::arg("attitude"), py::arg("delta_angle"),
           "Return the measurement Jacobian for a body rotation vector (rad).");
}
} // namespace omni::hardware::sensors
