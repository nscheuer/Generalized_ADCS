#include "../../../helpers/math/rotations/sensor_kernels_py.hpp"
#include "bias_model_py.hpp"
#include "coarse_sun_sensor_pair.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace native_sensors = omni::hardware::sensors;
using Pair = native_sensors::CoarseSunSensorPair;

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

py::array_t<double> matrix_array(const Pair::M &values) {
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

/// A scalar gain is used for both hemispheres; a pair is (positive, negative).
Pair::Gains read_gains(py::handle value) {
  auto array =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          value);
  if (!array || (array.size() != 1 && array.size() != 2) || array.ndim() > 1) {
    throw py::value_error(
        "sensitivity must be a scalar or a (positive, negative) pair");
  }
  const double *data = array.data();
  return {{data[0], array.size() == 2 ? data[1] : data[0]}};
}

Pair::V sun(py::handle value) {
  return native_sensors::kernels::read_vector3(value, "sun_inertial");
}
Pair::Q attitude(py::handle value) {
  return native_sensors::kernels::read_quaternion(value, "attitude");
}
} // namespace

void bind_sensors_coarse_sun_sensor_pair(py::module_ &module) {
  py::class_<Pair> sensor(module, "CoarseSunSensorPair");
  sensor
      .def(py::init([](py::object p, py::object q, py::object m, py::object a,
                       py::object sensitivity, double variance,
                       py::object bias, bool estimate_bias) {
             namespace sensor_bias = native_sensors::sensor_bias;
             return sensor_bias::with_model(
                 Pair(native_sensors::kernels::read_vector3(p, "position"),
                      native_sensors::kernels::read_quaternion(q,
                                                               "orientation"),
                      native_sensors::kernels::read_quaternion(m,
                                                               "misalignment"),
                      native_sensors::kernels::read_vector3(a, "axis"),
                      read_gains(sensitivity), variance,
                      sensor_bias::is_model(bias) ? 0.0
                                                  : py::cast<double>(bias),
                      estimate_bias),
                 bias);
           }),
           py::arg("position"), py::arg("orientation"), py::arg("misalignment"),
           py::arg("axis"), py::arg("sensitivity"), py::arg("noise_variance"),
           py::arg("bias"), py::arg("estimate_bias") = false)
      .def_property_readonly(
          "position", [](const Pair &s) { return vector_array(s.position); })
      .def_property_readonly(
          "orientation",
          [](const Pair &s) { return vector_array(s.orientation); })
      .def_property_readonly(
          "misalignment",
          [](const Pair &s) { return vector_array(s.misalignment); })
      .def_property_readonly("axis",
                             [](const Pair &s) { return vector_array(s.axis); })
      .def_property_readonly(
          "sensitivity",
          [](const Pair &s) { return vector_array(s.sensitivity); })
      .def_readonly("noise_variance", &Pair::noise_variance)
      .def_readonly("noise_std", &Pair::noise_std)
      .def_readonly("bias", &Pair::bias)
      .def_readwrite("enabled", &Pair::enabled)
      .def_readwrite("estimate_bias", &Pair::estimate_bias)
      .def_readwrite("seed", &Pair::seed)
      .def("noiseless_biasfree_measurement",
           [](const Pair &s, py::handle x, py::handle q) {
             return s.noiseless_biasfree_measurement(sun(x), attitude(q));
           })
      .def("noiseless_biased_measurement",
           [](const Pair &s, py::handle x, py::handle q) {
             return s.noiseless_biased_measurement(sun(x), attitude(q));
           })
      .def("noisy_biasfree_measurement",
           [](Pair &s, py::handle x, py::handle q) {
             return s.noisy_biasfree_measurement(sun(x), attitude(q));
           })
      .def("noisy_biased_measurement",
           [](Pair &s, py::handle x, py::handle q) {
             return s.noisy_biased_measurement(sun(x), attitude(q));
           })
      .def("jacobian_bias", &Pair::jacobian_bias)
      .def("jacobian_relative_quaternion",
           [](const Pair &s, py::handle x, py::handle q, py::handle d) {
             return vector_array(s.jacobian_relative_quaternion(
                 sun(x), attitude(q),
                 native_sensors::kernels::read_quaternion(d,
                                                          "delta_quaternion")));
           })
      .def("jacobian_relative_mrp",
           [](const Pair &s, py::handle x, py::handle q, py::handle d) {
             return vector_array(s.jacobian_relative_mrp(
                 sun(x), attitude(q),
                 native_sensors::kernels::read_vector3(d, "delta_mrp")));
           })
      .def("jacobian_relative_angle_vector",
           [](const Pair &s, py::handle x, py::handle q, py::handle d) {
             return vector_array(s.jacobian_relative_angle_vector(
                 sun(x), attitude(q),
                 native_sensors::kernels::read_vector3(d, "delta_angle")));
           })
      .def(
          "availability",
          [](const Pair &s, py::handle x, py::handle q, bool visible) {
            return s.availability(sun(x), attitude(q), visible);
          },
          py::arg("sun_inertial"), py::arg("attitude"),
          py::arg("sun_visible") = true)
      .def(
          "fisher_information_matrix",
          [](const Pair &s, py::handle x, py::handle q, bool visible) {
            return matrix_array(
                s.fisher_information_matrix(sun(x), attitude(q), visible));
          },
          py::arg("sun_inertial"), py::arg("attitude"),
          py::arg("sun_visible") = true);
  native_sensors::sensor_bias::bind(sensor);
}
