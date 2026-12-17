#pragma once
#include "bias_model.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <vector>

// Binding helpers shared by the sensor classes: a sensor's `bias` argument is
// a constant vector or a bias model object.
namespace omni::hardware::sensors::sensor_bias {
/// True when @p value is a bias model (any object with `std_bias`) rather
/// than a constant bias vector.
inline bool is_model(pybind11::handle value) {
  return pybind11::hasattr(value, "std_bias");
}

inline std::vector<double> values(pybind11::handle value) {
  namespace py = pybind11;
  auto array =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          value);
  if (!array) {
    throw py::type_error("bias model values must be numeric arrays");
  }
  std::vector<double> result(static_cast<std::size_t>(array.size()));
  std::copy(array.data(), array.data() + array.size(), result.begin());
  return result;
}

inline pybind11::array_t<double> array(const std::vector<double> &value) {
  pybind11::array_t<double> result(
      static_cast<pybind11::ssize_t>(value.size()));
  std::copy(value.begin(), value.end(), result.mutable_data());
  return result;
}

/// Read a model from any object with the GenADCS Bias attributes: `bias`,
/// `std_bias`, `bounds` and, when present, `drift_rate` and
/// `scale_factor_error`. Works for the Python, C++ and Rust model classes.
inline omni::bias::Bias read_model(pybind11::handle value) {
  namespace py = pybind11;
  const auto bounds = py::cast<py::tuple>(value.attr("bounds"));
  omni::bias::Bias model(values(value.attr("bias")),
                         values(value.attr("std_bias")), values(bounds[0]),
                         values(bounds[1]));
  if (py::hasattr(value, "drift_rate")) {
    model.set_drift_rate(values(value.attr("drift_rate")));
  }
  if (py::hasattr(value, "scale_factor_error")) {
    model.set_scale_factor_error(values(value.attr("scale_factor_error")));
  }
  return model;
}

/// Give @p sensor the model in @p bias when it is one.
template <typename SensorType>
SensorType with_model(SensorType sensor, pybind11::handle bias) {
  if (is_model(bias)) {
    sensor.set_bias_model(read_model(bias));
  }
  return sensor;
}

/// The sensor's model as a `GenADCS.backends.cpp.bias.Bias`.
inline pybind11::object model_object(const omni::bias::Bias &model) {
  namespace py = pybind11;
  return py::module_::import("GenADCS.backends.cpp.bias")
      .attr("Bias")(array(model.bias()), array(model.std_bias()),
                    py::make_tuple(array(model.lower_bounds()),
                                   array(model.upper_bounds())),
                    py::arg("drift_rate") = array(model.drift_rate()),
                    py::arg("scale_factor_error") =
                        array(model.scale_factor_error()));
}

/// Plain-array state of a model, for pickling a sensor.
inline pybind11::tuple model_state(const omni::bias::Bias &model) {
  return pybind11::make_tuple(
      array(model.bias()), array(model.std_bias()), array(model.lower_bounds()),
      array(model.upper_bounds()), array(model.drift_rate()),
      array(model.scale_factor_error()));
}

/// Rebuild a model from `model_state`.
inline omni::bias::Bias model_from_state(const pybind11::tuple &state) {
  if (state.size() != 6) {
    throw pybind11::value_error("invalid bias model state");
  }
  omni::bias::Bias model(values(state[0]), values(state[1]), values(state[2]),
                         values(state[3]));
  model.set_drift_rate(values(state[4]));
  model.set_scale_factor_error(values(state[5]));
  return model;
}

/// Add `bias_model` and `advance_bias` to a bound sensor class.
template <typename Class> Class &bind(Class &cls) {
  namespace py = pybind11;
  using SensorType = typename Class::type;
  cls.def_property_readonly("bias_model",
                            [](const SensorType &sensor) {
                              return model_object(sensor.bias_model);
                            })
      .def(
          "advance_bias",
          [](SensorType &sensor, double elapsed_seconds, py::object draw) {
            if (draw.is_none()) {
              sensor.advance_bias(elapsed_seconds);
            } else {
              const auto normals = values(draw);
              sensor.advance_bias(elapsed_seconds, &normals);
            }
          },
          py::arg("elapsed_seconds"),
          py::arg("standard_normal_draw") = py::none(),
          "Advance the sensor bias by elapsed_seconds (s) with optional standard normal draws.");
  return cls;
}
} // namespace omni::hardware::sensors::sensor_bias
