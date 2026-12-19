#include "bias.hpp"
#include "fixed_bias.hpp"
#include "linear_drift.hpp"
#include "random_walk_bias.hpp"
#include "scale_factor_error.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace py = pybind11;
using omni::bias::Bias;
using omni::bias::Matrix;
using omni::bias::Vector;

namespace {
enum class InputShape { Any, Parameter, Measurement };

Vector to_vector(py::handle value, InputShape shape = InputShape::Any) {
  auto array =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          value);
  if (!array) {
    throw py::type_error("value must be convertible to a numeric array");
  }
  auto info = array.request();
  if (shape == InputShape::Parameter && info.ndim > 1) {
    throw py::value_error("bias parameters must be scalar or one-dimensional");
  }
  if (shape == InputShape::Measurement && info.ndim != 1) {
    throw py::value_error("value and bias must have matching shapes");
  }
  Vector result(static_cast<std::size_t>(info.size));
  const auto *data = static_cast<const double *>(info.ptr);
  std::copy(data, data + info.size, result.begin());
  return result;
}
py::array_t<double> vector_array(const Vector &value) {
  py::array_t<double> result(value.size());
  std::copy(value.begin(), value.end(), result.mutable_data());
  return result;
}
py::object to_python(const Vector &value) {
  if (value.size() == 1) {
    return py::float_(value[0]);
  }
  return vector_array(value);
}
py::array_t<double> matrix_array(const Matrix &matrix) {
  py::array_t<double> array({matrix.size(), matrix.size()});
  auto output = array.mutable_unchecked<2>();
  for (py::ssize_t i = 0; i < output.shape(0); ++i) {
    for (py::ssize_t j = 0; j < output.shape(1); ++j) {
      output(i, j) =
          matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    }
  }
  return array;
}
Vector widen(Vector value, std::size_t size) {
  return value.size() == 1 && size > 1 ? Vector(size, value[0]) : value;
}
} // namespace

PYBIND11_MODULE(_bias, module) {
  module.doc() = "Native C++ bias model bindings";
  py::class_<Bias>(module, "Bias",
                   "Sensor bias model with an initial value, a linear drift, a bounded random "
                   "walk and a scale-factor error. A sensor that owns the model reads (1 + "
                   "scale_factor_error) times the ideal value plus the current bias.")
      .def(py::init([](py::object bias, py::object std_bias, py::object bounds,
                       py::object drift_rate, py::object scale_factor_error) {
             auto pair = py::cast<py::tuple>(bounds);
             if (pair.size() != 2) {
               throw py::value_error("bounds must contain a lower and an upper bound");
             }
             const auto parameter = [](py::handle value) {
               return to_vector(value, InputShape::Parameter);
             };
             const Vector drift = parameter(drift_rate);
             const Vector scale = parameter(scale_factor_error);
             // Like NumPy broadcasting: any vector argument sets the length.
             Bias model(widen(parameter(bias), std::max(drift.size(), scale.size())),
                        parameter(std_bias), parameter(pair[0]), parameter(pair[1]));
             model.set_drift_rate(drift);
             model.set_scale_factor_error(scale);
             return model;
           }),
           py::arg("bias") = 0.0, py::arg("std_bias") = 0.0,
           py::arg("bounds") = py::make_tuple(-std::numeric_limits<double>::infinity(),
                                              std::numeric_limits<double>::infinity()),
           py::kw_only(), py::arg("drift_rate") = 0.0, py::arg("scale_factor_error") = 0.0,
           "Create a bias model; every parameter is a scalar or a vector in sensor output units. "
           "bias is the initial value, std_bias the random-walk diffusion rate per square root of "
           "a second, bounds the (lower, upper) clip limits of the bias and drift_rate the linear "
           "drift per second. scale_factor_error is the fractional gain error and must be greater "
           "than -1.")
      .def_property(
          "bias", [](const Bias &self) { return to_python(self.bias()); },
          [](Bias &self, py::object value) { self.set_bias(to_vector(value)); })
      .def_property(
          "std_bias",
          [](const Bias &self) { return to_python(self.std_bias()); },
          [](Bias &self, py::object value) {
            self.set_std_bias(to_vector(value));
          })
      .def_property(
          "estimated_std_bias",
          [](const Bias &self) { return to_python(self.estimated_std_bias()); },
          [](Bias &self, py::object value) {
            self.set_estimated_std_bias(to_vector(value));
          })
      .def_property(
          "bounds",
          [](const Bias &self) {
            return py::make_tuple(to_python(self.lower_bounds()),
                                  to_python(self.upper_bounds()));
          },
          [](Bias &self, py::tuple bounds) {
            self.set_bounds(to_vector(bounds[0]), to_vector(bounds[1]));
          })
      .def_property(
          "drift_rate",
          [](const Bias &self) { return to_python(self.drift_rate()); },
          [](Bias &self, py::object value) {
            self.set_drift_rate(to_vector(value));
          })
      .def_property(
          "scale_factor_error",
          [](const Bias &self) { return to_python(self.scale_factor_error()); },
          [](Bias &self, py::object value) {
            self.set_scale_factor_error(to_vector(value));
          })
      .def_property("last_bias_time", &Bias::last_bias_time,
                    &Bias::set_last_bias_time)
      .def("__bool__", [](const Bias &self) { return static_cast<bool>(self); })
      .def("copy", &Bias::copy, "Return an independent copy of this bias model.")
      .def("broadcast_to", &Bias::broadcast_to, py::arg("length"), py::kw_only(),
           py::arg("owner") = "sensor",
           "Return a copy with length components. A one-component model is repeated; any other "
           "length mismatch raises ValueError, and owner names the sensor in that message.")
      .def(
          "process_covariance",
          [](const Bias &self, double dt) {
            return matrix_array(self.process_covariance(dt));
          },
          py::arg("dt") = 1.0,
          "Return the diagonal process noise covariance of the random walk over dt seconds: "
          "std_bias squared times dt.")
      .def(
          "process_psd", [](const Bias &self) { return matrix_array(self.process_psd()); },
          "Return the diagonal continuous-time process noise power spectral density of the "
          "random walk, with entries std_bias squared.")
      .def(
          "advance",
          [](Bias &self, double elapsed_seconds, py::object draw,
             std::uint64_t seed, std::uint32_t stream) {
            if (draw.is_none()) {
              self.advance(elapsed_seconds, seed, stream);
            } else {
              self.advance(elapsed_seconds, to_vector(draw));
            }
          },
          py::arg("elapsed_seconds"), py::arg("standard_normal_draw") = py::none(),
          py::arg("seed") = 0, py::arg("stream") = omni::bias::BIAS_STREAM,
          "Advance the bias by elapsed_seconds of drift and random walk and clip it to the "
          "bounds. standard_normal_draw gives one standard normal per component; when it is None "
          "the draw comes from the Philox stream selected by seed and stream. Nothing happens "
          "for elapsed_seconds of zero or less.")
      .def(
          "_update_bias",
          [](Bias &self, double j2000, py::object rng, std::uint64_t seed,
             std::uint32_t stream) {
            const double previous = self.last_bias_time();
            if (!std::isfinite(previous)) {
              self.set_last_bias_time(j2000);
              return;
            }
            if (j2000 <= previous) {
              return;
            }
            const double elapsed = (j2000 - previous) * 3155760000.0;
            if (rng.is_none()) {
              self.advance(elapsed, seed, stream);
            } else {
              self.advance(elapsed, to_vector(rng.attr("standard_normal")(
                                        self.bias().size())));
            }
            self.set_last_bias_time(j2000);
          },
          py::arg("j2000"), py::arg("rng") = py::none(), py::arg("seed") = 0,
          py::arg("stream") = omni::bias::BIAS_STREAM,
          "Advance the bias to the time j2000 in Julian centuries past J2000; the first call "
          "only stores the time.")
      .def(
          "get_bias",
          [](const Bias &self, double) { return to_python(self.get_bias()); },
          py::arg("j2000"),
          "Return the current bias: a float for a one-component model, otherwise an array. j2000 "
          "is not used.")
      .def(
          "apply",
          [](const Bias &self, py::object value, double, py::object) {
            return vector_array(self.apply(to_vector(value, InputShape::Measurement)));
          },
          py::arg("value"), py::arg("dt"), py::arg("rng") = py::none(),
          "Return the biased measurement (1 + scale_factor_error) times value plus the current "
          "bias. value is a 1-D vector with one entry per bias component. dt and rng are not "
          "used.");

  using omni::bias::FixedBias;
  using omni::bias::LinearDrift;
  using omni::bias::RandomWalkBias;
  using omni::bias::ScaleFactorError;
  py::class_<FixedBias, Bias>(module, "FixedBias", "Constant additive sensor bias.")
      .def(py::init<double>(), py::arg("value"),
           "Create a constant bias of value, in sensor output units. A sensor repeats it on every "
           "axis.")
      .def_readonly("value", &FixedBias::value);
  py::class_<LinearDrift, Bias>(module, "LinearDrift",
                                "Additive sensor bias that grows linearly with time.")
      .def(py::init<double, double>(), py::arg("rate"), py::arg("initial_value") = 0.0,
           "Create a bias that starts at initial_value and grows by rate per second, in sensor "
           "output units. A sensor repeats it on every axis.")
      .def_readonly("rate", &LinearDrift::rate)
      .def_readonly("initial_value", &LinearDrift::initial_value);
  py::class_<RandomWalkBias, Bias>(module, "RandomWalkBias", "Additive random-walk sensor bias.")
      .def(py::init<double, double>(), py::arg("standard_deviation"),
           py::arg("initial_value") = 0.0,
           "Create a bias that starts at initial_value and diffuses with standard_deviation per "
           "square root of a second, in sensor output units. A sensor repeats it on every axis.")
      .def_readonly("standard_deviation", &RandomWalkBias::standard_deviation)
      .def_readonly("initial_value", &RandomWalkBias::initial_value);
  py::class_<ScaleFactorError, Bias>(module, "ScaleFactorError",
                                     "Fractional gain error of a sensor: the sensor reads (1 + "
                                     "fraction) times the ideal value.")
      .def(py::init<double>(), py::arg("fraction"),
           "Create the gain error. A fraction of 0.01 is a gain error of 1 percent.")
      .def_readonly("fraction", &ScaleFactorError::fraction);
}
