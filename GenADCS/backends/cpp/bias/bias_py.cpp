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
  py::class_<Bias>(module, "Bias")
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
           py::kw_only(), py::arg("drift_rate") = 0.0, py::arg("scale_factor_error") = 0.0)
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
      .def("copy", &Bias::copy)
      .def("broadcast_to", &Bias::broadcast_to, py::arg("length"),
           py::kw_only(), py::arg("owner") = "sensor")
      .def(
          "process_covariance",
          [](const Bias &self, double dt) {
            return matrix_array(self.process_covariance(dt));
          },
          py::arg("dt") = 1.0)
      .def("process_psd",
           [](const Bias &self) { return matrix_array(self.process_psd()); })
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
          py::arg("elapsed_seconds"),
          py::arg("standard_normal_draw") = py::none(), py::arg("seed") = 0,
          py::arg("stream") = omni::bias::BIAS_STREAM)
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
          py::arg("stream") = omni::bias::BIAS_STREAM)
      .def(
          "get_bias",
          [](const Bias &self, double) { return to_python(self.get_bias()); },
          py::arg("j2000"))
      .def(
          "apply",
          [](const Bias &self, py::object value, double, py::object) {
            return vector_array(self.apply(to_vector(value, InputShape::Measurement)));
          },
          py::arg("value"), py::arg("dt"), py::arg("rng") = py::none());

  using omni::bias::FixedBias;
  using omni::bias::LinearDrift;
  using omni::bias::RandomWalkBias;
  using omni::bias::ScaleFactorError;
  py::class_<FixedBias, Bias>(module, "FixedBias")
      .def(py::init<double>(), py::arg("value"))
      .def_readonly("value", &FixedBias::value);
  py::class_<LinearDrift, Bias>(module, "LinearDrift")
      .def(py::init<double, double>(), py::arg("rate"),
           py::arg("initial_value") = 0.0)
      .def_readonly("rate", &LinearDrift::rate)
      .def_readonly("initial_value", &LinearDrift::initial_value);
  py::class_<RandomWalkBias, Bias>(module, "RandomWalkBias")
      .def(py::init<double, double>(), py::arg("standard_deviation"),
           py::arg("initial_value") = 0.0)
      .def_readonly("standard_deviation", &RandomWalkBias::standard_deviation)
      .def_readonly("initial_value", &RandomWalkBias::initial_value);
  py::class_<ScaleFactorError, Bias>(module, "ScaleFactorError")
      .def(py::init<double>(), py::arg("fraction"))
      .def_readonly("fraction", &ScaleFactorError::fraction);
}
