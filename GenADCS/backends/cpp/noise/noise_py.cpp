#include "noise.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
PYBIND11_MODULE(_noise, m) {
  using omni::noise::Noise;
  // Scalars and sequences become 1-D vectors; Noise broadcasts size 1.
  const auto vector = [](const py::object &value) {
    return py::module_::import("numpy")
        .attr("atleast_1d")(
            py::module_::import("numpy").attr("asarray")(value, "float64"))
        .attr("ravel")()
        .cast<Eigen::VectorXd>();
  };
  py::class_<Noise>(m, "Noise")
      .def(py::init([vector](std::optional<Eigen::MatrixXd> covariance,
                             py::object mean, py::object bounds) {
             std::optional<Eigen::VectorXd> mean_value;
             if (!mean.is_none()) {
               mean_value = vector(mean);
             }
             std::optional<Noise::Bounds> bounds_value;
             if (!bounds.is_none()) {
               const py::sequence pair = bounds.cast<py::sequence>();
               if (pair.size() != 2) {
                 throw std::invalid_argument(
                     "bounds must be a (lower, upper) pair");
               }
               bounds_value = Noise::Bounds(vector(pair[0]), vector(pair[1]));
             }
             return Noise(std::move(covariance), std::move(mean_value),
                          std::move(bounds_value));
           }),
           py::arg("covariance") = py::none(), py::arg("mean") = py::none(),
           py::arg("bounds") = py::none())
      .def_readonly("covariance", &Noise::covariance)
      .def_readonly("cholesky_factor", &Noise::cholesky_factor)
      .def_readonly("mean", &Noise::mean)
      .def_readonly("bounds", &Noise::bounds)
      .def_property(
          "seed", [](const Noise &self) { return self.seed; },
          [](Noise &self, const py::object &seed) {
            constexpr auto message = "seed must be an integer in [0, 2**64)";
            if (py::isinstance<py::bool_>(seed) ||
                (!py::isinstance<py::int_>(seed) &&
                 !py::isinstance(seed, py::module_::import("numpy").attr("integer")))) {
              throw py::value_error(message);
            }
            try {
              self.set_seed(seed.cast<std::uint64_t>());
            } catch (const py::cast_error &) {
              throw py::value_error(message);
            }
          },
          "Setting the seed restarts the standalone noise sequence.")
      .def(
          "apply",
          [](Noise &self, const Eigen::VectorXd &value, double dt,
             py::object rng) {
            // Raise NotImplementedError, as Python and Rust do.
            if (!self.cholesky_factor) {
              PyErr_SetString(PyExc_NotImplementedError,
                              "Noise.apply() has no Gaussian covariance. Use "
                              "Noise(covariance=...) for direct sampling.");
              throw py::error_already_set();
            }
            if (rng.is_none()) {
              return self.apply(value, dt);
            }
            if (value.size() != self.cholesky_factor->rows()) {
              throw std::invalid_argument(
                  "value length must match noise covariance");
            }
            Eigen::VectorXd z = rng.attr("standard_normal")(value.size())
                                    .cast<Eigen::VectorXd>();
            return Eigen::VectorXd(value +
                                   self.shape(*self.cholesky_factor * z));
          },
          py::arg("value"), py::arg("dt"), py::arg("rng") = py::none());
}
