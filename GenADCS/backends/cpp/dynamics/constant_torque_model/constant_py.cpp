#include "constant.hpp"
#include <optional>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using omni::dynamics::M;
using omni::dynamics::V;

void bind_constant_torque_model_constant(py::module_ &m) {
  m.attr("DISTURBANCE_STREAM") = omni::dynamics::disturbance_stream;
  m.def(
      "constant_torque",
      [](const V &torque, const M &noise_factor, std::uint64_t seed, std::uint64_t tick,
         std::uint32_t stream, const std::optional<M> &profile) {
        return omni::dynamics::constant_torque(torque, noise_factor, seed, tick, stream,
                                               profile ? &*profile : nullptr);
      },
      py::arg("torque_b"), py::arg("noise_factor_b"), py::arg("seed"), py::arg("tick"),
      py::arg("stream") = omni::dynamics::disturbance_stream, py::arg("profile") = py::none(),
      "Return the torque in body axes (N m) for plant step tick: torque_b plus a noise sample. "
      "noise_factor_b is a 3 x 3 factor of the torque noise covariance (N m): it multiplies "
      "three standard normals drawn for tick from Philox stream stream. The optional profile "
      "rows (mean, lower bound, upper bound) shift and clip the noise. A zero noise_factor_b "
      "returns torque_b without a draw.");
}
