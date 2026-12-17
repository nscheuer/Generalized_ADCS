#include "body_fixed.hpp"
#include <optional>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using omni::dynamics::M;
using omni::dynamics::Q;
using omni::dynamics::V;

void bind_body_fixed_force_model_body_fixed(py::module_ &m) {
  m.def("body_fixed_force",
        [](const Q &q, const V &force, const V &arm, const M &noise_factor,
           std::uint64_t seed, std::uint64_t tick, std::uint32_t stream,
           const std::optional<M> &profile) {
          return omni::dynamics::body_fixed_force(q, force, arm, noise_factor,
                                                  seed, tick, stream,
                                                  profile ? &*profile : nullptr);
        },
        py::arg("q_b_from_i"), py::arg("force_b"), py::arg("arm_b"),
        py::arg("noise_factor_b"), py::arg("seed"), py::arg("tick"),
        py::arg("stream") = omni::dynamics::disturbance_stream,
        py::arg("profile") = py::none());
}
