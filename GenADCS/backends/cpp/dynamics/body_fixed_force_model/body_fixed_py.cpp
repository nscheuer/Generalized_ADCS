#include "body_fixed.hpp"
#include <optional>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using omni::dynamics::M;
using omni::dynamics::QuatVector;
using omni::dynamics::V;

void bind_body_fixed_force_model_body_fixed(py::module_ &m) {
  m.def(
      "body_fixed_force",
      [](const QuatVector &q, const V &force, const V &arm, const M &noise_factor,
         std::uint64_t seed, std::uint64_t tick, std::uint32_t stream,
         const std::optional<M> &profile) {
        return omni::dynamics::body_fixed_force(q, force, arm, noise_factor, seed, tick, stream,
                                                profile ? &*profile : nullptr);
      },
      py::arg("q_b_from_i"), py::arg("force_b"), py::arg("arm_b"), py::arg("noise_factor_b"),
      py::arg("seed"), py::arg("tick"), py::arg("stream") = omni::dynamics::disturbance_stream,
      py::arg("profile") = py::none(),
      "Return the force in inertial coordinates (N) and its torque in body axes (N m) for a "
      "force fixed in the body. q_b_from_i is the scalar-first quaternion from inertial to body "
      "axes, force_b the nominal force in body axes (N) and arm_b the point of application "
      "relative to the center of mass in body axes (m). noise_factor_b is a 3 x 3 factor of the "
      "force noise covariance (N): it multiplies three standard normals drawn for plant step "
      "tick from Philox stream stream. The optional profile rows (mean, lower bound, upper "
      "bound) shift and clip the noise.");
}
