#include "lunisolar.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using omni::dynamics::M;
using omni::dynamics::QuatVector;
using omni::dynamics::V;

void bind_third_body_model_lunisolar(py::module_ &m) {
  m.def(
      "lunisolar_acceleration",
      [](const V &p, const V &sun, const V &moon, double sun_mu, double moon_mu) {
        return omni::dynamics::lunisolar(p, sun, moon, sun_mu, moon_mu);
      },
      py::arg("position_i"), py::arg("sun_position_i"), py::arg("moon_position_i"),
      py::arg("sun_mu"), py::arg("moon_mu"),
      "Return the combined third-body acceleration of the Sun and the Moon in inertial "
      "coordinates (m/s^2), including the indirect term for the acceleration of the "
      "Earth-centered origin. position_i, sun_position_i and moon_position_i are Earth-centered "
      "inertial positions (m). sun_mu and moon_mu are gravitational parameters (m^3/s^2).");
}
