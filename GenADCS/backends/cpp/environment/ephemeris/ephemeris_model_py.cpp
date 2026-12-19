#include "atmosphere/atmospheric_model.hpp"
#include "environment.hpp"
#include "gravity/j_gravity_model.hpp"
#include "native_models.hpp"
#include "planetary_body/planetary_body.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <array>
#include <string>
#include <utility>

namespace py = pybind11;
namespace env = omni::environment;

void bind_ephemeris_ephemeris_model(py::module_ &module) {
  module.def("eclipse_state", &env::eclipse_state, py::arg("spacecraft_position_m"),
             py::arg("sun_position_m"), py::arg("occulting_body_radius_m"), py::arg("sun_radius_m"),
             "Return (illumination, in_umbra, in_penumbra) for a spacecraft that a spherical body "
             "can shadow from the Sun. spacecraft_position_m and sun_position_m are positions "
             "from the center of the occulting body in the same axes (m); the two radii are in m. "
             "illumination is the visible fraction of the solar disc from 0 to 1.");
  module.attr("SUN_RADIUS_M") = env::kSunRadiusM;
}
