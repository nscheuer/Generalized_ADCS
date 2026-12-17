#pragma once
#include "../native_models.hpp"
namespace omni::environment {
/// @brief Compute solar eclipse state (illumination fraction, umbra, penumbra).
// Conical umbra/penumbra model with the Sun and the occulting body as spheres:
// Montenbruck and Gill, "Satellite Orbits", Springer, 2000, ch. 3,
// doi:10.1007/978-3-642-58351-3. See docs/source/contributing/citations.rst.
std::tuple<double, bool, bool>
eclipse_state(const Eigen::Vector3d &r, const Eigen::Vector3d &sun,
              double body_radius, double sun_radius);
}
