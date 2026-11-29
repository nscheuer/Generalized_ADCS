#pragma once
#include "../native_models.hpp"
namespace omni::environment {
/// @brief Compute solar eclipse state (illumination fraction, umbra, penumbra).
std::tuple<double, bool, bool>
eclipse_state(const Eigen::Vector3d &, const Eigen::Vector3d &, double, double);
}
