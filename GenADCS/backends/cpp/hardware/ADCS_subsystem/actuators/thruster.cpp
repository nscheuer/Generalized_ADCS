#include "thruster.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace omni::hardware {
Thruster::Thruster(V position_value, V orientation_value, double thrust_value,
                   double isp_value, V misalignment_value, double noise_value,
                   double bias_value, bool enabled_value)
    : position(std::move(position_value)),
      orientation(std::move(orientation_value)), thrust(thrust_value),
      isp(isp_value), misalignment(std::move(misalignment_value)),
      noise(noise_value), bias(bias_value), enabled(enabled_value) {
  if (!std::isfinite(thrust) || thrust < 0.0) {
    throw std::invalid_argument("thrust must be finite and nonnegative");
  }
  if (!std::isfinite(isp) || isp <= 0.0) {
    throw std::invalid_argument("isp must be finite and positive");
  }
  if (!std::isfinite(noise) || noise < 0.0) {
    throw std::invalid_argument("noise must be finite and nonnegative");
  }
  if (!std::isfinite(bias)) {
    throw std::invalid_argument("bias must be finite");
  }
}

Thruster::V
thruster_direction_with_misalignment(const Thruster::V &orientation,
                                     const Thruster::V &misalignment) {
  const double norm = std::sqrt(orientation[0] * orientation[0] +
                                orientation[1] * orientation[1] +
                                orientation[2] * orientation[2]);
  if (!std::isfinite(norm) || norm <= 0.0) {
    throw std::invalid_argument(
        "thruster orientation must be a nonzero finite vector");
  }
  Thruster::V axis = {orientation[0] / norm, orientation[1] / norm,
                      orientation[2] / norm};
  const double rx = misalignment[0];
  const double ry = misalignment[1];
  const double rz = misalignment[2];
  if (rx == 0.0 && ry == 0.0 && rz == 0.0) {
    return axis;
  }
  const double cx = std::cos(rx), sx = std::sin(rx);
  const double cy = std::cos(ry), sy = std::sin(ry);
  const double cz = std::cos(rz), sz = std::sin(rz);

  // R_x * axis
  const double x1 = axis[0];
  const double y1 = cx * axis[1] - sx * axis[2];
  const double z1 = sx * axis[1] + cx * axis[2];

  // R_y * v1
  const double x2 = cy * x1 + sy * z1;
  const double y2 = y1;
  const double z2 = -sy * x1 + cy * z1;

  // R_z * v2
  const double x3 = cz * x2 - sz * y2;
  const double y3 = sz * x2 + cz * y2;
  const double z3 = z2;

  const double dnorm = std::sqrt(x3 * x3 + y3 * y3 + z3 * z3);
  return {x3 / dnorm, y3 / dnorm, z3 / dnorm};
}
} // namespace omni::hardware
