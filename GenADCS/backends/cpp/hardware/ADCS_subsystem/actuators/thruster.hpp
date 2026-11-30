#ifndef ADCS_OMNI_HARDWARE_THRUSTER_HPP
#define ADCS_OMNI_HARDWARE_THRUSTER_HPP

#include <array>

namespace omni::hardware {
struct Thruster {
  using V = std::array<double, 3>;

  Thruster(V position_value, V orientation_value, double thrust_value,
           double isp_value, V misalignment_value = {{0.0, 0.0, 0.0}},
           double noise_value = 0.0, double bias_value = 0.0,
           bool enabled_value = true);

  V position;
  V orientation;
  double thrust;
  double isp;
  V misalignment;
  double noise;
  double bias;
  bool enabled;
};

Thruster::V thruster_direction_with_misalignment(const Thruster::V &orientation,
                                                 const Thruster::V &misalignment);
} // namespace omni::hardware

#endif
