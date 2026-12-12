#ifndef ADCS_OMNI_HARDWARE_MAGNETORQUER_HPP
#define ADCS_OMNI_HARDWARE_MAGNETORQUER_HPP

#include <array>

namespace omni::hardware {
struct Magnetorquer {
  using V = std::array<double, 3>;

  Magnetorquer(V position_value, V orientation_value, double max_dipole_value,
               V misalignment_value = {{0.0, 0.0, 0.0}},
               double noise_value = 0.0, double bias_value = 0.0,
               bool enabled_value = true);

  V position;
  V orientation;
  double max_dipole;
  V misalignment;
  double noise;
  double bias;
  bool enabled;
};

/// Unit dipole axis of a magnetorquer orientation; throws if it is zero or not
/// finite.
Magnetorquer::V magnetorquer_axis(const Magnetorquer::V &orientation);
} // namespace omni::hardware

#endif
