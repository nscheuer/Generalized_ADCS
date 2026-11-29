#ifndef ADCS_OMNI_ATTITUDE_STATE_HPP
#define ADCS_OMNI_ATTITUDE_STATE_HPP

#include "state_types.hpp"

namespace omni {
/// Spacecraft attitude state consisting of orientation quaternion and angular rates.
struct AttitudeState {
  /// Attitude orientation as a Hamilton quaternion [w, x, y, z].
  Quaternion orientation;
  /// Body angular velocity vector in rad/s.
  Vector3 rates;

  /// Construct an AttitudeState from orientation quaternion and angular rates.
  AttitudeState(const Quaternion &orientation_value,
                const Vector3 &rates_value);
  /// Return the normalized Hamilton quaternion [w, x, y, z].
  Quaternion quaternion_array() const;
};
} // namespace omni

#endif // ADCS_OMNI_ATTITUDE_STATE_HPP
