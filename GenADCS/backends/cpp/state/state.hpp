#ifndef ADCS_OMNI_STATE_HPP
#define ADCS_OMNI_STATE_HPP

#include "attitude_state.hpp"
#include "internal_state.hpp"
#include "orbital_state.hpp"

#include <cstddef>
#include <optional>

namespace omni {
/// Composite spacecraft state combining attitude, orbital, and internal states.
struct State {
  /// Spacecraft attitude state.
  AttitudeState attitude;
  /// Spacecraft orbital state.
  OrbitalState orbit;
  /// Internal actuator state.
  InternalState internal;

  /// Construct a composite State from attitude, orbital, and internal states.
  State(const AttitudeState &attitude_value, const OrbitalState &orbit_value,
        const InternalState &internal_value = InternalState{});
  /// Validate that the internal wheel momentum vector matches the expected wheel count.
  void check_wheel_count(const std::optional<std::size_t> &count) const;
};
} // namespace omni

#endif // ADCS_OMNI_STATE_HPP
