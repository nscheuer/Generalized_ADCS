#pragma once

#include <utility>
#include <vector>

namespace omni::config {
/// @brief Configured force and torque model collections for a simulation.
/// @tparam Force Force model type.
/// @tparam Torque Torque model type (defaults to Force).
template <typename Force, typename Torque = Force> struct BasicDynamicsConfig {
  /// Force model instances.
  std::vector<Force> forces;
  /// Torque model instances.
  std::vector<Torque> torques;

  /// @brief Default constructor.
  BasicDynamicsConfig() = default;
  /// @brief Construct from force and torque model vectors.
  /// @param force_values Vector of force models.
  /// @param torque_values Vector of torque models.
  BasicDynamicsConfig(std::vector<Force> force_values,
                      std::vector<Torque> torque_values)
      : forces(std::move(force_values)), torques(std::move(torque_values)) {}
};

/// @brief Default DynamicsConfig using double-precision values.
using DynamicsConfig = BasicDynamicsConfig<double>;
} // namespace omni::config
