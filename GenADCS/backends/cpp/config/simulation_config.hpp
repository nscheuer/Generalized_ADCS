#pragma once

#include <string>

namespace omni::config {

/// @brief Top-level simulation configuration specifying the execution backend.
class SimulationConfig {
public:
  /// @brief Construct a SimulationConfig with the given backend name.
  /// @param backend Backend identifier ("Python", "C", "Rust", or "JAX").
  explicit SimulationConfig(std::string backend = "Python");

  /// @brief Get the configured backend name.
  /// @return Reference to the backend identifier string.
  const std::string &backend() const noexcept { return backend_; }

private:
  std::string backend_;
};

} // namespace omni::config
