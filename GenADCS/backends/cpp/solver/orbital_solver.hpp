#pragma once
#include <utility>

namespace omni::solver {
/// Native solver that owns an orbital propagator and forwards its propagation API.
template <typename Propagator> struct OrbitalSolver {
  Propagator propagator;
  /// Construct an OrbitalSolver owning the given propagator.
  explicit OrbitalSolver(Propagator value) : propagator(std::move(value)) {}
  /// Return the propagator time step in seconds.
  auto dt() const -> decltype(propagator.dt()) { return propagator.dt(); }
  /// Advance the orbital state by one step.
  template <typename... Args> decltype(auto) step(Args &&...args) const {
    return propagator.step(std::forward<Args>(args)...);
  }
  /// Integrate the orbital state over a trajectory.
  template <typename... Args> decltype(auto) integrate(Args &&...args) const {
    return propagator.integrate(std::forward<Args>(args)...);
  }
};
} // namespace omni::solver
