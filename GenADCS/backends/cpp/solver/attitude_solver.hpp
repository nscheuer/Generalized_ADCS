#pragma once

#include "../propagation/coupled_propagators/_coupled_dynamics.hpp"
#include "../propagation/coupled_propagators/integrate.hpp"
#include "../propagation/attitude_propagators/reference_attitude_propagator.hpp"
#include <Eigen/Dense>
#include <string>
#include <variant>

namespace omni::solver {

/// Configuration for fixed-step RK4 attitude propagation.
struct RK4AttitudeConfiguration {
  double dt;
};

/// Owns a native attitude propagator and forwards solver operations to it.
class AttitudeSolver {
public:
  /// Construct an AttitudeSolver with the given step size in seconds.
  explicit AttitudeSolver(double step_seconds);
  /// Construct an AttitudeSolver with the given step size and mode string.
  AttitudeSolver(double step_seconds, const std::string &mode);
  /// Return the propagator time step in seconds.
  double dt() const noexcept;
  /// Return true if using a reference attitude propagator.
  bool is_reference() const noexcept;
  /// Return the integer mode identifier.
  int mode() const noexcept;

  /// Integrate attitude dynamics using RK4 from initial_julian_date to tf.
  propagation::Trajectory integrate_rk4(
      const propagation::Vector &state, double initial_julian_date, double tf,
      const propagation::Runtime &runtime, std::size_t record_every) const;
  /// Apply the reference attitude profile to a trajectory state matrix.
  void apply_reference(Eigen::Ref<Eigen::MatrixXd> states,
                       const std::vector<double> &times,
                       double initial_julian_date, double mu) const;

private:
  std::variant<RK4AttitudeConfiguration,
               propagation::ReferenceAttitudePropagator>
      propagator_;
};

} // namespace omni::solver
