#pragma once

#include "../coupled_propagators/coupled_rk4_propagator.hpp"
#include "../coupled_propagators/integrate.hpp"

namespace omni::propagation {

/// Advance attitude and wheel states by one fixed RK4 step with the orbit
/// frozen at the input state.
Vector rk4_attitude_step(const Vector &state, double julian_date,
                         double step_seconds, const Runtime &runtime);
/// Advance attitude and wheel states by one fixed RK4 step with the orbit
/// given at the stage times: stage 1 uses the orbit in ``state``, stages 2
/// and 3 the orbit at half the step and stage 4 the orbit at the full step.
/// For interior wheel events the optional sampler gives the orbit at any
/// offset within the step. Otherwise interpolate the three supplied samples.
/// The result keeps the orbit of ``state``.
Vector rk4_attitude_step_on_orbit(const Vector &state, double julian_date, double step_seconds,
                                  const Runtime &runtime, const Eigen::Vector3d &mid_position,
                                  const Eigen::Vector3d &mid_velocity,
                                  const Eigen::Vector3d &end_position,
                                  const Eigen::Vector3d &end_velocity, const OrbitAt &sample = {});
/// Integrate attitude-only dynamics with fixed-step RK4.
Trajectory integrate_attitude_rk4(Vector state, double julian_date,
                                  double step_seconds, double final_seconds,
                                  const Runtime &runtime,
                                  std::size_t record_every = 1);

} // namespace omni::propagation
