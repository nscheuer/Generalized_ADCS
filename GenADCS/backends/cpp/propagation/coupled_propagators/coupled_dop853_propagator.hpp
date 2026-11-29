#pragma once
#include "_coupled_dynamics.hpp"
#include <tuple>
namespace omni::propagation {
/// Perform one DOP853 trial step, returning (next_state, error_estimate, step_size).
std::tuple<Vector, Vector, double> dop853_attempt(const Vector &,
                                                  const Vector &, double,
                                                  double, const Runtime &,
                                                  double, const Vector &);
}
