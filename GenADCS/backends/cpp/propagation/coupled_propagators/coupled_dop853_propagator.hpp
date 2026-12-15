#pragma once
#include "_coupled_dynamics.hpp"
#include <tuple>
namespace omni::propagation {
/// Perform one DOP853 trial step, returning (candidate, endpoint derivative, error norm).
std::tuple<Vector, Vector, double> dop853_attempt(const Vector &,
                                                  const Vector &, double,
                                                  double, const Runtime &,
                                                  double, const Vector &);
/// Treat a wheel reaching its momentum limit as an event; returns the step
/// limit and may move the wheel onto its limit (updating y and f).
double wheel_saturation_step(Vector &y, Vector &f, double jd,
                             const Runtime &p, double rtol,
                             const Vector &atol);
}
