#pragma once
#include "_coupled_dynamics.hpp"
#include <array>
#include <tuple>
namespace omni::propagation {
/// Perform one DOP853 trial step, returning (candidate, endpoint derivative, error norm).
std::tuple<Vector, Vector, double> dop853_attempt(const Vector &,
                                                  const Vector &, double,
                                                  double, const Runtime &,
                                                  double, const Vector &);
/// Stage storage kept between steps so that a step does not allocate.
struct DOP853Workspace {
  std::array<Vector, 13> k;
  Vector trial, next;
};
/// Perform one DOP853 trial step in @p w and return its error norm. w.next
/// holds the candidate and w.k[12] its derivative.
double dop853_attempt(const Vector &y, const Vector &f, double jd, double h,
                      const Runtime &p, double rtol, const Vector &atol,
                      DOP853Workspace &w);
/// Treat a wheel reaching its momentum limit as an event; returns the step
/// limit and may move the wheel onto its limit (updating y and f).
double wheel_saturation_step(Vector &y, Vector &f, double jd,
                             const Runtime &p, double rtol,
                             const Vector &atol);
}
