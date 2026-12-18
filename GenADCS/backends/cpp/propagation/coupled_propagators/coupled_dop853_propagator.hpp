#pragma once
#include "_coupled_dynamics.hpp"
#include <array>
#include <tuple>
namespace omni::propagation {
/// Perform one DOP853 trial step, returning (candidate, endpoint derivative, error norm).
std::tuple<Vector, Vector, double>
dop853_attempt(const Vector &y, const Vector &f, double jd, double h,
               const Runtime &p, double rtol, const Vector &atol);
/// Stage storage kept between steps so that a step does not allocate.
struct DOP853Workspace {
  // Stages 13..15 are used only by the continuous extension.
  std::array<Vector, 16> k;
  Vector trial, next;
};
/// Perform one DOP853 trial step in @p w and return its error norm. w.next
/// holds the candidate and w.k[12] its derivative.
double dop853_attempt(const Vector &y, const Vector &f, double jd, double h,
                      const Runtime &p, double rtol, const Vector &atol,
                      DOP853Workspace &w);
/// Seventh-degree continuous extension of one accepted step. Prepare it
/// once only when at least one output lies strictly inside the step.
class DOP853DenseOutput {
public:
  void prepare(const Vector &y, double jd, double h, const Runtime &p, DOP853Workspace &w);
  Vector sample(const Vector &y, double x, const Runtime &p) const;

private:
  std::array<Vector, 7> coefficients_;
};
/// Treat a wheel reaching its momentum limit as an event; returns the step
/// limit and may move the wheel onto its limit (updating y and f).
double wheel_saturation_step(Vector &y, Vector &f, double jd,
                             const Runtime &p, double rtol,
                             const Vector &atol);
}
