#include "coupled_rk4_propagator.hpp"
namespace omni::propagation {
Vector rk4_step(const Vector &y, double jd, double dt, const Runtime &p) {
  Vector out = y;
  RK4Workspace w;
  rk4_step(out, jd, dt, p, w);
  return out;
}
void rk4_step(Vector &y, double jd, double dt, const Runtime &p,
              RK4Workspace &w) {
  constexpr double day = 86400.;
  derivative(y, jd, p, w.k1);
  w.trial = y + dt * 0.5 * w.k1;
  derivative(w.trial, jd + dt * 0.5 / day, p, w.k2);
  w.trial = y + dt * 0.5 * w.k2;
  derivative(w.trial, jd + dt * 0.5 / day, p, w.k3);
  w.trial = y + dt * w.k3;
  derivative(w.trial, jd + dt / day, p, w.k4);
  w.trial = y + (dt / 6.) * (w.k1 + 2 * w.k2 + 2 * w.k3 + w.k4);
  w.trial.segment<4>(0).normalize();
  project(w.trial, p);
  y = w.trial;
}
} // namespace omni::propagation
