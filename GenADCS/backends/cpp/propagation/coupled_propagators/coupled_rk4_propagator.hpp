#pragma once
#include "_coupled_dynamics.hpp"
namespace omni::propagation {
/// Advance coupled 6-DOF state by one fixed RK4 step.
Vector rk4_step(const Vector &y, double jd, double dt, const Runtime &p);
/// Stage storage kept between steps so that a step does not allocate.
struct RK4Workspace {
  Vector k1, k2, k3, k4, trial;
};
/// Advance @p y in place by one fixed RK4 step. @p y is unchanged if it throws.
void rk4_step(Vector &y, double jd, double dt, const Runtime &p,
              RK4Workspace &w);
}
