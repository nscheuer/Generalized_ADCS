#pragma once
#include "_coupled_dynamics.hpp"
namespace omni::propagation {
/// Advance coupled 6-DOF state by one fixed RK4 step.
Vector rk4_step(const Vector &, double, double, const Runtime &);
}
