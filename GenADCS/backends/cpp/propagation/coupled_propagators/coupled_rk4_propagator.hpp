#pragma once
#include "_coupled_dynamics.hpp"
#include <functional>
namespace omni::propagation {
/// Advance coupled 6-DOF state by one fixed RK4 step.
Vector rk4_step(const Vector &y, double jd, double dt, const Runtime &p);
/// Stage storage reused between steps. Interior events also need a partial state.
struct RK4Workspace {
  Vector k1, k2, k3, k4, trial;
};
/// Position and velocity from an independent orbit at an offset in seconds.
using OrbitSample = Eigen::Matrix<double, 6, 1>;
using OrbitAt = std::function<OrbitSample(double elapsed_s)>;
/// Copy three scalars at a time so an AVX load never spans a Vector3d.
inline OrbitSample orbit_sample(const Eigen::Vector3d &position, const Eigen::Vector3d &velocity) {
  OrbitSample result;
  result << position[0], position[1], position[2], velocity[0], velocity[1], velocity[2];
  return result;
}
/// Advance @p y in place by one fixed RK4 step. @p y is unchanged if it throws.
/// With @p orbit_at, advance attitude only using the supplied orbit at each stage.
void rk4_step(Vector &y, double jd, double dt, const Runtime &p, RK4Workspace &w,
              const OrbitAt &orbit_at = {});
}
