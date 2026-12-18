#pragma once
#include "../_geometry.hpp"
namespace omni::dynamics {
/// Compute central-field gravity-gradient torque in body coordinates using a precomputed DCM.
V gravity_gradient_with_rot(const V &p, const M &rot, const M &inertia, double mu);

/// Compute central-field gravity-gradient torque in body coordinates [N m].
/// @param p Spacecraft inertial position [m].
/// @param q Attitude quaternion transforming inertial to body coordinates.
/// @param inertia Spacecraft inertia tensor in body coordinates [kg m^2].
/// @param mu Central body gravitational parameter [m^3/s^2].
/// @return Gravity-gradient torque in body coordinates [N m].
V gravity_gradient(const V &p, const QuatVector &q, const M &inertia, double mu);
} // namespace omni::dynamics
