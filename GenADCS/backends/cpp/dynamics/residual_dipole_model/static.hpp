#pragma once
#include "../_geometry.hpp"
namespace omni::dynamics {
/// Compute residual magnetic dipole torque in body coordinates [N m].
/// @param dipole Residual magnetic dipole moment in body coordinates [A m^2].
/// @param field Ambient magnetic field in inertial coordinates [T].
/// @param q Attitude quaternion transforming inertial to body coordinates.
/// @return Magnetic dipole torque in body coordinates [N m].
V residual_dipole(const V &dipole, const V &field, const QuatVector &q);
}
