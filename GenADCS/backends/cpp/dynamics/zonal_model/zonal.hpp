#pragma once
#include "../_geometry.hpp"
namespace omni::dynamics {
/// Compute central plus J2--J6 zonal gravity force in inertial coordinates [N].
/// @param position Spacecraft inertial position [m].
/// @param mass Spacecraft mass [kg].
/// @param epoch Epoch in Julian days.
/// @param mu Central body gravitational parameter [m^3/s^2].
/// @param radius Central body equatorial reference radius [m].
/// @param coefficients Zonal harmonic coefficients [J2, J3, J4, J5, J6].
/// @return Gravitational force in inertial coordinates [N].
V zonal(const V &position, double mass, double epoch, double mu, double radius,
        const Eigen::VectorXd &coefficients);
}
