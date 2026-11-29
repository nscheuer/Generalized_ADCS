#pragma once
#include "../_geometry.hpp"
namespace omni::dynamics {
/// Compute combined solar and lunar third-body acceleration in inertial coordinates [m/s^2].
/// @param p Spacecraft inertial position [m].
/// @param sun Sun inertial position [m].
/// @param moon Moon inertial position [m].
/// @param sun_mu Solar gravitational parameter [m^3/s^2].
/// @param moon_mu Lunar gravitational parameter [m^3/s^2].
/// @return Third-body gravitational acceleration in inertial coordinates [m/s^2].
V lunisolar(const V &p, const V &sun, const V &moon, double sun_mu,
            double moon_mu);
}
