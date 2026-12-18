#pragma once
// Uncommanded body-fixed force (leak, outgassing) giving the torque r x F about
// the center of mass. Reference: F. L. Markley and J. L. Crassidis,
// Fundamentals of Spacecraft Attitude Determination and Control, Springer,
// 2014, ch. 3, doi:10.1007/978-1-4939-0802-8.
#include "../_geometry.hpp"
#include "../constant_torque_model/constant.hpp"
#include <cstdint>
#include <utility>
namespace omni::dynamics {
/// Return the body-fixed force plus its noise, held over plant step @p tick.
/// @param force Nominal force in body coordinates [N].
/// @param noise_factor 3x3 factor L of the per-step noise covariance [N].
/// @param seed Simulation seed.
/// @param tick Plant step whose draw is used.
/// @param stream Philox stream of this model.
/// @param profile Optional rows of means, lower bounds and upper bounds on noise.
/// @return force plus the shifted, clipped draw in body coordinates [N]; no draw when L is zero.
V body_fixed_force_body(const V &force, const M &noise_factor,
                        std::uint64_t seed, std::uint64_t tick,
                        std::uint32_t stream = disturbance_stream,
                        const M *profile = nullptr);
/// Return the inertial force [N] and the body torque arm x F [N m].
/// @param q Attitude quaternion transforming inertial to body coordinates.
/// @param force Nominal force in body coordinates [N].
/// @param arm Point of application minus the center of mass, body frame [m].
/// @param noise_factor 3x3 factor L of the per-step noise covariance [N].
/// @param seed Simulation seed.
/// @param tick Plant step whose draw is used.
/// @param stream Philox stream of this model.
/// @param profile Optional rows of means, lower bounds and upper bounds on noise.
std::pair<V, V> body_fixed_force(const QuatVector &q, const V &force, const V &arm,
                                 const M &noise_factor, std::uint64_t seed,
                                 std::uint64_t tick,
                                 std::uint32_t stream = disturbance_stream,
                                 const M *profile = nullptr);
} // namespace omni::dynamics
