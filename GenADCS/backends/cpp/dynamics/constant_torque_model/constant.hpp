#pragma once
// Constant body-frame torque with optional per-step Gaussian noise. The torque
// enters Euler's equation. Reference: F. L. Markley and J. L. Crassidis,
// Fundamentals of Spacecraft Attitude Determination and Control, Springer,
// 2014, ch. 3, doi:10.1007/978-1-4939-0802-8.
#include "../_geometry.hpp"
#include <cstdint>
namespace omni::dynamics {
/// First Philox stream of the constant-torque and body-fixed force models.
/// Model k (body-fixed forces first, then constant torques) uses
/// disturbance_stream + k.
constexpr std::uint32_t disturbance_stream = 0x60000000u;
/// Return the constant torque plus its noise, held over plant step @p tick.
/// @param torque Nominal torque in body coordinates [N m].
/// @param noise_factor 3x3 factor L of the per-step noise covariance [N m].
/// @param seed Simulation seed.
/// @param tick Plant step whose draw is returned.
/// @param stream Philox stream of this model.
/// @param profile Optional rows of means, lower bounds and upper bounds on noise.
/// @return torque plus the shifted, clipped draw in body coordinates [N m]; no draw when L is zero.
V constant_torque(const V &torque, const M &noise_factor, std::uint64_t seed,
                  std::uint64_t tick, std::uint32_t stream = disturbance_stream,
                  const M *profile = nullptr);
} // namespace omni::dynamics
