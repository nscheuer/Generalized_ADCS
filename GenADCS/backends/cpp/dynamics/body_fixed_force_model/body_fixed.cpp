#include "body_fixed.hpp"
namespace omni::dynamics {
V body_fixed_force_body(const V &force, const M &noise_factor,
                        std::uint64_t seed, std::uint64_t tick,
                        std::uint32_t stream, const M *profile) {
  return constant_torque(force, noise_factor, seed, tick, stream, profile);
}
std::pair<V, V> body_fixed_force(const QuatVector &q, const V &force, const V &arm,
                                 const M &noise_factor, std::uint64_t seed,
                                 std::uint64_t tick, std::uint32_t stream,
                                 const M *profile) {
  const V body = body_fixed_force_body(force, noise_factor, seed, tick, stream, profile);
  return {rotation(q).transpose() * body, arm.cross(body)};
}
} // namespace omni::dynamics
