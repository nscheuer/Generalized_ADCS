#include "body_fixed.hpp"
#include "../../helpers/random/philox.hpp"
namespace omni::dynamics {
V body_fixed_force_body(const V &force, const M &noise_factor,
                        std::uint64_t seed, std::uint64_t tick,
                        std::uint32_t stream) {
  if (noise_factor.isZero(0.0)) {
    return force;
  }
  const auto z = omni::helpers::random::standard_normals(seed, tick, stream, 3);
  return force + noise_factor * V(z[0], z[1], z[2]);
}
std::pair<V, V> body_fixed_force(const Q &q, const V &force, const V &arm,
                                 const M &noise_factor, std::uint64_t seed,
                                 std::uint64_t tick, std::uint32_t stream) {
  const V body = body_fixed_force_body(force, noise_factor, seed, tick, stream);
  return {rotation(q).transpose() * body, arm.cross(body)};
}
} // namespace omni::dynamics
