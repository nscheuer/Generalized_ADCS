#include "constant.hpp"
#include "../../helpers/random/philox.hpp"
namespace omni::dynamics {
V constant_torque(const V &torque, const M &noise_factor, std::uint64_t seed,
                  std::uint64_t tick, std::uint32_t stream) {
  if (noise_factor.isZero(0.0)) {
    return torque;
  }
  const auto z = omni::helpers::random::standard_normals(seed, tick, stream, 3);
  return torque + noise_factor * V(z[0], z[1], z[2]);
}
} // namespace omni::dynamics
