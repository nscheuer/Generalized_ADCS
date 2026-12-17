#include "constant.hpp"
#include "../../helpers/random/philox.hpp"
namespace omni::dynamics {
V constant_torque(const V &torque, const M &noise_factor, std::uint64_t seed,
                  std::uint64_t tick, std::uint32_t stream, const M *profile) {
  if (noise_factor.isZero(0.0)) {
    return torque;
  }
  const auto z = omni::helpers::random::standard_normals(seed, tick, stream, 3);
  V draw = noise_factor * V(z[0], z[1], z[2]);
  if (profile) {
    draw += profile->row(0).transpose();
    draw = draw.cwiseMax(profile->row(1).transpose())
               .cwiseMin(profile->row(2).transpose());
  }
  return torque + draw;
}
} // namespace omni::dynamics
