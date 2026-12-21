#ifndef GENADCS_HELPERS_RANDOM_PHILOX_HPP
#define GENADCS_HELPERS_RANDOM_PHILOX_HPP

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace omni::helpers::random {
// Philox4x32-10: J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw,
// "Parallel random numbers: as easy as 1, 2, 3", SC '11, 2011,
// doi:10.1145/2063384.2063405.
/// @brief Generate four 32-bit output words for one Philox4x32-10 counter block.
/// @param seed 64-bit seed supplying the two key words.
/// @param tick 64-bit sample tick counter.
/// @param sensor 32-bit stream or sensor identifier.
/// @param block 32-bit block index.
/// @return Four 32-bit pseudo-random words.
std::array<std::uint32_t, 4> philox4x32(std::uint64_t seed, std::uint64_t tick,
                                        std::uint32_t sensor,
                                        std::uint32_t block);
/// @brief Reject boolean seeds.
inline std::uint64_t validate_seed([[maybe_unused]] bool seed) {
  throw std::invalid_argument("seed must be an integer in [0, 2**64)");
}
/// @brief Validate an integral seed and convert it to uint64_t.
template <typename Integer, std::enable_if_t<std::is_integral_v<Integer> &&
                                                 !std::is_same_v<Integer, bool>,
                                             int> = 0>
std::uint64_t validate_seed(Integer seed) {
  if constexpr (std::is_signed_v<Integer>) {
    if (seed < 0)
      throw std::invalid_argument("seed must be an integer in [0, 2**64)");
  }
  return static_cast<std::uint64_t>(seed);
}
/// @brief Validate a floating-point integer-valued seed in [0, 2^64).
template <typename Floating,
          std::enable_if_t<std::is_floating_point_v<Floating>, int> = 0>
std::uint64_t validate_seed(Floating seed) {
  const long double value = static_cast<long double>(seed);
  if (!std::isfinite(value) || value < 0.0L || std::floor(value) != value ||
      value >= 18446744073709551616.0L)
    throw std::invalid_argument("seed must be an integer in [0, 2**64)");
  return static_cast<std::uint64_t>(value);
}
/// @brief Generate standard normal variates from Philox4x32-10 using Box-Muller.
/// @param seed 64-bit seed.
/// @param tick 64-bit sample tick counter.
/// @param sensor 32-bit stream or sensor identifier.
/// @param count Number of standard normal variates to generate.
/// @return Vector of @p count standard normal variates.
std::vector<double> standard_normals(std::uint64_t seed, std::uint64_t tick,
                                     std::uint32_t sensor, std::uint32_t count);
} // namespace omni::helpers::random

#endif
