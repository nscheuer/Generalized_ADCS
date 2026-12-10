#include "reaction_wheel.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

using omni::hardware::reaction_wheel_axis;
using omni::hardware::ReactionWheel;

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)

// True when the callable throws std::invalid_argument with this message.
template <typename Callable>
bool rejects(Callable &&callable, const std::string &message) {
  try {
    callable();
  } catch (const std::invalid_argument &error) {
    return error.what() == message;
  }
  return false;
}

int main() {
  const ReactionWheel wheel({{1.0, 2.0, 3.0}}, {{0.0, 0.0, 1.0}}, 0.04, 0.2,
                            5.0);
  CHECK((wheel.position == ReactionWheel::Vector3{{1.0, 2.0, 3.0}}));
  CHECK((wheel.orientation == ReactionWheel::Vector3{{0.0, 0.0, 1.0}}));
  CHECK(wheel.rotational_inertia == 0.04);
  CHECK(wheel.max_torque == 0.2);
  CHECK(wheel.max_momentum == 5.0);
  CHECK((wheel.misalignment == ReactionWheel::Vector3{{0.0, 0.0, 0.0}}));
  CHECK(wheel.noise == 0.0);
  CHECK(wheel.bias == 0.0);

  const ReactionWheel misaligned({{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, 0.03,
                                 0.1, 2.0, {{0.01, 0.0, -0.01}}, 0.02, -0.01);
  CHECK(
      (misaligned.misalignment == ReactionWheel::Vector3{{0.01, 0.0, -0.01}}));
  CHECK(misaligned.noise == 0.02);
  CHECK(misaligned.bias == -0.01);

  // (3, 0, 4) has length 5; (0, 0, 2) and (0, 0, 0.25) point along +z.
  const ReactionWheel::Vector3 unit = reaction_wheel_axis({{3.0, 0.0, 4.0}});
  CHECK(std::abs(unit[0] - 0.6) <= 1e-16 && unit[1] == 0.0 &&
        std::abs(unit[2] - 0.8) <= 1e-16);
  CHECK((reaction_wheel_axis({{0.0, 0.0, 2.0}}) ==
         ReactionWheel::Vector3{{0.0, 0.0, 1.0}}));
  CHECK((reaction_wheel_axis({{0.0, -0.25, 0.0}}) ==
         ReactionWheel::Vector3{{0.0, -1.0, 0.0}}));
  // The stored orientation is the vector the caller gave.
  const ReactionWheel long_axis({{0.0, 0.0, 0.0}}, {{0.0, 0.0, 2.0}}, 0.04,
                                0.2, 5.0);
  CHECK((long_axis.orientation == ReactionWheel::Vector3{{0.0, 0.0, 2.0}}));

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const std::string axis_error =
      "reaction wheel orientation must be a nonzero finite vector";
  CHECK(rejects([] { reaction_wheel_axis({{0.0, 0.0, 0.0}}); }, axis_error));
  CHECK(rejects([nan] { reaction_wheel_axis({{0.0, nan, 1.0}}); }, axis_error));
  CHECK(rejects([inf] { reaction_wheel_axis({{inf, 0.0, 0.0}}); }, axis_error));

  for (const double bad : {0.0, -1.0, nan, inf}) {
    CHECK(rejects(
        [bad] {
          ReactionWheel({{0.0, 0.0, 0.0}}, {{0.0, 0.0, 1.0}}, bad, 0.2, 5.0);
        },
        "rotational_inertia must be finite and positive"));
    CHECK(rejects(
        [bad] {
          ReactionWheel({{0.0, 0.0, 0.0}}, {{0.0, 0.0, 1.0}}, 0.04, bad, 5.0);
        },
        "max_torque must be finite and positive"));
    CHECK(rejects(
        [bad] {
          ReactionWheel({{0.0, 0.0, 0.0}}, {{0.0, 0.0, 1.0}}, 0.04, 0.2, bad);
        },
        "max_momentum must be finite and positive"));
  }
}
