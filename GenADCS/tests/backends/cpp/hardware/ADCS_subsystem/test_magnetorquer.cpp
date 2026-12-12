#include "magnetorquer.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

using omni::hardware::Magnetorquer;
using omni::hardware::magnetorquer_axis;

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
  const Magnetorquer::V position{{1.0, 2.0, 3.0}};
  const Magnetorquer::V orientation{{0.0, 0.0, 1.0}};
  Magnetorquer torquer(position, orientation, 0.25);

  CHECK(torquer.position == position);
  CHECK(torquer.orientation == orientation);
  CHECK(torquer.max_dipole == 0.25);
  CHECK((torquer.misalignment == Magnetorquer::V{{0.0, 0.0, 0.0}}));
  CHECK(torquer.noise == 0.0);
  CHECK(torquer.bias == 0.0);

  torquer.position = {{4.0, 5.0, 6.0}};
  torquer.max_dipole = 0.5;
  torquer.misalignment = {{0.1, 0.0, -0.1}};
  torquer.noise = 0.01;
  torquer.bias = 0.02;
  CHECK((torquer.position == Magnetorquer::V{{4.0, 5.0, 6.0}}));
  CHECK(torquer.max_dipole == 0.5);
  CHECK((torquer.misalignment == Magnetorquer::V{{0.1, 0.0, -0.1}}));
  CHECK(torquer.noise == 0.01);
  CHECK(torquer.bias == 0.02);

  // (0, -3, 4) has length 5; (2, 0, 0) points along +x.
  const Magnetorquer::V unit = magnetorquer_axis({{0.0, -3.0, 4.0}});
  CHECK(unit[0] == 0.0 && std::abs(unit[1] + 0.6) <= 1e-16 &&
        std::abs(unit[2] - 0.8) <= 1e-16);
  CHECK((magnetorquer_axis({{2.0, 0.0, 0.0}}) ==
         Magnetorquer::V{{1.0, 0.0, 0.0}}));

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const std::string axis_error =
      "magnetorquer orientation must be a nonzero finite vector";
  CHECK(rejects([] { magnetorquer_axis({{0.0, 0.0, 0.0}}); }, axis_error));
  CHECK(rejects([nan] { magnetorquer_axis({{0.0, nan, 1.0}}); }, axis_error));
  CHECK(rejects([inf] { magnetorquer_axis({{inf, 0.0, 0.0}}); }, axis_error));

  for (const double bad : {0.0, -1.0, nan, inf}) {
    CHECK(rejects(
        [bad, position, orientation] {
          Magnetorquer(position, orientation, bad);
        },
        "max_dipole must be finite and positive"));
  }
}
