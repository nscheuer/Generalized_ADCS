#include "autonomous_star_tracker.hpp"
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include <stdexcept>
#include <string>

using omni::hardware::sensors::AutonomousStarTracker;
#define CHECK(c)                                                               \
  do {                                                                         \
    if (!(c))                                                                  \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) + " failed: " #c);     \
  } while (false)
namespace {
const AutonomousStarTracker::Q id{{1, 0, 0, 0}};
AutonomousStarTracker make(AutonomousStarTracker::M noise = {{{1e-8, 0, 0},
                                                              {0, 1e-8, 0},
                                                              {0, 0, 1e-8}}},
                           AutonomousStarTracker::Q o = id,
                           AutonomousStarTracker::Q m = id) {
  return {{{0, 0, 0}}, o, m, 1., noise, {{0, 0, 0}}};
}
AutonomousStarTracker::Q axis(AutonomousStarTracker::V v, double a) {
  double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  return {{std::cos(a / 2), std::sin(a / 2) * v[0] / n,
           std::sin(a / 2) * v[1] / n, std::sin(a / 2) * v[2] / n}};
}
AutonomousStarTracker::Q product(const AutonomousStarTracker::Q &a,
                                 const AutonomousStarTracker::Q &b) {
  return {{a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
           a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
           a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
           a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]}};
}
AutonomousStarTracker::M rotation(const AutonomousStarTracker::Q &q) {
  const auto [w, x, y, z] = q;
  return {
      {{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
       {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
       {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}}};
}
AutonomousStarTracker::M matmul(const AutonomousStarTracker::M &a,
                                const AutonomousStarTracker::M &b) {
  AutonomousStarTracker::M r{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        r[i][j] += a[i][k] * b[k][j];
  return r;
}
AutonomousStarTracker::M transpose(const AutonomousStarTracker::M &a) {
  AutonomousStarTracker::M r{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      r[i][j] = a[j][i];
  return r;
}
void availability() {
  auto s = make();
  s.fov_half_angle = .2;
  CHECK(s.availability());
  CHECK(s.availability(id, std::nullopt, AutonomousStarTracker::V{{1, 0, 0}}));
  CHECK(!s.availability(id, std::nullopt, AutonomousStarTracker::V{{0, 0, 1}}));
  // Earth's center 10 degrees off the boresight at GEO lies inside the
  // 11.5 degree cone but outside the 8.7 degree disk: the cone is Sun-only.
  CHECK(s.availability(id, AutonomousStarTracker::V{{42164000. * std::sin(.1745),
                                                     0., 42164000. * std::cos(.1745)}}));
  s.enabled = false;
  CHECK(!s.availability());
}
void earth_limb_availability() {
  using V = AutonomousStarTracker::V;
  using M = AutonomousStarTracker::M;
  const double pi = std::acos(-1.);
  const double deg = pi / 180.;
  const double radius = 6378137., low = radius + 500000.;
  const auto tracker = [deg](double margin) {
    const M noise{{{1e-8, 0, 0}, {0, 1e-8, 0}, {0, 0, 1e-8}}};
    return AutonomousStarTracker(V{}, id, id, 1., noise, V{}, 20 * deg, false,
                                 margin);
  };
  const auto direction = [deg](double degrees, double distance = 1.) {
    return V{{distance * std::sin(degrees * deg), 0.,
              distance * std::cos(degrees * deg)}};
  };
  const auto limb = tracker(0.);
  const auto near = direction(45, low), far = direction(45, 2 * radius);
  CHECK(AutonomousStarTracker(V{}, id, id, 1.,
                              M{{{1e-8, 0, 0}, {0, 1e-8, 0}, {0, 0, 1e-8}}},
                              V{})
            .earth_limb_margin == 0.);
  // Outside the 20 degree cone but inside the 68 degree disk at 500 km.
  CHECK(!limb.availability(id, near));
  CHECK(limb.availability(AutonomousStarTracker::Q{{0, 1, 0, 0}}, near));
  CHECK(limb.availability(id, far, direction(21)));
  CHECK(!limb.availability(id, far, direction(19)));

  // At two Earth radii the limb is exactly 30 degrees from nadir.
  for (double margin : {0., 5.}) {
    const auto t = tracker(margin * deg);
    for (double offset : {-1e-6, 0., 1e-6}) {
      const auto earth = direction(30 + margin + offset, 2 * radius);
      CHECK(t.availability(id, earth) == (offset > 0));
    }
  }
  const auto wide = tracker(30 * deg);
  CHECK(!wide.availability(id, direction(95, low)));
  CHECK(wide.availability(id, direction(100, low)));
  CHECK(!tracker(pi).availability(id, direction(180, low)));

  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (double distance : {0., 1., radius, inf, nan})
    CHECK(!limb.availability(id, V{{0., 0., -distance}}));
  for (double margin : {-0.01, pi + 0.01, inf, nan}) {
    bool threw = false;
    try {
      tracker(margin);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
  }
}
void mounted_measurement() {
  auto s = make({{{1e-8, 0, 0}, {0, 1e-8, 0}, {0, 0, 1e-8}}},
                axis({{0, 0, 1}}, .3), axis({{1, 0, 0}}, -.2));
  const auto q = axis({{0, 1, 0}}, .5),
             actual = s.noiseless_biasfree_measurement(q);
  const auto expected = product(s.misalignment, product(s.orientation, q));
  for (int i = 0; i < 4; ++i)
    CHECK(std::abs(actual[i] - expected[i]) < 1e-14);
}
void noise_residual_jacobians() {
  auto tiny = make({{{1e-12, 0, 0}, {0, 1e-12, 0}, {0, 0, 1e-12}}});
  const auto q = axis({{1, 2, -1}}, .7),
             measured = tiny.noisy_biasfree_measurement(q);
  double norm = 0;
  for (double x : measured) {
    CHECK(std::isfinite(x));
    norm += x * x;
  }
  CHECK(std::abs(norm - 1) < 1e-14);
  double distance = 0, opposite = 0;
  for (int i = 0; i < 4; ++i) {
    distance += (measured[i] - q[i]) * (measured[i] - q[i]);
    opposite += (measured[i] + q[i]) * (measured[i] + q[i]);
  }
  CHECK(std::sqrt(std::min(distance, opposite)) < 1e-5);
  auto s = make();
  const auto identity_result = s.noiseless_biased_measurement(id),
             noisy = s.noisy_biased_measurement(id);
  for (int i = 0; i < 4; ++i) {
    CHECK(identity_result[i] == id[i]);
    CHECK(std::isfinite(noisy[i]));
  }
  norm = 0;
  for (double x : noisy)
    norm += x * x;
  CHECK(std::abs(norm - 1) < 1e-14);
  const auto zero = s.residual(q, q),
             neg = s.residual({{-q[0], -q[1], -q[2], -q[3]}}, q);
  for (int i = 0; i < 3; ++i) {
    CHECK(std::abs(zero[i]) < 1e-14);
    CHECK(std::abs(neg[i]) < 1e-14);
  }
  const auto delta = AutonomousStarTracker::V{{2e-4, -3e-4, 1e-4}};
  const double angle = std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] +
                                 delta[2] * delta[2]);
  const auto small = s.residual(
      axis({{delta[0] / angle, delta[1] / angle, delta[2] / angle}}, angle),
      id);
  for (int i = 0; i < 3; ++i)
    CHECK(std::abs(small[i] - delta[i]) < 1e-11);
  const auto jq = s.jacobian_relative_quaternion(),
             jm = s.jacobian_relative_mrp({{0, 0, 0}}),
             ja = s.jacobian_relative_angle_vector({{0, 0, 0}});
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      CHECK(jq[i][j] == (i == j ? 2 : 0));
      CHECK(jm[i][j] == (i == j ? 4 : 0));
      CHECK(std::abs(ja[i][j] - (i == j)) < 1e-15);
    }
  const auto away = s.jacobian_relative_angle_vector({{.1, -.2, .05}});
  for (const auto &row : away)
    for (double value : row)
      CHECK(std::isfinite(value));
  const AutonomousStarTracker::V parameters{{.12, -.08, .04}};
  const double step = 1e-6;
  for (int col = 0; col < 3; ++col) {
    auto plus = parameters, minus = parameters;
    plus[col] += step;
    minus[col] -= step;
    const double sp = plus[0] * plus[0] + plus[1] * plus[1] + plus[2] * plus[2],
                 sm = minus[0] * minus[0] + minus[1] * minus[1] +
                      minus[2] * minus[2];
    for (int row = 0; row < 3; ++row) {
      const double fp = 4 * plus[row] / (1 + sp),
                   fm = 4 * minus[row] / (1 + sm);
      const double finite_difference = (fp - fm) / (2 * step);
      CHECK(std::abs(s.jacobian_relative_mrp(parameters)[row][col] -
                     finite_difference) < 1e-9);
    }
  }
}
void information_and_invalid() {
  const auto covariance =
      AutonomousStarTracker::M{{{.2, 0, 0}, {0, .3, 0}, {0, 0, .5}}};
  const auto orientation = axis({{0, 0, 1}}, .4),
             misalignment = axis({{1, 0, 0}}, -.2);
  auto s = make(covariance, orientation, misalignment);
  const auto r = rotation(product(misalignment, orientation));
  const AutonomousStarTracker::M inverse_cov{
      {{5, 0, 0}, {0, 1 / .3, 0}, {0, 0, 2}}};
  const auto expected = matmul(transpose(r), matmul(inverse_cov, r)),
             actual = s.fisher_information_matrix();
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      CHECK(std::abs(actual[i][j] - expected[i][j]) < 1e-12);
  CHECK(s.availability());
  auto disabled = make();
  disabled.enabled = false;
  for (const auto &r0 : disabled.fisher_information_matrix())
    for (double x : r0)
      CHECK(x == 0);
  bool threw = false;
  try {
    AutonomousStarTracker invalid({{0, 0, 0}}, id, id, 1,
                                  {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}},
                                  {{0, 0, 0}}, 0);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}
// Star-field gates. Expected values come from hand geometry: with the
// identity mounting the tracker +Z axis in inertial coordinates is the third
// row of the attitude's active rotation matrix.
AutonomousStarTracker::V tilted(double degrees) {
  // +Z tilted toward +X: an explicit hand rotation about +Y.
  const double a = degrees * std::acos(-1.0) / 180.0;
  return {{std::sin(a), 0.0, std::cos(a)}};
}
std::shared_ptr<const omni::environment::StarCatalogue> five_stars() {
  return std::make_shared<const omni::environment::StarCatalogue>(
      std::vector<AutonomousStarTracker::V>{tilted(0), tilted(2), tilted(4),
                                            tilted(6), tilted(8)},
      std::vector<double>{1, 2, 3, 4, 5});
}
void star_gates() {
  const double deg = std::acos(-1.0) / 180.0;
  auto s = make();
  CHECK(s.min_stars == 0 && s.moon_exclusion_half_angle == 0.0 &&
        !s.star_catalogue && !s.needs_moon());
  const auto b = s.boresight_inertial(axis({{1, 0, 0}}, 30 * deg));
  CHECK(std::abs(b[0]) < 1e-15 && std::abs(b[1] - 0.5) < 1e-15 &&
        std::abs(b[2] - std::sqrt(3.0) / 2) < 1e-15);
  const std::pair<std::size_t, bool> thresholds[] = {
      {4, true}, {5, true}, {6, false}};
  for (const auto &[stars, expected] : thresholds) {
    auto t = make();
    t.set_star_gates(stars, 10 * deg, five_stars(), 0.0);
    CHECK(t.availability(id, std::nullopt, std::nullopt, std::nullopt,
                         std::nullopt) == expected);
  }
  auto narrow = make();
  narrow.set_star_gates(5, 7 * deg, five_stars(), 0.0);
  CHECK(!narrow.availability(id));
  // Earth disc: at 7000 km on -Z the Earth hides +Z (angular radius 65.7 deg).
  auto earth = make();
  earth.set_star_gates(1, 10 * deg, five_stars(), 0.0);
  CHECK(earth.availability(id, std::nullopt, std::nullopt, std::nullopt,
                           AutonomousStarTracker::V{{0, 0, 7.0e6}}));
  CHECK(!earth.availability(id, std::nullopt, std::nullopt, std::nullopt,
                            AutonomousStarTracker::V{{0, 0, -7.0e6}}));
  auto defaults = make();
  defaults.set_star_gates(1, 10 * deg, nullptr, 0.0);
  CHECK(defaults.star_catalogue && defaults.star_catalogue->size() == 30);
  auto moon = make();
  moon.set_star_gates(0, 10 * deg, nullptr, 10 * deg);
  CHECK(moon.needs_moon() && !moon.star_catalogue);
  auto at = [](double degrees) {
    auto v = tilted(degrees);
    for (double &x : v)
      x *= 3.844e8;
    return v;
  };
  CHECK(!moon.availability(id, std::nullopt, std::nullopt, at(9)));
  CHECK(moon.availability(id, std::nullopt, std::nullopt, at(11)));
  CHECK(make().availability(id, std::nullopt, std::nullopt, at(0)));
  bool threw = false;
  try {
    moon.set_star_gates(0, 0.0, nullptr, 0.0);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}
} // namespace
int main() {
  availability();
  earth_limb_availability();
  mounted_measurement();
  noise_residual_jacobians();
  information_and_invalid();
  star_gates();
}
