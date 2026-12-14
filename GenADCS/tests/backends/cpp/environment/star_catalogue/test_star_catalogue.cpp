// Native tests of the C++ star catalogue against hand geometry and the
// published Bright Star Catalogue entries.
#include "check.hpp"
#include "environment/star_catalogue/star_catalogue.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

using namespace omni::environment;
using V = StarCatalogue::V;

namespace {
const double DEG = std::acos(-1.0) / 180.0;
V direction(double ra_deg, double dec_deg) {
  const double ra = ra_deg * DEG, dec = dec_deg * DEG;
  return {std::cos(dec) * std::cos(ra), std::cos(dec) * std::sin(ra),
          std::sin(dec)};
}
// +X rotated by angle about +Y toward -Z: an explicit hand rotation.
V rotated(double degrees) {
  const double a = degrees * DEG;
  return {std::cos(a), 0.0, -std::sin(a)};
}
bool close(const V &a, const V &b, double tol) {
  return std::abs(a[0] - b[0]) < tol && std::abs(a[1] - b[1]) < tol &&
         std::abs(a[2] - b[2]) < tol;
}
template <class F> bool throws(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}
} // namespace

int main() {
  // Sorted by (vmag, id) and normalised.
  const StarCatalogue sorted({{2, 0, 0}, {0, 3, 0}, {0, 0, 4}}, {1, -1, 1},
                             {7, 5, 3});
  CHECK((sorted.ids() == std::vector<std::int64_t>{5, 3, 7}));
  CHECK(close(sorted.directions()[0], {0, 1, 0}, 1e-15));
  CHECK(throws([] { StarCatalogue({{0, 0, 0}}, {1}); }));
  CHECK(throws([] { StarCatalogue({{1, 0, 0}}, {}); }));

  // 0.2.2 default table.
  const auto defaults = StarCatalogue::default_catalogue();
  CHECK(defaults.size() == 30 && defaults.ids().front() == 32349 &&
        defaults.names().front() == "Sirius" && defaults.ids().back() == 746);
  CHECK(close(defaults.directions().front(), direction(101.287, -16.716),
              1e-15));

  // Bundled CDS V/50 file: 8,404 stars with Vmag <= 6.5, 9,096 positioned.
  const auto bsc = StarCatalogue::bright_star(6.5);
  CHECK(bsc.size() == 8404);
  CHECK(StarCatalogue::bright_star(std::nullopt).size() == 9096);
  // HR 2491 Sirius 06h45m08.9s -16d42m58s, Vmag -1.46; HR 2326 Canopus next.
  CHECK(bsc.ids()[0] == 2491 && bsc.vmag()[0] == -1.46 && bsc.ids()[1] == 2326);
  CHECK(close(bsc.directions()[0],
              direction(15.0 * (6.0 + 45.0 / 60.0 + 8.9 / 3600.0),
                        -(16.0 + 42.0 / 60.0 + 58.0 / 3600.0)),
              1e-15));
  const auto vega =
      std::find(bsc.ids().begin(), bsc.ids().end(), std::int64_t{7001});
  CHECK(vega != bsc.ids().end() && bsc.vmag()[vega - bsc.ids().begin()] == 0.03);
  CHECK(throws([] { StarCatalogue::bright_star(6.5, "missing.dat"); }));

  // Field of view: stars 0, 4.9 and 5.1 deg from +X with a 5 deg half angle.
  const StarCatalogue fov({rotated(0), rotated(4.9), rotated(5.1)}, {1, 2, 3});
  const V boresight{1, 0, 0}, none{};
  CHECK((fov.visible_stars(boresight, 5 * DEG, none, 6378137.0, none) ==
         std::vector<std::size_t>{0, 1}));
  // Earth: at 7000 km on -X the Earth (radius 65.67 deg) hides +X.
  CHECK(fov.visible_stars(boresight, 5 * DEG, {-7.0e6, 0, 0}, 6378137.0, none)
            .empty());
  // Moon at 384,400 km: disc radius asin(1737.4 / 384400) = 0.259 deg hides
  // a star 0.2 deg away but not one 0.3 deg away.
  const StarCatalogue near({rotated(0.2), rotated(0.3)}, {1, 2});
  const V moon{3.844e8, 0, 0};
  CHECK((near.visible_stars(boresight, 5 * DEG, none, 6378137.0, moon) ==
         std::vector<std::size_t>{1}));
  CHECK(std::abs(disc_cosine(MOON_RADIUS_M, 3.844e8) -
                 std::sqrt(1.0 - std::pow(1737400.0 / 3.844e8, 2))) < 1e-16);
  CHECK(fov.count_visible_stars(boresight, 5 * DEG, none, 6378137.0, none, 1) ==
        1);

  // Sky queries, with an RA box wrapping through zero.
  const StarCatalogue sky(
      {direction(359, 0), direction(1, 10), direction(180, -30)}, {1, 2, 3});
  CHECK((sky.stars_in_region(358 * DEG, 2 * DEG, -5 * DEG, 15 * DEG) ==
         std::vector<std::size_t>{0, 1}));
  CHECK((sky.stars_in_region(358 * DEG, 2 * DEG, -5 * DEG, 5 * DEG) ==
         std::vector<std::size_t>{0}));
  CHECK((sky.stars_in_cone({1, 0, 0}, 11 * DEG) ==
         std::vector<std::size_t>{0, 1}));
  CHECK((sky.stars_in_cone({1, 0, 0}, 11 * DEG, 1.5) ==
         std::vector<std::size_t>{0}));
  CHECK(throws([&] { sky.stars_in_region(0, 1, 0.5, 0.1); }));
  return 0;
}
