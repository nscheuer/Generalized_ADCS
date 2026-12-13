#include "check.hpp"
#include "environment/atmosphere/NRMLSISE00/nrlmsise00.hpp"
#include "environment/atmosphere/atmospheric_model.hpp"
#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <stdexcept>

using namespace omni::environment;

int main() {
  // Upstream fix 20190709. This must be the first model call of the process:
  // before the fix the lower nodes were not filled at exactly 32.5 km, and a
  // first call there returned NaN. Expected value: upstream C release
  // 20190709 compiled on its own (gtd7, total mass density, kg/m^3).
  {
    const std::array<double, 7> no_history{-1, -1, -1, -1, -1, -1, -1};
    const double at_node = nrlmsise_density_geodetic(
        172, 29000.0, 32.5, 60.0, -70.0, 150.0, 150.0, 4.0, false, no_history);
    CHECK(std::abs(at_node / 1.334577126224269e-02 - 1.0) < 1e-12);
  }
  const Eigen::Vector3d position(6'778'137.0, 0.0, 0.0);
  const double epoch = 2458849.5;
  const std::array<double, 7> ap_history{-1, -1, -1, -1, -1, -1, -1};
  const double rho =
      nrlmsise_density(position, epoch, 150.0, 150.0, 4.0, true, ap_history);
  CHECK(std::isfinite(rho) && rho > 1e-13 && rho < 1e-9);
  const double higher =
      nrlmsise_density(Eigen::Vector3d(7'000'000.0, 0.0, 0.0), epoch, 150.0,
                       150.0, 4.0, true, ap_history);
  CHECK(rho > higher && higher > 0.0);
  CHECK(nrlmsise_density(position, epoch, 150.0, 150.0, 4.0, true,
                         ap_history) == rho);

  // Storm-time mode against pymsis 0.13 (NRLMSISE-00 Fortran) from
  // tests/conformance/environment/atmosphere/generate_ap_history_literals.py:
  // a seven-value Ap history replaces daily Ap (here 4) when its first entry
  // is not negative.
  struct ApCase {
    int doy;
    double seconds, lat, lon, altitude;
    std::array<double, 7> history;
    double storm, quiet;
  };
  const std::array<ApCase, 5> ap_cases{{
      {132, 10800.0, -30.0, 150.0, 400.0,
       {271.0, 400.0, 300.0, 207.0, 111.0, 94.0, 12.0},
       1.1284743972606037e-11, 5.505197860078415e-12},
      {132, 66600.0, 60.0, -100.0, 300.0,
       {271.0, 236.0, 179.0, 300.0, 400.0, 180.0, 40.0},
       6.119824091932458e-11, 3.0110934579052895e-11},
      {64, 21600.0, 10.0, -60.0, 550.0,
       {9.0, 4.0, 7.0, 15.0, 27.0, 48.0, 80.0},
       2.5182454862701653e-13, 1.9576563135316472e-13},
      {218, 82800.0, 51.6, 200.0, 400.0,
       {30.0, 2.0, 5.0, 12.0, 39.0, 67.0, 22.0},
       4.681952308488446e-12, 4.2600875084508605e-12},
      {213, 43200.0, -51.6, 20.0, 200.0,
       {100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0},
       3.250863467307852e-10, 2.6397481422968383e-10},
  }};
  for (const auto &c : ap_cases) {
    const double storm = nrlmsise_density_geodetic(
        c.doy, c.seconds, c.altitude, c.lat, c.lon, 150.0, 150.0, 4.0, true,
        c.history);
    const double quiet = nrlmsise_density_geodetic(
        c.doy, c.seconds, c.altitude, c.lat, c.lon, 150.0, 150.0, 4.0, true,
        ap_history);
    // The C port differs from pymsis's Fortran by about 2e-6.
    CHECK(std::abs(storm / c.storm - 1.0) < 1e-5);
    CHECK(std::abs(quiet / c.quiet - 1.0) < 1e-5);
  }
  // The inertial entry point passes the history through as well.
  const Eigen::Vector3d storm_position(2559633.0919012995, 5283741.145451556,
                                       -3376608.813494586);
  CHECK(std::abs(nrlmsise_density(storm_position, 2460441.625, 150.0, 150.0,
                                  4.0, true, ap_cases[0].history) /
                     ap_cases[0].storm -
                 1.0) < 5e-3);

  const Eigen::Vector3d velocity =
      co_rotating_atmosphere_velocity(position, epoch);
  CHECK(std::abs(velocity.x()) < 1e-12);
  CHECK(std::abs(velocity.y() - 7.2921150e-5 * position.x()) < 1e-10);
  CHECK(std::abs(velocity.z()) < 1e-12);
  const Eigen::Vector3d omega(4.0, 5.0, 6.0), p(1.0, 2.0, 3.0);
  CHECK((co_rotating_atmosphere_velocity(p, epoch, omega) - omega.cross(p))
            .norm() < 1e-14);

  bool unimplemented = false;
  try {
    (void)atmospheric_density(position, epoch);
  } catch (const std::logic_error &) {
    unimplemented = true;
  }
  CHECK(unimplemented);
  return 0;
}
