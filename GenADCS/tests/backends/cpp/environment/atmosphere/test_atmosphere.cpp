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
