// The truth sampler adds earthshine to a coarse Sun sensor with an albedo.
// The expected value is the hand formula k a (R/|r|)^2 max(r_hat . s_hat_earth,
// 0) max(n . nadir, 0) (GenADCS 0.2.2's point-Earth model) with the Sun taken
// from the same DE421 ephemeris the sampler reads.
#include "propagation/coupled_propagators/sensor_sampling.hpp"
#include "helpers/math/time/conversions.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omni::propagation;
using omni::hardware::sensors::CoarseSunSensor;

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)

namespace {
constexpr double EPOCH = 2461000.5, R_EARTH = 6378137.0, R_SAT = 6878137.0,
                 ALBEDO = 0.3, SENSITIVITY = 0.5;
const double PI = std::acos(-1.0);

CoarseSunSensor nadir_sensor(const Eigen::Vector3d &nadir, double albedo) {
  return {{{0, 0, 0}},
          {{1, 0, 0, 0}},
          {{1, 0, 0, 0}},
          {{nadir[0], nadir[1], nadir[2]}},
          SENSITIVITY,
          10.0,
          1e-30, // noise of 1e-15 (1 sigma), far below the tolerance
          0.0,
          1.5707963267948966,
          false,
          albedo};
}
void check_constellation_ephemeris() {
  auto shared = std::make_shared<EphemerisCache>();
  Runtime dynamics, sensor, idle, custom;
  dynamics.constellation_ephemeris = shared;
  sensor.constellation_ephemeris = shared;
  idle.constellation_ephemeris = shared;
  custom.constellation_ephemeris = shared;
  idle.initialize_models();
  CHECK(!idle.ephemeris);

  dynamics.third_body = true;
  dynamics.initialize_models();
  CHECK(dynamics.ephemeris);
  const auto sun = nadir_sensor(Eigen::Vector3d::UnitX(), 0.0);
  SensorSampler sampler(sensor, {sun}, EPOCH, 0);
  CHECK(sensor.ephemeris == dynamics.ephemeris);
  CHECK(!idle.ephemeris);

  auto supplied = std::make_shared<const omni::environment::DE421>();
  custom.ephemeris = supplied;
  custom.srp_force = true;
  custom.initialize_models();
  CHECK(custom.ephemeris == supplied);
  CHECK(custom.ephemeris != dynamics.ephemeris);
  CHECK(EphemerisCache().get() != dynamics.ephemeris);

  // A previous successful lookup must never mask another member's bad path.
  idle.ephemeris_path = dynamics.ephemeris->filepath().string() + ".missing";
  bool rejected = false;
  try {
    idle.load_ephemeris();
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  CHECK(rejected);
  CHECK(shared->get() == dynamics.ephemeris);
}
} // namespace

int main() {
  check_constellation_ephemeris();
  Runtime runtime;
  runtime.radius = R_EARTH;
  runtime.ephemeris = std::make_unique<omni::environment::DE421>();
  // Satellite 30 deg from the sub-solar point, Sun behind a nadir sensor.
  const Eigen::Vector3d sun_from_earth =
      1000. * runtime.ephemeris->position(0, omni::time::utc_jd_to_tdb_jd(EPOCH));
  const Eigen::Vector3d s_hat = sun_from_earth.normalized();
  const Eigen::Vector3d side = s_hat.cross(Eigen::Vector3d::UnitZ()).normalized();
  const Eigen::Vector3d r_hat =
      std::cos(PI / 6) * s_hat + std::sin(PI / 6) * side;
  const Eigen::Vector3d nadir = -r_hat;
  std::vector<omni::hardware::Sensor> sensors;
  sensors.emplace_back(nadir_sensor(nadir, ALBEDO));
  sensors.emplace_back(nadir_sensor(nadir, 0.0));
  SensorSampler sampler(runtime, std::move(sensors), EPOCH, 3);
  Vector state = Vector::Zero(13);
  state[0] = 1.0; // identity: body and inertial axes coincide
  state.segment<3>(7) = R_SAT * r_hat;
  auto rows = sampler.allocate(1);
  sampler.sample(state, 0.0, 0, rows, 0);
  const auto &clean = rows["coarse_sun_sensor_clean"];
  const auto &reading = rows["coarse_sun_sensor_reading"];
  const double ratio = R_EARTH / R_SAT;
  const double expected = SENSITIVITY * ALBEDO * ratio * ratio *
                          r_hat.dot(s_hat) * 1.0; // n . nadir = 1
  CHECK(std::abs(expected - 0.12899 * std::cos(PI / 6)) < 1e-5);
  // The Sun is behind the sensor, so the reading is earthshine alone.
  CHECK(std::abs(clean(0, 0) - expected) < 1e-12);
  CHECK(std::abs(reading(0, 0) - expected) < 1e-12);
  // Without earthshine the shaded face has zero direct signal. Only
  // the configured sensor noise (sigma = 1e-15) remains in the reading.
  CHECK(clean(0, 1) == 0.0);
  CHECK(std::abs(reading(0, 1)) < 1e-12);
  // In eclipse both sensors lose their readings, regardless of albedo.
  state.segment<3>(7) = -R_SAT * s_hat;
  auto dark = sampler.allocate(1);
  sampler.sample(state, 1.0, 1, dark, 0);
  for (int i = 0; i < 2; ++i) {
    CHECK(std::isnan(dark["coarse_sun_sensor_clean"](0, i)));
    CHECK(std::isnan(dark["coarse_sun_sensor_reading"](0, i)));
  }
}
