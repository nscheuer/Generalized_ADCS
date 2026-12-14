#include "sensor_sampling.hpp"
#include "../../dynamics/third_body_model/lunisolar.hpp"
#include "../../environment/gravity/j_gravity_model.hpp"
#include "../../helpers/math/time/conversions.hpp"
#include "../../helpers/math/time/time_grid.hpp"
#include "../../helpers/random/philox.hpp"
#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>
namespace omni::propagation {
namespace {
using namespace omni::hardware::sensors;
using V = std::array<double, 3>;
V array(const Eigen::Vector3d &v) { return {v[0], v[1], v[2]}; }
const char *names[] = {"gyroscope",
                       "magnetometer",
                       "accelerometer",
                       "coarse_sun_sensor",
                       "fine_sun_sensor",
                       "fine_earth_sensor",
                       "gnss",
                       "autonomous_star_tracker"};
const int widths[] = {3, 3, 3, 1, 2, 2, 6, 4};
} // namespace
SensorSampler::SensorSampler(Runtime &runtime,
    std::vector<omni::hardware::Sensor> devices, double initial_epoch,
    std::uint64_t random_seed)
    : r(runtime), sensors(std::move(devices)), epoch(initial_epoch), seed(random_seed) {
  for (auto &sensor : sensors) {
    auto kind = sensor.index();
    offsets.push_back(counts[kind]);
    counts[kind] += widths[kind];
  }
  need_sun = counts[3] || counts[4] || counts[7];
  // The Moon is looked up only when a star tracker gates on it or on stars.
  for (auto &sensor : sensors) {
    if (auto *tracker = std::get_if<AutonomousStarTracker>(&sensor)) {
      if (tracker->use_environment_catalogue && r.star_catalogue) {
        tracker->star_catalogue = r.star_catalogue;
      }
      need_moon = need_moon || tracker->needs_moon();
    }
  }
  if (need_sun && !r.ephemeris) {
    r.ephemeris = std::make_unique<omni::environment::DE421>();
  }
  if (counts[1] && !r.igrf && !r.chaos && !r.wmm) {
    if (r.magnetic_kind == 1) {
      r.igrf = std::make_unique<omni::environment::IGRF14>();
    } else if (r.magnetic_kind == 2) {
      r.chaos = std::make_unique<omni::environment::CHAOS8>(
          r.magnetic_include_static);
    } else if (r.magnetic_kind == 3) {
      r.wmm = std::make_unique<omni::environment::WMM>();
    } else {
      throw std::invalid_argument("magnetometer requires a magnetic model");
    }
  }
}
SampleRows SensorSampler::allocate(Eigen::Index rows) const {
  std::map<std::string, Eigen::MatrixXd> result;
  for (int k = 0; k < 8; ++k) {
    for (auto suffix : {"_clean", "_reading"}) {
      result[std::string(names[k]) + suffix] = Eigen::MatrixXd::Constant(
          rows, counts[k], std::numeric_limits<double>::quiet_NaN());
    }
  }
  return result;
}
void SensorSampler::sample(const Vector &y, double time, std::uint64_t tick,
                           SampleRows &result, Eigen::Index row) {
  // Truth bias models advance once per sample, also while a sensor is
  // disabled or occulted. The first sample keeps the initial bias. The draw
  // for sensor i is keyed (seed, tick, BIAS_STREAM + i), as in Python and Rust.
  if (!sampled) {
    sampled = true;
    previous_time = time;
  } else if (time > previous_time) {
    for (std::size_t i = 0; i < sensors.size(); ++i) {
      std::visit(
          [&](auto &s) {
            using T = std::decay_t<decltype(s)>;
            if constexpr (!std::is_same_v<T, AutonomousStarTracker>) {
              if (s.bias_model.varies()) {
                const auto draw = omni::helpers::random::standard_normals(
                    seed, tick,
                    omni::bias::BIAS_STREAM + static_cast<std::uint32_t>(i),
                    static_cast<std::uint32_t>(s.bias_model.bias().size()));
                s.advance_bias(time - previous_time, &draw);
              }
            }
          },
          sensors[i]);
    }
    previous_time = time;
  }
  double jd = epoch + time / 86400.;
  std::array<double, 4> q{y[0], y[1], y[2], y[3]};
  V w = array(y.segment<3>(4)), pos = array(y.segment<3>(7)),
    vel = array(y.segment<3>(10));
  V earth{-pos[0], -pos[1], -pos[2]}, sun{}, sun_dir{}, field{}, acceleration{},
      gravity{};
  bool visible = false;
  std::optional<V> moon;
  if (need_moon) {
    const Eigen::Vector3d moon_vec =
        1000. * r.ephemeris->position(2, omni::time::utc_jd_to_tdb_jd(jd)) -
        y.segment<3>(7);
    moon = array(moon_vec);
  }
  if (need_sun) {
    Eigen::Vector3d sp =
        1000. * r.ephemeris->position(0, omni::time::utc_jd_to_tdb_jd(jd));
    const Eigen::Vector3d sun_vec = sp - y.segment<3>(7);
    sun = array(sun_vec);
    const double sun_norm = sun_vec.norm();
    if (sun_norm > 0.0) {
      sun_dir = array(sun_vec / sun_norm);
    }
    visible = std::get<0>(omni::environment::eclipse_state(
                  y.segment<3>(7), sp, r.radius, omni::environment::kSunRadiusM)) > 0;
  }
  if (counts[1]) {
    field =
        array(r.igrf    ? r.igrf->field_inertial_tesla(y.segment<3>(7), jd)
              : r.chaos ? r.chaos->field_inertial_tesla(y.segment<3>(7), jd)
                        : r.wmm->field_inertial_tesla(y.segment<3>(7), jd));
  }
  if (counts[2]) {
    acceleration = array(derivative(y, jd, r).segment<3>(10));
    gravity = array(omni::environment::gravity_acceleration_inertial_m_s2(
        y.segment<3>(7), jd, r.mu, r.radius, r.zonals));
    if (r.third_body) {
      // Lunisolar attraction is gravitational: a free-falling accelerometer
      // does not sense it, so it joins the gravity that is subtracted.
      const double tdb = omni::time::utc_jd_to_tdb_jd(jd);
      const Eigen::Vector3d third = omni::dynamics::lunisolar(
          y.segment<3>(7), 1000. * r.ephemeris->position(0, tdb),
          1000. * r.ephemeris->position(2, tdb), 1.32712440018e20,
          4.902800076e12);
      gravity = {gravity[0] + third[0], gravity[1] + third[1],
                 gravity[2] + third[2]};
    }
  }
  for (std::size_t i = 0; i < sensors.size(); ++i) {
    std::visit(
        [&](auto &s) {
          using T = std::decay_t<decltype(s)>;
          if (!s.enabled) {
            return;
          }
          // Noise of sensor i at this tick is Philox(seed; tick, i, block),
          // as in Python and Rust.
          s.seed = seed;
          s.random_stream = static_cast<std::uint32_t>(i);
          s.random_tick = static_cast<std::uint64_t>(tick);
          auto store = [&](const auto &a, const auto &b) {
            auto &clean =
                result[std::string(names[sensors[i].index()]) + "_clean"];
            auto &reading =
                result[std::string(names[sensors[i].index()]) + "_reading"];
            for (std::size_t j = 0; j < a.size(); ++j) {
              clean(row, offsets[i] + j) = a[j];
              reading(row, offsets[i] + j) = b[j];
            }
          };
          if constexpr (std::is_same_v<T, Gyroscope>) {
            store(s.noiseless_biasfree_measurement(w),
                  s.noisy_biased_measurement(w));
          } else if constexpr (std::is_same_v<T, Magnetometer>) {
            store(s.noiseless_biasfree_measurement(field, q),
                  s.noisy_biased_measurement(field, q));
          } else if constexpr (std::is_same_v<T, Accelerometer>) {
            store(s.noiseless_biasfree_measurement(acceleration, gravity, q),
                  s.noisy_biased_measurement(acceleration, gravity, q));
          } else if constexpr (std::is_same_v<T, GNSS>) {
            store(s.noiseless_biasfree_measurement(pos, vel),
                  s.noisy_biased_measurement(pos, vel));
          } else if constexpr (std::is_same_v<T, AutonomousStarTracker>) {
            if (s.availability(q, earth, sun, moon, pos)) {
              store(s.noiseless_biasfree_measurement(q),
                    s.noisy_biased_measurement(q));
            }
          } else if constexpr (std::is_same_v<T, CoarseSunSensor>) {
            if (s.albedo > 0.0) {
              // Earthshine reaches a sensor whatever the Sun's angle, so
              // gate on illumination only, as Python and Rust do.
              if (visible) {
                store(std::array<double, 1>{
                          s.noiseless_biasfree_measurement(sun, q, pos)},
                      std::array<double, 1>{
                          s.noisy_biased_measurement(sun, q, pos)});
              }
            } else if (s.availability(sun_dir, q, visible)) {
              store(
                  std::array<double, 1>{
                      s.noiseless_biasfree_measurement(sun_dir, q)},
                  std::array<double, 1>{s.noisy_biased_measurement(sun_dir, q)});
            }
          } else {
            const auto &direction =
                std::is_same_v<T, FineEarthSensor> ? earth : sun;
            if (s.availability(direction, q,
                               std::is_same_v<T, FineEarthSensor> ||
                                   visible)) {
              store(s.noiseless_biasfree_measurement(direction, q),
                    s.noisy_biased_measurement(direction, q));
            }
          }
        },
        sensors[i]);
  }
}
void SensorSampler::set_enabled(const std::vector<bool> &enabled) {
  for (std::size_t i = 0; i < sensors.size() && i < enabled.size(); ++i) {
    std::visit([&](auto &device) { device.enabled = enabled[i]; }, sensors[i]);
  }
}

SampleRows sample_sensors(const Vector &times, const Eigen::MatrixXd &states,
    double epoch, double interval, Runtime &r,
    std::vector<omni::hardware::Sensor> sensors, std::uint64_t seed) {
  if (!std::isfinite(interval) || interval <= 0 || states.rows() != times.size() || states.cols() < 13)
    throw std::invalid_argument("invalid sensor sample trajectory or interval");
  SensorSampler sampler(r, std::move(sensors), epoch, seed);
  auto result = sampler.allocate(times.size());
  for (Eigen::Index row = 0; row < times.size(); ++row) {
    const double tick = std::round(times[row] / interval);
    if (!matches_tick(times[row], tick, interval)) continue;
    sampler.sample(states.row(row).transpose(), times[row],
                   static_cast<std::uint64_t>(tick), result, row);
  }
  return result;
}
} // namespace omni::propagation
