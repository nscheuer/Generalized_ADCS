#include "coarse_sun_sensor.hpp"
#include "../../../bias/scale_factor_error.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

using omni::hardware::sensors::CoarseSunSensor;

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)

namespace {
const CoarseSunSensor::QuatArray identity{{1, 0, 0, 0}};
CoarseSunSensor make_sensor(CoarseSunSensor::V normal = {{1, 0, 0}},
                            double sensitivity = 2, double limit = 10,
                            double variance = .01, double bias = 0,
                            double fov = 1.0471975511965976,
                            CoarseSunSensor::QuatArray orientation = identity,
                            CoarseSunSensor::QuatArray misalignment = identity) {
  return {{{0, 0, 0}}, orientation, misalignment, normal, sensitivity,
          limit,       variance,    bias,         fov};
}

void cosine_projection_and_frontside() {
  auto s = make_sensor();
  CHECK(std::abs(s.noiseless_biasfree_measurement({{1, 0, 0}}, identity) - 2.) <
        1e-12);
  auto back = make_sensor({{1, 0, 0}}, 2, 10, .01, -.5);
  CHECK(back.noiseless_biasfree_measurement({{-1, 0, 0}}, identity) == 0.);
  CHECK(back.noiseless_biased_measurement({{-1, 0, 0}}, identity) == 0.);

  const double half = std::sqrt(.5);
  const CoarseSunSensor::QuatArray orient{{half, 0, 0, half}};
  const CoarseSunSensor::QuatArray mis{{std::cos(.1), std::sin(.1), 0, 0}};
  auto rotated =
      make_sensor({{0, 1, 0}}, 2, 10, .01, 0, 1.0471975511965976, orient, mis);
  CHECK(std::abs(rotated.noiseless_biasfree_measurement({{1, 0, 0}}, identity) -
                 2 * std::cos(.2)) < 1e-12);
}

void bias_saturation_and_noise() {
  auto s = make_sensor({{1, 0, 0}}, 3, 2, 1e-8, .25);
  CHECK(s.noiseless_biasfree_measurement({{1, 0, 0}}, identity) == 2.);
  CHECK(s.noiseless_biased_measurement({{1, 0, 0}}, identity) == 2.);
  CHECK(s.jacobian_bias() == 1.);
  auto noisy = make_sensor({{1, 0, 0}}, 2, 3, 1e-8);
  noisy.seed = 17;
  const CoarseSunSensor::V sun{{.5, 0, std::sqrt(.75)}};
  for (double value : {noisy.noisy_biasfree_measurement(sun, identity),
                       noisy.noisy_biased_measurement(sun, identity)})
    CHECK(std::isfinite(value) && value >= 0 && value <= 3);
}

void jacobians_availability_and_information() {
  auto s = make_sensor({{0, 1, 0}});
  // At 45 degrees, the angle derivative is k (sun x normal).
  const double h = std::sqrt(.5);
  const CoarseSunSensor::V sun{{0, h, h}};
  const auto jq = s.jacobian_relative_quaternion(sun, identity, identity);
  const auto jm = s.jacobian_relative_mrp(sun, identity, {{0, 0, 0}});
  const auto ja = s.jacobian_relative_angle_vector(sun, identity, {{0, 0, 0}});
  const double expected_q[] = {-4 * h, 0, 0};
  for (int i = 0; i < 3; ++i) {
    CHECK(std::isfinite(jq[i]) && std::isfinite(jm[i]) && std::isfinite(ja[i]));
    CHECK(std::abs(jq[i] - expected_q[i]) < 1e-12);
    CHECK(std::abs(jm[i] - 2 * expected_q[i]) < 1e-12);
    CHECK(std::abs(ja[i] - .5 * expected_q[i]) < 1e-12);
  }
  const auto nonzero_q =
      s.jacobian_relative_quaternion(sun, identity, {{std::cos(.05), std::sin(.05), 0, 0}});
  const auto nonzero_m = s.jacobian_relative_mrp(sun, identity, {{.02, -.03, .01}});
  const auto nonzero_a = s.jacobian_relative_angle_vector(sun, identity, {{.02, -.03, .01}});
  CHECK(nonzero_q[0] != 0. && nonzero_m[0] != 0. && nonzero_a[0] != 0.);
  for (int i = 0; i < 3; ++i)
    CHECK(std::isfinite(nonzero_q[i]) && std::isfinite(nonzero_m[i]) &&
          std::isfinite(nonzero_a[i]));

  auto f = make_sensor({{0, 0, 1}}, 2, 10, .5, 0, .3);
  CHECK(f.availability({{0, 0, 1}}, identity));
  CHECK(!f.availability({{0, 0, 1}}, identity, false));
  CHECK(!f.availability({{0, 0, -1}}, identity));
  CHECK(!f.availability({{std::sin(.5), 0, std::cos(.5)}}, identity));
  const auto info =
      f.fisher_information_matrix({{0, std::sin(.2), std::cos(.2)}}, identity);
  const double expected = 8 * std::sin(.2) * std::sin(.2);
  CHECK(std::abs(info[0][0] - expected) < 1e-12);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      CHECK(std::isfinite(info[i][j]));
      if (i != 0 || j != 0)
        CHECK(std::abs(info[i][j]) < 1e-12);
    }
  const auto zero = f.fisher_information_matrix({{0, 0, 1}}, identity, false);
  for (const auto &row : zero)
    for (double value : row)
      CHECK(value == 0.);
}

void blocked_sun_has_zero_jacobians() {
  auto s = make_sensor({{0, 1, 0}}, 2, 10, .01, 0, .3);
  const double h = std::sqrt(.5);
  const CoarseSunSensor::V sun{{0, h, h}}, zero{};
  CHECK(!s.availability(sun, identity));
  CHECK(s.noiseless_biasfree_measurement(sun, identity) == 0.);
  CHECK(s.jacobian_relative_quaternion(sun, identity, identity) == zero);
  CHECK(s.jacobian_relative_mrp(sun, identity, zero) == zero);
  CHECK(s.jacobian_relative_angle_vector(sun, identity, zero) == zero);
}

void rejects_invalid_configuration() {
  const auto rejects = [](const std::function<void()> &construct) {
    try {
      construct();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  CHECK(rejects([] { make_sensor({{0, 0, 0}}); }));
  CHECK(rejects([] { make_sensor({{1, 0, 0}}, 0); }));
  CHECK(rejects([] { make_sensor({{1, 0, 0}}, 2, 10, .01, 0, 1.6); }));
  CHECK(rejects([] { make_sensor({{1, 0, 0}}, 2, 10, 0); }));
}
void unnormalized_sun_vector_does_not_saturate() {
  auto f = make_sensor({{0, 0, 1}}, 2, 10, .5, 0, .3);
  const double au = 1.496e11;
  const CoarseSunSensor::V unit_in{{0, std::sin(.2), std::cos(.2)}};
  const CoarseSunSensor::V unit_out{{std::sin(.5), 0, std::cos(.5)}};
  const CoarseSunSensor::V sun_in{{au * unit_in[0], au * unit_in[1], au * unit_in[2]}};
  const CoarseSunSensor::V sun_out{{au * unit_out[0], au * unit_out[1], au * unit_out[2]}};
  CHECK(std::abs(f.noiseless_biasfree_measurement(sun_in, identity) -
                 2.0 * std::cos(.2)) < 1e-12);
  CHECK(f.availability(sun_in, identity));
  CHECK(!f.availability(sun_out, identity));
  const auto jac_scaled = f.jacobian_relative_quaternion(sun_in, identity, identity);
  const auto jac_unit = f.jacobian_relative_quaternion(unit_in, identity, identity);
  for (int i = 0; i < 3; ++i)
    CHECK(std::abs(jac_scaled[i] - jac_unit[i]) < 1e-12);
  const auto info_scaled = f.fisher_information_matrix(sun_in, identity);
  const auto info_unit = f.fisher_information_matrix(unit_in, identity);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      CHECK(std::abs(info_scaled[i][j] - info_unit[i][j]) < 1e-12);
}
// Earthshine: k a (R/|r|)^2 max(r_hat . s_hat_earth, 0) max(n . nadir, 0),
// worked by hand (GenADCS 0.2.2's point-Earth model).
constexpr double AU = 1.495978707e11, R_EARTH = 6378137.0, R_SAT = 6878137.0;
const CoarseSunSensor::V position{{R_SAT, 0, 0}};
const CoarseSunSensor::V noon_sun{{AU - R_SAT, 0, 0}};

CoarseSunSensor shine_sensor(CoarseSunSensor::V normal, double sensitivity = .5,
                             double limit = 10, double bias = 0) {
  return {{{0, 0, 0}}, identity, identity, normal,  sensitivity, limit,
          1e-4,        bias,     1.5707963267948966, false,      .3};
}

void earthshine_closed_form_cases() {
  const double ratio = R_EARTH / R_SAT;
  const double noon = .5 * .3 * ratio * ratio;
  CHECK(std::abs(noon - .128984) < 1e-6);
  // Nadir sensor, Sun behind it: earthshine only.
  auto nadir = shine_sensor({{-1, 0, 0}});
  CHECK(nadir.albedo == .3 && nadir.earth_radius == R_EARTH);
  CHECK(nadir.noiseless_biasfree_measurement(noon_sun, identity) == 0.);
  CHECK(std::abs(nadir.noiseless_biasfree_measurement(noon_sun, identity,
                                                      position) -
                 noon) < 1e-14);
  CHECK(std::abs(nadir.earthshine_measurement(noon_sun, identity, position) -
                 noon) < 1e-14);
  // Zenith sensor: the direct term only.
  auto zenith = shine_sensor({{1, 0, 0}});
  CHECK(std::abs(zenith.noiseless_biasfree_measurement(noon_sun, identity,
                                                       position) -
                 .5) < 1e-14);
  // Night side (r_hat . s_hat_earth = -0.1): no earthshine.
  const double y = std::sqrt(.99);
  const CoarseSunSensor::V night{{-.1 * R_SAT, y * R_SAT, 0}};
  const CoarseSunSensor::V night_sun{{AU + .1 * R_SAT, -y * R_SAT, 0}};
  auto facing_night = shine_sensor({{.1, -y, 0}});
  CHECK(facing_night.earthshine_measurement(night_sun, identity, night) == 0.);
  // 0.2.2's 45 deg case: both cosines 1/sqrt(2).
  const double h = std::sqrt(.5);
  const CoarseSunSensor::V sun45{{AU * h - R_SAT, AU * h, 0}};
  auto tilted = shine_sensor({{-1, 1, 0}}, 1.);
  CHECK(std::abs(tilted.earthshine_measurement(sun45, identity, position) -
                 .3 * ratio * ratio * .5) < 1e-14);
  // Twice the radius: a quarter of the earthshine.
  const CoarseSunSensor::V far{{2 * R_SAT, 0, 0}};
  CHECK(std::abs(nadir.earthshine_measurement(noon_sun, identity, position) /
                     nadir.earthshine_measurement({{AU - 2 * R_SAT, 0, 0}},
                                                  identity, far) -
                 4.) < 1e-12);
  // Scale factor and saturation act on the sum.
  auto scaled = shine_sensor({{-1, 0, 0}});
  scaled.set_bias_model(omni::bias::ScaleFactorError(.1));
  CHECK(std::abs(scaled.noiseless_biased_measurement(noon_sun, identity,
                                                     position) -
                 1.1 * noon) < 1e-14);
  auto clipped = shine_sensor({{-1, 0, 0}}, .5, .1);
  CHECK(clipped.noiseless_biasfree_measurement(noon_sun, identity, position) ==
        .1);
}

void earthshine_jacobian_and_validation() {
  // A small rotation about +z tilts nadir (-x) towards -/+y: the extra angle
  // Jacobian is (0, 0, +/- noon / sqrt(2)) for a normal half-way to +y.
  const double ratio = R_EARTH / R_SAT, noon = .5 * .3 * ratio * ratio;
  const double h = std::sqrt(.5);
  auto plain = make_sensor({{-h, h, 0}}, .5);
  auto shine = shine_sensor({{-h, h, 0}});
  const auto base =
      plain.jacobian_relative_angle_vector(noon_sun, identity, {{0, 0, 0}});
  const auto with = shine.jacobian_relative_angle_vector(
      noon_sun, identity, {{0, 0, 0}}, position);
  CHECK(std::abs(with[0] - base[0]) < 1e-15);
  CHECK(std::abs(with[1] - base[1]) < 1e-15);
  CHECK(std::abs(std::abs(with[2] - base[2]) - noon * h) < 1e-14);
  // Facing away from the Earth: unchanged.
  auto away = shine_sensor({{h, -h, 0}});
  const auto away_base = make_sensor({{h, -h, 0}}, .5)
                             .jacobian_relative_quaternion(noon_sun, identity,
                                                           identity);
  const auto away_with = away.jacobian_relative_quaternion(noon_sun, identity,
                                                           identity, position);
  for (int i = 0; i < 3; ++i)
    CHECK(away_with[i] == away_base[i]);

  const auto rejects = [](const std::function<void()> &call) {
    try {
      call();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  CHECK(rejects([] {
    CoarseSunSensor({{0, 0, 0}}, identity, identity, {{1, 0, 0}}, 1, 1, .1, 0,
                    1, false, -.1);
  }));
  CHECK(rejects([] {
    CoarseSunSensor({{0, 0, 0}}, identity, identity, {{1, 0, 0}}, 1, 1, .1, 0,
                    1, false, .3, 0.);
  }));
  CHECK(rejects([&] { shine.set_earthshine(std::nan(""), R_EARTH); }));
  CHECK(shine.albedo == .3);
  CHECK(rejects([&] {
    shine.earthshine_measurement({{1, 0, 0}}, identity, position);
  }));
}
} // namespace

int main() {
  cosine_projection_and_frontside();
  bias_saturation_and_noise();
  jacobians_availability_and_information();
  blocked_sun_has_zero_jacobians();
  rejects_invalid_configuration();
  unnormalized_sun_vector_does_not_saturate();
  earthshine_closed_form_cases();
  earthshine_jacobian_and_validation();
}
