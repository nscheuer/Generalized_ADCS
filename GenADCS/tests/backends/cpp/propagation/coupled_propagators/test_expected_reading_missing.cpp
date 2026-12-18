// Fine Sun/Earth sensors: the "reading expected" kernels and the sampler's
// count of consecutive ticks on which an expected reading is missing.
// References are closed forms; the general-geometry spread is a numpy finite
// difference of the atan2 angle model (200000 Monte Carlo draws of the error
// give 0.03018 and 0.02229 rad).
#include "hardware/ADCS_subsystem/sensors/kernels.hpp"
#include "propagation/attitude_propagators/simulation_sampling.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omni::propagation;
namespace kernels = omni::hardware::sensors::kernels;
using kernels::M;
using kernels::QuatArray;
using kernels::V;
using omni::hardware::estimator::AttitudeEKF;
using omni::hardware::estimator::AttitudeMEKF;
using omni::hardware::sensors::FineEarthSensor;
using omni::hardware::sensors::Gyroscope;

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)

namespace {
const double PI = std::acos(-1.0);
const double DEG = PI / 180.0;
const QuatArray IDENTITY{{1, 0, 0, 0}};
// Sensor z along body +x.
const QuatArray MOUNT{{std::cos(PI / 4), 0, -std::sin(PI / 4), 0}};
const double FOV = 30.0 * DEG;
const double SIGMA = 0.01; // attitude 1-sigma per axis, rad (0.57 deg)
constexpr int TICKS = 20;

QuatArray axis_angle(const V &axis, double angle) {
  const double n =
      std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
  const double k = std::sin(angle / 2) / n;
  return {{std::cos(angle / 2), axis[0] * k, axis[1] * k, axis[2] * k}};
}

void test_spread_closed_forms() {
  // On boresight a rotation about body y moves the first angle and a
  // rotation about body x the second; a rotation about z moves neither.
  auto sigma = kernels::fine_direction_angle_sigma(
      {{0, 0, 1}}, IDENTITY, IDENTITY, IDENTITY,
      {{{{4e-4, 0, 0}}, {{0, 9e-4, 0}}, {{0, 0, 1}}}});
  CHECK(std::abs(sigma[0] - 0.03) < 1e-14);
  CHECK(std::abs(sigma[1] - 0.02) < 1e-14);
  // Target at angle a from boresight in the x-z plane:
  // var0 = Pyy, var1 = Pxx + Pzz tan(a)^2 - 2 Pxz tan(a).
  const M p{{{{4e-4, 1e-4, -5e-5}}, {{1e-4, 9e-4, 2e-4}}, {{-5e-5, 2e-4, 2.5e-4}}}};
  const double a = 0.4, t = std::tan(a);
  sigma = kernels::fine_direction_angle_sigma(
      {{7.0e6 * std::sin(a), 0, 7.0e6 * std::cos(a)}}, IDENTITY, IDENTITY,
      IDENTITY, p);
  CHECK(std::abs(sigma[0] - std::sqrt(p[1][1])) < 1e-14);
  CHECK(std::abs(sigma[1] -
                 std::sqrt(p[0][0] + p[2][2] * t * t - 2 * p[0][2] * t)) <
        1e-14);
  // General mounting, attitude and direction: finite-difference reference.
  sigma = kernels::fine_direction_angle_sigma(
      {{0.2, -0.1, 0.97}}, axis_angle({{0, 0, 1}}, 0.3),
      axis_angle({{0, 1, 0}}, 0.2), axis_angle({{1, 0, 0}}, -0.1), p);
  CHECK(std::abs(sigma[0] - 0.03020828) < 1e-7);
  CHECK(std::abs(sigma[1] - 0.02237417) < 1e-7);
}

bool expected_at(double off_deg, double sigma_deg, bool enabled = true,
                 bool visible = true) {
  const double a = off_deg * DEG, s = sigma_deg * DEG;
  return kernels::fine_direction_expected(
      {{std::sin(a), 0, std::cos(a)}}, IDENTITY, IDENTITY, IDENTITY,
      {{FOV, FOV}}, {{{{0, 0, 0}}, {{0, s * s, 0}}, {{0, 0, 0}}}}, 3.0,
      enabled, visible);
}

void test_expected_margin() {
  // 20 deg off boresight, 30 deg half-angle, margin 3 sigma:
  // 20 + 3 * 3.3 = 29.9 is inside, 20 + 3 * 3.4 = 30.2 is not.
  CHECK(expected_at(20, 0.0));
  CHECK(expected_at(20, 3.3));
  CHECK(!expected_at(20, 3.4));
  CHECK(!expected_at(20, 3.3, false, true)); // sensor off
  CHECK(!expected_at(20, 3.3, true, false)); // eclipse
  CHECK(!expected_at(40, 0.0));              // outside the field of view
  CHECK(!expected_at(180, 0.0));             // behind the sensor
  const M p{{{{1e-4, 0, 0}}, {{0, 1e-4, 0}}, {{0, 0, 1e-4}}}};
  CHECK(!kernels::fine_direction_expected({{0, 0, 0}}, IDENTITY, IDENTITY,
                                          IDENTITY, {{FOV, FOV}}, p, 3.0, true,
                                          true));
  // Each axis has its own limit: 20 deg passes 30 deg but not 10 deg.
  CHECK(kernels::fine_direction_expected(
      {{std::sin(20 * DEG), 0, std::cos(20 * DEG)}}, IDENTITY, IDENTITY,
      IDENTITY, {{FOV, 10 * DEG}}, p, 3.0, true, true));
  CHECK(!kernels::fine_direction_expected(
      {{0, std::sin(20 * DEG), std::cos(20 * DEG)}}, IDENTITY, IDENTITY,
      IDENTITY, {{FOV, 10 * DEG}}, p, 3.0, true, true));
}

// Attitude that puts nadir (inertial -x) `off` rad from the boresight (body
// +x), turned about body y.
Eigen::Vector4d pointing(double off) {
  const Eigen::Quaterniond turn(Eigen::AngleAxisd(off, Eigen::Vector3d::UnitY()));
  const Eigen::Quaterniond q = turn * Eigen::Quaterniond(0, 0, 0, 1);
  return {q.w(), q.x(), q.y(), q.z()};
}

std::vector<omni::hardware::Sensor> devices() {
  std::vector<omni::hardware::Sensor> sensors;
  sensors.emplace_back(Gyroscope(
      {{0, 0, 0}}, IDENTITY, IDENTITY, 10.0,
      {{{{1e-12, 0, 0}}, {{0, 1e-12, 0}}, {{0, 0, 1e-12}}}}, {{0, 0, 0}}));
  sensors.emplace_back(FineEarthSensor({{0, 0, 0}}, MOUNT, IDENTITY,
                                       {{{{1e-8, 0}}, {{0, 1e-8}}}}, {{0, 0}},
                                       {{FOV, FOV}}));
  return sensors;
}

Vector truth_state(double off) {
  Vector state = Vector::Zero(13);
  state.head<4>() = pointing(off);
  state[7] = 6878137.0;
  state[11] = 7612.6;
  return state;
}

// Counts over TICKS + 1 ticks. Truth and estimate have nadir `truth_deg` and
// `estimate_deg` off boresight; from tick `jump` on the truth is at
// `later_deg`, and the fine sensor is switched off from tick `off_from` on.
std::vector<double> run(double truth_deg, double estimate_deg, bool ekf = false,
                        int jump = -1, double later_deg = 0.0,
                        int off_from = -1) {
  Runtime runtime;
  const Eigen::Vector4d q = pointing(estimate_deg * DEG);
  Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(6, 6);
  covariance.diagonal() << SIGMA * SIGMA, SIGMA * SIGMA, SIGMA * SIGMA, 1e-8,
      1e-8, 1e-8;
  std::unique_ptr<omni::hardware::estimator::AttitudeEstimator> estimator;
  if (ekf) {
    // The EKF carries the covariance of the quaternion itself. For
    // q' = Exp(e) q the lift dq/de has rows -v/2 and (w I - [v x])/2.
    Eigen::Matrix<double, 4, 3> lift;
    const Eigen::Vector3d v = q.tail<3>();
    Eigen::Matrix3d cross;
    cross << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    lift.row(0) = -0.5 * v.transpose();
    lift.bottomRows<3>() = 0.5 * (q[0] * Eigen::Matrix3d::Identity() - cross);
    Eigen::MatrixXd full = Eigen::MatrixXd::Zero(7, 7);
    full.topLeftCorner<4, 4>() = SIGMA * SIGMA * lift * lift.transpose();
    full.bottomRightCorner<3, 3>() = 1e-8 * Eigen::Matrix3d::Identity();
    estimator = std::make_unique<AttitudeEKF>(
        q, Eigen::Vector3d::Zero(), full, 1e-12 * Eigen::Matrix3d::Identity());
  } else {
    estimator = std::make_unique<AttitudeMEKF>(
        q, Eigen::Vector3d::Zero(), covariance,
        1e-12 * Eigen::Matrix3d::Identity());
  }
  SimulationSampler sampler(runtime, devices(), estimator.get(), 2461000.5, 3,
                            {"expected_reading_missing"});
  sampler.allocate(TICKS + 1);
  std::vector<double> counts;
  for (int tick = 0; tick <= TICKS; ++tick) {
    if (tick == off_from) {
      sampler.set_sensor_enabled({true, false});
    }
    const double off = (jump >= 0 && tick >= jump ? later_deg : truth_deg) * DEG;
    sampler.sample(truth_state(off), 0.1 * tick,
                   static_cast<std::uint64_t>(tick));
    sampler.record(tick);
    const auto &row = sampler.output.at("expected_reading_missing");
    CHECK(row.cols() == 1);
    counts.push_back(row(tick, 0));
  }
  return counts;
}

void test_sampler_counts() {
  for (bool ekf : {false, true}) {
    // Estimate on boresight, truth 50 deg off: never a reading.
    auto counts = run(50, 0, ekf);
    for (int tick = 0; tick <= TICKS; ++tick) {
      CHECK(counts[tick] == tick + 1.0);
    }
    // 29 + 3 * 0.57 = 30.7 deg is past the 30 deg edge: nothing expected.
    counts = run(50, 29, ekf);
    for (double count : counts) {
      CHECK(count == 0.0);
    }
    // 25 + 1.7 = 26.7 deg is inside: the silence is counted.
    counts = run(50, 25, ekf);
    CHECK(counts[TICKS] == TICKS + 1.0);
    // Tracking, and a target the estimate also has out of view.
    for (double off : {10.0, 50.0}) {
      counts = run(off, off, ekf);
      for (double count : counts) {
        CHECK(count == 0.0);
      }
    }
    // A reading arrives from tick 8 on: the count restarts at zero.
    counts = run(50, 0, ekf, 8, 0.0);
    CHECK(counts[7] == 8.0);
    for (int tick = 8; tick <= TICKS; ++tick) {
      CHECK(counts[tick] == 0.0);
    }
    // A sensor that is switched off is not expected to report.
    counts = run(50, 0, ekf, -1, 0.0, 5);
    CHECK(counts[4] == 5.0);
    for (int tick = 5; tick <= TICKS; ++tick) {
      CHECK(counts[tick] == 0.0);
    }
  }
}
} // namespace

int main() {
  test_spread_closed_forms();
  test_expected_margin();
  test_sampler_counts();
  return 0;
}
