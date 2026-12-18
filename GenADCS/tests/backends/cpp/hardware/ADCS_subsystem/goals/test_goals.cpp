#include "check.hpp"
#include "environment/ephemeris/de421/de421.hpp"
#include "hardware/ADCS_subsystem/goals/goals.hpp"
#include "helpers/math/frames/conversions.hpp"
#include "helpers/math/rotations/rotation_types.hpp"
#include "helpers/math/time/conversions.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

namespace goals = omni::hardware::goals;
namespace rot = omni::rotations;

template <typename Fn> void expect_invalid_argument(Fn &&fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}

Eigen::VectorXd circular_leo_state() {
  Eigen::VectorXd state = Eigen::VectorXd::Zero(13);
  state[0] = 1.0; // identity quaternion
  const double r = 6878137.0;
  const double mu = 3.986004418e14;
  const double v = std::sqrt(mu / r);
  state[7] = r;
  state[11] = v;
  return state;
}

void test_validation_helpers() {
  Eigen::VectorXd short_state = Eigen::VectorXd::Zero(12);
  short_state[0] = 1.0;
  expect_invalid_argument(
      [&]() { goals::validate_reference_state(short_state); });

  Eigen::VectorXd zero_q_state = Eigen::VectorXd::Zero(13);
  expect_invalid_argument(
      [&]() { goals::validate_reference_state(zero_q_state); });

  Eigen::VectorXd nan_state = circular_leo_state();
  nan_state[8] = std::numeric_limits<double>::quiet_NaN();
  expect_invalid_argument(
      [&]() { goals::validate_reference_state(nan_state); });

  const Eigen::Vector4d q_norm =
      goals::validate_quaternion(Eigen::Vector4d(2.0, 0.0, 0.0, 0.0));
  CHECK(std::abs(q_norm[0] - 1.0) < 1e-12);
  CHECK(std::abs(q_norm.norm() - 1.0) < 1e-12);

  expect_invalid_argument(
      []() { goals::validate_quaternion(Eigen::Vector4d::Zero()); });
  expect_invalid_argument([]() {
    goals::validate_quaternion(
        Eigen::Vector4d(1.0, 0.0, std::numeric_limits<double>::infinity(), 0.0));
  });

  const Eigen::Vector3d v_norm =
      goals::validate_vector(Eigen::Vector3d(0.0, 3.0, 4.0), "test_vec");
  CHECK(std::abs(v_norm.norm() - 1.0) < 1e-12);
  CHECK(std::abs(v_norm[1] - 0.6) < 1e-12);
  CHECK(std::abs(v_norm[2] - 0.8) < 1e-12);

  expect_invalid_argument(
      []() { goals::validate_vector(Eigen::Vector3d::Zero()); });
  expect_invalid_argument([]() {
    goals::validate_vector(
        Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 1.0, 0.0));
  });
}

void test_no_goal() {
  const Eigen::VectorXd state = circular_leo_state();
  goals::NoGoal goal;
  const auto [q, w] = goal.reference(state, 2460000.5);
  CHECK(!q.has_value());
  CHECK(!w.has_value());

  const auto [q2, w2] = goal(state, 2460000.5);
  CHECK(!q2.has_value());
  CHECK(!w2.has_value());
}

void test_quaternion_goal() {
  const Eigen::VectorXd state = circular_leo_state();
  goals::QuaternionGoal goal(Eigen::Vector4d(0.0, 2.0, 0.0, 0.0));
  const auto [q, w] = goal.reference(state, 2460000.5);
  CHECK(q.has_value());
  CHECK(w.has_value());
  CHECK(std::abs(q->norm() - 1.0) < 1e-12);
  CHECK(std::abs((*q)[1] - 1.0) < 1e-12);
  CHECK(w->norm() < 1e-12);

  const Eigen::Vector3d custom_rate(0.01, -0.02, 0.03);
  goals::QuaternionGoal goal_with_rate(Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
                                       custom_rate);
  const auto [q2, w2] = goal_with_rate(state, 2460000.5);
  CHECK(q2.has_value());
  CHECK(w2.has_value());
  CHECK((*w2 - custom_rate).norm() < 1e-12);

  expect_invalid_argument([]() {
    goals::QuaternionGoal(
        Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
        Eigen::Vector3d(0.0, std::numeric_limits<double>::infinity(), 0.0));
  });
}

void test_angular_rate_goal() {
  const Eigen::VectorXd state = circular_leo_state();
  const Eigen::Vector3d rate(0.1, -0.2, 0.3);
  goals::AngularRateGoal goal(rate);
  const auto [q, w] = goal.reference(state, 2460000.5);
  CHECK(!q.has_value());
  CHECK(w.has_value());
  CHECK((*w - rate).norm() < 1e-12);

  expect_invalid_argument([]() {
    goals::AngularRateGoal(
        Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0));
  });
}

void test_vector_and_two_vector_goals() {
  const Eigen::VectorXd state = circular_leo_state();

  const Eigen::Vector3d inertial_vec(0.0, 1.0, 0.0);
  const Eigen::Vector3d body_axis(0.0, 0.0, 1.0);
  // Default: unconstrained roll (2-DOF shortest-arc).
  goals::VectorGoal vgoal_free(inertial_vec, body_axis);
  const auto [q_free, w_free] = vgoal_free.reference(state, 2460000.5);
  CHECK(q_free.has_value() && w_free.has_value());
  CHECK(std::abs(q_free->norm() - 1.0) < 1e-12);
  CHECK(w_free->norm() < 1e-12);
  const Eigen::Matrix3d dcm_free = rot::quaternion_to_dcm(*q_free);
  CHECK((dcm_free * inertial_vec - body_axis).norm() < 1e-12);
  // Parallel-to-X inertial vector succeeds when roll is unconstrained.
  goals::VectorGoal vgoal_x(Eigen::Vector3d(1.0, 0.0, 0.0));
  const auto [qx, wx] = vgoal_x.reference(state, 2460000.5);
  CHECK((rot::quaternion_to_dcm(*qx) * Eigen::Vector3d(1.0, 0.0, 0.0) -
         Eigen::Vector3d(0.0, 0.0, 1.0))
            .norm() < 1e-12);

  // Constrained roll (3-DOF triad).
  goals::VectorGoal vgoal(inertial_vec, body_axis,
                          Eigen::Vector3d(1.0, 0.0, 0.0),
                          Eigen::Vector3d(1.0, 0.0, 0.0), true);
  const auto [q, w] = vgoal.reference(state, 2460000.5);
  CHECK(q.has_value());
  CHECK(w.has_value());
  CHECK(std::abs(q->norm() - 1.0) < 1e-12);
  CHECK(w->norm() < 1e-12);
  const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
  CHECK((dcm * inertial_vec - body_axis).norm() < 1e-12);

  expect_invalid_argument([]() {
    goals::VectorGoal(Eigen::Vector3d(1.0, 0.0, 0.0),
                      Eigen::Vector3d(0.0, 0.0, 1.0),
                      Eigen::Vector3d(-2.0, 0.0, 0.0),
                      Eigen::Vector3d(1.0, 0.0, 0.0), true);
  });
  expect_invalid_argument([]() {
    goals::VectorGoal(Eigen::Vector3d(0.0, 1.0, 0.0),
                      Eigen::Vector3d(0.0, 0.0, 1.0),
                      Eigen::Vector3d(1.0, 0.0, 0.0),
                      Eigen::Vector3d(0.0, 0.0, 5.0), true);
  });

  Eigen::Matrix<double, 2, 3> inertial_pair;
  inertial_pair << 0.0, 0.0, 1.0, 1.0, 0.0, 0.0;
  Eigen::Matrix<double, 2, 3> body_pair;
  body_pair << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
  goals::TwoVectorGoal tvgoal(inertial_pair, body_pair);
  const auto [q2, w2] = tvgoal.reference(state, 2460000.5);
  CHECK(q2.has_value());
  CHECK(w2.has_value());
  CHECK(std::abs(q2->norm() - 1.0) < 1e-12);
  CHECK(w2->norm() < 1e-12);
  const Eigen::Matrix3d dcm2 = rot::quaternion_to_dcm(*q2);
  CHECK((dcm2 * inertial_pair.row(0).transpose() - body_pair.row(0).transpose())
            .norm() < 1e-12);
  CHECK((dcm2 * inertial_pair.row(1).transpose() - body_pair.row(1).transpose())
            .norm() < 1e-12);

  Eigen::Matrix<double, 2, 3> parallel_pair;
  parallel_pair << 1.0, 0.0, 0.0, -1.0, 0.0, 0.0;
  expect_invalid_argument(
      [&]() { goals::TwoVectorGoal(parallel_pair, body_pair); });
}

void test_orbit_goals() {
  const Eigen::VectorXd state = circular_leo_state();
  const double epoch_jd = 2460000.5;
  const goals::GoalRuntime runtime{};
  const Eigen::Vector3d r_hat = state.segment<3>(7).normalized();
  const Eigen::Vector3d v_hat = state.segment<3>(10).normalized();
  const Eigen::Vector3d n_hat =
      state.segment<3>(7).cross(state.segment<3>(10)).normalized();

  {
    goals::NadirGoal nadir;
    const auto [q, w] = nadir.reference(state, epoch_jd, runtime);
    CHECK(q.has_value() && w.has_value());
    CHECK(std::abs(q->norm() - 1.0) < 1e-12);
    const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
    CHECK((dcm.row(2).transpose() + r_hat).norm() < 1e-12);
    const double r = state.segment<3>(7).norm();
    const double omega_orbit = std::sqrt(runtime.mu / (r * r * r));
    CHECK(std::abs(w->norm() - omega_orbit) < 1e-9);
    CHECK(std::abs((*w)[2]) < 1e-12);

    goals::NadirGoal nadir_roll(std::nullopt, true);
    const auto [qr, wr] = nadir_roll.reference(state, epoch_jd, runtime);
    CHECK(qr.has_value() && wr.has_value());
    const Eigen::Matrix3d dcm_r = rot::quaternion_to_dcm(*qr);
    CHECK((dcm_r.row(2).transpose() + r_hat).norm() < 1e-12);
    CHECK((dcm_r.row(0).transpose() - v_hat).norm() < 1e-12);
    CHECK(std::abs(wr->norm() - omega_orbit) < 1e-9);
    // Body +Y is (-radial) x tangent = -orbit_normal, so orbit rotation is -Y.
    CHECK(std::abs((*wr)[1] + omega_orbit) < 1e-9);
  }
  {
    goals::ZenithGoal zenith;
    const auto [q, w] = zenith.reference(state, epoch_jd, runtime);
    CHECK(q.has_value() && w.has_value());
    const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
    CHECK((dcm.row(2).transpose() - r_hat).norm() < 1e-12);
  }
  {
    goals::AlongTrackGoal along;
    const auto [q, w] = along.reference(state, epoch_jd, runtime);
    CHECK(q.has_value() && w.has_value());
    const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
    CHECK((dcm.row(2).transpose() - v_hat).norm() < 1e-12);
  }
  {
    goals::CrossTrackGoal cross;
    const auto [q, w] = cross.reference(state, epoch_jd, runtime);
    CHECK(q.has_value() && w.has_value());
    const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
    CHECK((dcm.row(2).transpose() - n_hat).norm() < 1e-12);
  }
  {
    goals::VelocityGoal vel;
    const auto [q, w] = vel.reference(state, epoch_jd, runtime);
    CHECK(q.has_value() && w.has_value());
    const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
    CHECK((dcm.row(2).transpose() - v_hat).norm() < 1e-12);
  }
  {
    goals::SunGoal sun;
    const auto [q, w] = sun.reference(state, epoch_jd, runtime);
    CHECK(q.has_value() && w.has_value());
    CHECK(std::abs(q->norm() - 1.0) < 1e-12);
    CHECK(w->allFinite());
    const omni::environment::DE421 de421;
    const double tdb = omni::time::utc_jd_to_tdb_jd(epoch_jd);
    const Eigen::Vector3d sun_pos = de421.position(0, tdb) * 1000.0;
    const Eigen::Vector3d expected_z =
        (sun_pos - state.segment<3>(7)).normalized();
    const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
    CHECK((dcm.row(2).transpose() - expected_z).norm() < 1e-12);
  }

  expect_invalid_argument([&]() {
    goals::NadirGoal().reference(
        state, std::numeric_limits<double>::quiet_NaN(), runtime);
  });
  Eigen::VectorXd zero_pos = state;
  zero_pos.segment<3>(7).setZero();
  expect_invalid_argument(
      [&]() { goals::NadirGoal().reference(zero_pos, epoch_jd, runtime); });
}

void test_coordinate_goals() {
  const Eigen::VectorXd state = circular_leo_state();
  const double epoch_jd = 2460000.5;
  const goals::GoalRuntime runtime{};

  const Eigen::Vector3d ecef_eq =
      goals::CoordinateGoal::geodetic_to_ecef(0.0, 0.0, 0.0);
  CHECK((ecef_eq - Eigen::Vector3d(6378137.0, 0.0, 0.0)).norm() < 1e-6);

  expect_invalid_argument([]() { goals::CoordinateGoal(91.0, 0.0); });
  expect_invalid_argument([]() { goals::CoordinateGoal(0.0, -181.0); });
  expect_invalid_argument([]() { goals::CoordinateGoal(0.0, 0.0, -6400.0); });
  expect_invalid_argument([]() {
    goals::CoordinateGoal(std::numeric_limits<double>::quiet_NaN(), 0.0);
  });

  {
    goals::CoordinateGoal coord(10.0, 20.0, 0.5);
    const auto [q, w] = coord.reference(state, epoch_jd, runtime);
    CHECK(q.has_value() && w.has_value());
    CHECK(std::abs(q->norm() - 1.0) < 1e-12);
    CHECK(w->allFinite() && w->norm() > 0.0);
    const Eigen::Vector3d target_gcrf =
        omni::frames::ecef_to_gcrf_matrix(epoch_jd, epoch_jd) *
        coord.target_ecef_m();
    const Eigen::Vector3d expected_z =
        (target_gcrf - state.segment<3>(7)).normalized();
    const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
    CHECK((dcm.row(2).transpose() - expected_z).norm() < 1e-12);
  }

  // Boresight option: the chosen body axis points at the coordinate, and the
  // frame and rate are the +Z frame rotated by the hand-written minimal
  // rotation (+X: e_z -> e_x about +Y; -Z: 180 degrees about +X).
  {
    goals::CoordinateGoal plain(10.0, 20.0, 0.5, std::nullopt, true);
    const auto [q0, w0] = plain.reference(state, epoch_jd, runtime);
    const Eigen::Matrix3d dcm0 = rot::quaternion_to_dcm(*q0);
    const Eigen::Vector3d los = dcm0.row(2).transpose();
    Eigen::Matrix3d r_plus_x;
    r_plus_x << 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0;
    const Eigen::Matrix3d r_minus_z =
        Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
    const std::pair<Eigen::Vector3d, Eigen::Matrix3d> cases[] = {
        {Eigen::Vector3d(2.0, 0.0, 0.0), r_plus_x},
        {Eigen::Vector3d(0.0, 0.0, -1.0), r_minus_z}};
    for (const auto &[b, r] : cases) {
      goals::CoordinateGoal coord(10.0, 20.0, 0.5, b, true);
      CHECK((coord.boresight() - b.normalized()).norm() < 1e-15);
      const auto [q, w] = coord.reference(state, epoch_jd, runtime);
      const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
      CHECK((dcm - r * dcm0).norm() < 1e-12);
      CHECK((*w - r * *w0).norm() < 1e-15);
      CHECK((dcm.transpose() * b.normalized() - los).norm() < 1e-12);
    }
    const Eigen::Vector3d diagonal = Eigen::Vector3d(1.0, 1.0, 1.0).normalized();
    goals::CoordinateGoal oblique(10.0, 20.0, 0.5, diagonal, true);
    const auto [q3, w3] = oblique.reference(state, epoch_jd, runtime);
    CHECK((rot::quaternion_to_dcm(*q3).transpose() * diagonal - los).norm() <
          1e-12);
    CHECK(w3.has_value());
    // Default boresight is +Z and leaves the reference bit-identical.
    goals::CoordinateGoal explicit_z(10.0, 20.0, 0.5, Eigen::Vector3d::UnitZ(),
                                     true);
    const auto [qz, wz] = explicit_z.reference(state, epoch_jd, runtime);
    CHECK(*qz == *q0 && *wz == *w0);
    CHECK(plain.boresight() == Eigen::Vector3d::UnitZ());
    expect_invalid_argument([]() {
      goals::CoordinateGoal(0.0, 0.0, 0.0, Eigen::Vector3d::Zero());
    });
    expect_invalid_argument([]() {
      goals::CoordinateGoal(
          0.0, 0.0, 0.0,
          Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0));
    });
  }
}

// ---- CoordinateFMCGoal: forward-motion compensation -----------------------

constexpr double kWgs84A = 6378137.0;
constexpr double kWgs84B = kWgs84A * (1.0 - 1.0 / 298.257223563);
constexpr double kFmcEpochJd = 2461000.5;
constexpr double kFmcMu = 3.986004418e14;

// State t seconds after a 500 km, 51.6 deg circular orbit crosses its node.
Eigen::VectorXd fmc_orbit_state(double t) {
  const double radius = 6878137.0;
  const double rate = std::sqrt(kFmcMu / (radius * radius * radius));
  const double inclination = 51.6 * 3.14159265358979323846 / 180.0;
  const Eigen::Vector3d x_axis(1.0, 0.0, 0.0);
  const Eigen::Vector3d in_plane(0.0, std::cos(inclination),
                                 std::sin(inclination));
  Eigen::VectorXd state = Eigen::VectorXd::Zero(13);
  state[0] = 1.0;
  state.segment<3>(7) =
      radius * (std::cos(rate * t) * x_axis + std::sin(rate * t) * in_plane);
  state.segment<3>(10) = radius * rate *
                         (-std::sin(rate * t) * x_axis +
                          std::cos(rate * t) * in_plane);
  return state;
}

Eigen::Matrix3d fmc_earth_fixed_to_inertial(double t) {
  const double jd = kFmcEpochJd + t / 86400.0;
  return omni::frames::ecef_to_gcrf_matrix(jd, jd);
}

// Ellipsoid point on the line from Earth's centre to the satellite.
Eigen::Vector3d fmc_sub_point(double t) {
  const Eigen::Vector3d direction =
      (fmc_earth_fixed_to_inertial(t).transpose() *
       fmc_orbit_state(t).segment<3>(7))
          .normalized();
  const double radius =
      1.0 / std::sqrt((direction[0] * direction[0] +
                       direction[1] * direction[1]) /
                          (kWgs84A * kWgs84A) +
                      direction[2] * direction[2] / (kWgs84B * kWgs84B));
  return radius * direction;
}

// First intersection of the boresight with the ellipsoid, Earth-fixed.
Eigen::Vector3d fmc_footprint(const goals::Goal &goal, double t) {
  goals::GoalRuntime runtime;
  runtime.mu = kFmcMu;
  const Eigen::VectorXd state = fmc_orbit_state(t);
  const auto [q, w] = goal.reference(state, kFmcEpochJd + t / 86400.0, runtime);
  const Eigen::Matrix3d to_fixed = fmc_earth_fixed_to_inertial(t).transpose();
  const Eigen::Vector3d scale(1.0 / kWgs84A, 1.0 / kWgs84A, 1.0 / kWgs84B);
  const Eigen::Vector3d origin_fixed = to_fixed * state.segment<3>(7);
  const Eigen::Vector3d direction_fixed =
      to_fixed * rot::quaternion_to_dcm(*q).row(2).transpose();
  const Eigen::Vector3d o = origin_fixed.cwiseProduct(scale);
  const Eigen::Vector3d d = direction_fixed.cwiseProduct(scale);
  const double a = d.dot(d);
  const double b = 2.0 * o.dot(d);
  const double c = o.dot(o) - 1.0;
  const double discriminant = b * b - 4.0 * a * c;
  CHECK(discriminant >= 0.0);
  return origin_fixed +
         (-b - std::sqrt(discriminant)) / (2.0 * a) * direction_fixed;
}

void test_coordinate_fmc_goal() {
  expect_invalid_argument(
      []() { goals::CoordinateFMCGoal(0.0, 0.0, 0.0, 0.0); });
  expect_invalid_argument(
      []() { goals::CoordinateFMCGoal(0.0, 0.0, 0.0, 0.99); });
  expect_invalid_argument([]() {
    goals::CoordinateFMCGoal(0.0, 0.0, 0.0,
                             std::numeric_limits<double>::quiet_NaN());
  });
  expect_invalid_argument([]() {
    goals::CoordinateFMCGoal(0.0, 0.0, 0.0,
                             std::numeric_limits<double>::infinity());
  });
  expect_invalid_argument(
      []() { goals::CoordinateFMCGoal(0.0, 0.0, 0.0, 2.0, 0.0); });
  expect_invalid_argument(
      []() { goals::CoordinateFMCGoal(0.0, 0.0, 0.0, 2.0, 90.0); });
  {
    const goals::CoordinateFMCGoal defaults(10.0, 20.0);
    CHECK(defaults.fmc_level() == 1.0);
    CHECK(defaults.max_off_nadir_deg() == 45.0);
  }

  goals::GoalRuntime runtime;
  runtime.mu = kFmcMu;
  // Target: the ground point under the satellite at t = 0 (closest approach).
  const Eigen::Vector3d target = fmc_sub_point(0.0);
  const double e2 = 1.0 - (kWgs84B * kWgs84B) / (kWgs84A * kWgs84A);
  const double degrees = 180.0 / 3.14159265358979323846;
  const double lat =
      std::atan2(target[2], (1.0 - e2) * std::hypot(target[0], target[1])) *
      degrees;
  const double lon = std::atan2(target[1], target[0]) * degrees;
  const auto nadir_dcm = [](const Eigen::VectorXd &state) {
    const Eigen::Vector3d z = -state.segment<3>(7).normalized();
    const Eigen::Vector3d velocity = state.segment<3>(10);
    const Eigen::Vector3d x = (velocity - velocity.dot(z) * z).normalized();
    Eigen::Matrix3d dcm;
    dcm.row(0) = x;
    dcm.row(1) = z.cross(x);
    dcm.row(2) = z;
    return dcm;
  };

  // Level 1 is nadir pointing, in and out of the pass.
  {
    const goals::CoordinateFMCGoal fmc1(lat, lon, 0.0, 1.0, 45.0, true);
    for (const double t : {-900.0, -40.0, 0.0, 70.0}) {
      const Eigen::VectorXd state = fmc_orbit_state(t);
      const auto [q, w] =
          fmc1.reference(state, kFmcEpochJd + t / 86400.0, runtime);
      CHECK(q.has_value() && w.has_value());
      CHECK((rot::quaternion_to_dcm(*q) - nadir_dcm(state)).norm() < 1e-7);
    }
  }

  // At overflight a radial velocity changes slant range but the WGS84
  // sub-point still crosses the target at this instant.
  {
    Eigen::VectorXd state = fmc_orbit_state(0.0);
    state[10] = 0.01 * state.segment<3>(10).norm();
    for (const double level : {1.0, 5.0}) {
      const goals::CoordinateFMCGoal fmc(lat, lon, 0.0, level, 45.0, true);
      const auto result = fmc.reference(state, kFmcEpochJd, runtime);
      CHECK((rot::quaternion_to_dcm(*result.first) - nadir_dcm(state)).norm() <
            1e-9);
    }
  }

  // Level 4: the footprint is the sub-point of the slowed time t / 4, it moves
  // at a quarter of the ground speed, and it is on the target at t = 0.
  {
    const double level = 4.0;
    const goals::CoordinateFMCGoal fmc(lat, lon, 0.0, level, 45.0, true);
    CHECK((fmc_footprint(fmc, 0.0) - target).norm() < 0.05);
    for (const double t : {-60.0, -20.0, 30.0, 80.0}) {
      CHECK((fmc_footprint(fmc, t) - fmc_sub_point(t / level)).norm() < 1.0);
      const double footprint_speed =
          (fmc_footprint(fmc, t + 0.5) - fmc_footprint(fmc, t - 0.5)).norm();
      const double ground_speed =
          (fmc_sub_point(t + 0.5) - fmc_sub_point(t - 0.5)).norm();
      CHECK(ground_speed > 6000.0);
      CHECK(std::abs(footprint_speed * level / ground_speed - 1.0) < 2e-3);

      // The rate is the derivative of the attitude.
      const double step = 0.25;
      const auto dcm_at = [&](double time) {
        const auto [q, w] = fmc.reference(
            fmc_orbit_state(time), kFmcEpochJd + time / 86400.0, runtime);
        return rot::quaternion_to_dcm(*q);
      };
      const auto [q, w] = fmc.reference(fmc_orbit_state(t),
                                        kFmcEpochJd + t / 86400.0, runtime);
      const Eigen::Matrix3d skew =
          -((dcm_at(t + step) - dcm_at(t - step)) / (2.0 * step)) *
          rot::quaternion_to_dcm(*q).transpose();
      const Eigen::Vector3d rate(0.5 * (skew(2, 1) - skew(1, 2)),
                                 0.5 * (skew(0, 2) - skew(2, 0)),
                                 0.5 * (skew(1, 0) - skew(0, 1)));
      CHECK(w->norm() > 5e-3);
      CHECK((*w - rate).norm() < 1e-6);
    }
  }

  // The pass ends at the maximum off-nadir angle; outside it the goal is nadir.
  {
    const goals::CoordinateFMCGoal narrow(lat, lon, 0.0, 4.0, 10.0);
    const auto off_nadir_deg = [&](double t) {
      const Eigen::VectorXd state = fmc_orbit_state(t);
      const auto [q, w] =
          narrow.reference(state, kFmcEpochJd + t / 86400.0, runtime);
      const Eigen::Vector3d z = rot::quaternion_to_dcm(*q).row(2).transpose();
      return std::acos(std::min(1.0, -z.dot(state.segment<3>(7).normalized()))) *
             degrees;
    };
    double largest = 0.0;
    for (double t = -120.0; t <= 120.0; t += 0.25) {
      const double angle = off_nadir_deg(t);
      CHECK(angle <= 10.0 + 1e-9);
      largest = std::max(largest, angle);
    }
    CHECK(largest > 9.8);
    CHECK(off_nadir_deg(-120.0) < 1e-5);
    CHECK(off_nadir_deg(120.0) < 1e-5);
    CHECK(off_nadir_deg(10.0) > 3.0);
  }

  // A target on the far side of the Earth gives nadir pointing.
  {
    const goals::CoordinateFMCGoal far(-lat, lon > 0.0 ? lon - 180.0 : lon + 180.0,
                                       0.0, 4.0, 45.0, true);
    const Eigen::VectorXd state = fmc_orbit_state(0.0);
    const auto [q, w] = far.reference(state, kFmcEpochJd, runtime);
    CHECK((rot::quaternion_to_dcm(*q) - nadir_dcm(state)).norm() < 1e-7);
  }

  // A very large level stares at the target, like CoordinateGoal.
  {
    const goals::CoordinateFMCGoal stare_fmc(lat, lon, 0.0, 1.0e6, 45.0, true);
    const goals::CoordinateGoal stare(lat, lon, 0.0, std::nullopt, true);
    for (const double t : {-50.0, 0.0, 60.0}) {
      const Eigen::VectorXd state = fmc_orbit_state(t);
      const double jd = kFmcEpochJd + t / 86400.0;
      const auto [q_fmc, w_fmc] = stare_fmc.reference(state, jd, runtime);
      const auto [q, w] = stare.reference(state, jd, runtime);
      CHECK((rot::quaternion_to_dcm(*q_fmc) - rot::quaternion_to_dcm(*q))
                .norm() < 1e-5);
      // CoordinateGoal differentiates over +/-1 s, good to about 1e-6 rad/s here.
      CHECK((*w_fmc - *w).norm() < 5e-6);
    }
  }
}

// constrain_roll = false: the boresight turns to the line of sight by the
// shortest arc, and the rate is the turn rate of the line of sight, checked
// against a finite difference of the closed-form satellite and ground motion.
void test_coordinate_goals_free_roll() {
  goals::GoalRuntime runtime;
  runtime.mu = kFmcMu;
  const Eigen::Vector3d target =
      goals::CoordinateGoal::geodetic_to_ecef(2.0, -58.0, 0.0);
  const auto line_of_sight = [&](double t) -> Eigen::Vector3d {
    const Eigen::Vector3d ground =
        omni::frames::ecef_to_gcrf_matrix(kFmcEpochJd, kFmcEpochJd) *
        (Eigen::AngleAxisd(7.292115e-5 * t, Eigen::Vector3d::UnitZ()) * target);
    return (ground - fmc_orbit_state(t).segment<3>(7)).normalized();
  };
  const auto nadir = [](double t) -> Eigen::Vector3d {
    return -fmc_orbit_state(t).segment<3>(7).normalized();
  };
  const auto check = [&](const goals::Goal &goal, const auto &direction,
                         const Eigen::Vector3d &b, double t) {
    Eigen::VectorXd state = fmc_orbit_state(t);
    state.head<4>() = Eigen::Vector4d(0.5, -0.3, 0.7, 0.2).normalized();
    const auto [q, w] =
        goal.reference(state, kFmcEpochJd + t / 86400.0, runtime);
    const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
    const Eigen::Vector3d z = direction(t);
    CHECK((dcm.transpose() * b - z).norm() < 1e-6);
    const Eigen::Matrix3d now = rot::quaternion_to_dcm(state.head<4>());
    // Shortest rotation from the current line of sight to the boresight,
    // I + [v] + [v]^2 / (1 + c) with v = from x b and c = from . b.
    const Eigen::Vector3d from = now * z;
    const Eigen::Vector3d v = from.cross(b);
    Eigen::Matrix3d skew;
    skew << 0.0, -v(2), v(1), v(2), 0.0, -v(0), -v(1), v(0), 0.0;
    const Eigen::Matrix3d turn = Eigen::Matrix3d::Identity() + skew +
                                 skew * skew / (1.0 + from.dot(b));
    CHECK((dcm - turn * now).norm() < 1e-5);
    const Eigen::Vector3d z_dot = (direction(t + 0.1) - direction(t - 0.1)) / 0.2;
    CHECK(std::abs(w->dot(b)) < 1e-15);
    CHECK((*w - dcm * z.cross(z_dot)).norm() < 2e-6);
  };
  for (const Eigen::Vector3d &b :
       {Eigen::Vector3d(0.0, 0.0, 1.0), Eigen::Vector3d(1.0, 0.0, 0.0),
        Eigen::Vector3d(0.6, 0.0, -0.8)}) {
    const goals::CoordinateGoal goal(2.0, -58.0, 0.0, b, false);
    CHECK(!goal.constrain_roll());
    check(goal, line_of_sight, b, 0.0);
    check(goal, line_of_sight, b, 60.0);
  }
  // The target is outside this narrow pass window, so the goal is nadir.
  const goals::CoordinateFMCGoal fmc(2.0, -58.0, 0.0, 4.0, 1.0, false);
  CHECK(!fmc.constrain_roll());
  check(fmc, nadir, Eigen::Vector3d::UnitZ(), 40.0);

  CHECK(goals::CoordinateGoal(0.0, 0.0).constrain_roll() ==
        goals::CoordinateGoal::kDefaultConstrainRoll);
  CHECK(goals::CoordinateFMCGoal(0.0, 0.0).constrain_roll() ==
        goals::CoordinateFMCGoal::kDefaultConstrainRoll);
}

void test_nadir_rate_and_target_geometry() {
  const auto state = circular_leo_state();
  const goals::GoalRuntime runtime{};
  const double n = state[11] / state[7];
  for (const bool roll : {false, true}) {
    for (const Eigen::Vector3d &axis :
         {Eigen::Vector3d(0, 0, -1), Eigen::Vector3d(1, 2, -3)}) {
      const auto [q, w] =
          goals::NadirGoal(axis, roll).reference(state, 2451545.0, runtime);
      CHECK(q && w);
      const Eigen::Matrix3d dcm = rot::quaternion_to_dcm(*q);
      CHECK((-dcm.col(0) - axis.normalized()).norm() < 2e-14);
      CHECK((*w - n * dcm.col(2)).norm() < 2e-15);
    }
  }
  const goals::CoordinateGoal target(0, 90, 1.5);
  CHECK((target.target_ecef_m() - Eigen::Vector3d(0, 6379637, 0)).norm() <
        1e-8);
  const auto [q, w] = goals::CoordinateFMCGoal(0, 90, 1.5, 10)
                          .reference(state, 2451545.0, runtime);
  CHECK(q && w && w->allFinite());
  // The target sits below the satellite's horizon at this epoch, so the goal
  // falls back to nadir pointing: body +Z is the radial direction -X.
  CHECK(std::abs(rot::quaternion_to_dcm(*q)(2, 0) + 1.0) < 2e-14);

  // A quarter turn about z maps two nonorthogonal, independently scaled
  // vectors.
  Eigen::Matrix<double, 2, 3> inertial, body;
  inertial << 2, -1, 0, 3, 1, 2;
  body << 1.5, 3, 0, -0.2, 0.6, 0.4;
  const auto [att, rate] =
      goals::TwoVectorGoal(inertial, body).reference(state, 2451545.0);
  CHECK(att && rate && rate->isZero());
  Eigen::Matrix3d expected;
  expected << 0, -1, 0, 1, 0, 0, 0, 0, 1;
  CHECK((rot::quaternion_to_dcm(*att) - expected).norm() < 2e-14);
}

} // namespace

int main() {
  test_coordinate_goals_free_roll();
  test_nadir_rate_and_target_geometry();
  test_validation_helpers();
  test_no_goal();
  test_quaternion_goal();
  test_angular_rate_goal();
  test_vector_and_two_vector_goals();
  test_orbit_goals();
  test_coordinate_goals();
  test_coordinate_fmc_goal();
  std::cout << "All C++ ADCS goals tests passed.\n";
  return 0;
}
