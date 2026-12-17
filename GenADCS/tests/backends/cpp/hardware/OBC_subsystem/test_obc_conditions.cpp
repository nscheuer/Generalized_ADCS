#include "check.hpp"
#include "hardware/ADCS_subsystem/goals/coordinate_goal.hpp"
#include "hardware/OBC_subsystem/runtime.hpp"
#include "helpers/math/frames/conversions.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omni::hardware::obc;
using namespace omni::hardware::goals;

namespace {

constexpr double kEpochJd = 2461000.5;
constexpr double kREarthM = 6378137.0;

Eigen::VectorXd make_state(
    const Eigen::Vector4d &q = Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
    const Eigen::Vector3d &rates = Eigen::Vector3d::Zero(),
    const Eigen::Vector3d &pos = Eigen::Vector3d(kREarthM + 500000.0, 0.0, 0.0),
    const Eigen::Vector3d &vel = Eigen::Vector3d(0.0, 7612.6, 0.0),
    const std::vector<double> &wheels = {}) {
  Eigen::VectorXd y = Eigen::VectorXd::Zero(
      13 + static_cast<Eigen::Index>(wheels.size()));
  y.head<4>() = q;
  y.segment<3>(4) = rates;
  y.segment<3>(7) = pos;
  y.segment<3>(10) = vel;
  for (std::size_t i = 0; i < wheels.size(); ++i) {
    y[13 + static_cast<Eigen::Index>(i)] = wheels[i];
  }
  return y;
}

template <typename Fn> void expect_throws(Fn &&fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}

void test_validation_errors() {
  expect_throws([]() {
    HoldFor(std::make_shared<Telecommand>("GO"), 1.0);
  });
  expect_throws([]() {
    HoldFor(std::make_shared<RateBelow>(0.1), 0.0);
  });
  expect_throws([]() { MissionTimeAfter(-1.0); });
  expect_throws([]() { GroundStationElevationAbove(95.0, 0.0); });
  expect_throws([]() { GroundStationElevationAbove(0.0, 0.0, 0.0, 90.0); });
  expect_throws([]() { SunAngleBelow({0.0, 0.0, 0.0}, 10.0); });
  expect_throws([]() { SunAngleAbove({0.0, 0.0, 1.0}, 181.0); });
  expect_throws([]() { AltitudeBelow(-10.0); });
  expect_throws([]() { WheelSaturationAbove(-0.1); });
  expect_throws([]() {
    static_cast<void>(RateErrorBelow(std::numeric_limits<double>::quiet_NaN()));
  });
  expect_throws([]() { WheelSaturationMonitor(0.0); });
  expect_throws([]() { ACEMonitor(-0.5); });
  expect_throws([]() {
    static_cast<void>(CovarianceMonitor(std::numeric_limits<double>::infinity()));
  });
}

void test_condition_stack_limit() {
  using Conditions = std::vector<std::shared_ptr<Trigger>>;
  const auto prepare = [](const std::shared_ptr<Trigger> &condition) {
    auto sm = std::make_shared<StateMachine>(
        "start", std::vector<Mode>{Mode("start"), Mode("done")},
        std::vector<Transition>{Transition("start", "done", condition)});
    OBCSubsystem obc(sm);
    return prepare_obc(&obc);
  };
  const auto low = std::make_shared<RateBelow>(1.0);
  // Alternate operators to avoid flattening. Not and HoldFor reuse After's slot.
  std::shared_ptr<Trigger> nested = std::make_shared<Not>(
      std::make_shared<HoldFor>(std::make_shared<After>(1.0), 1.0));
  for (int i = 1; i < 32; ++i) {
    if (i % 2 == 1) {
      nested = std::make_shared<And>(Conditions{low, nested});
    } else {
      nested = std::make_shared<Or>(Conditions{low, nested});
    }
  }
  CHECK(prepare(nested).enabled);
  expect_throws([&]() {
    prepare(std::make_shared<Or>(Conditions{low, nested}));
  });
  CHECK(prepare(std::make_shared<Or>(Conditions(80, low))).enabled);
}

void test_hold_for_resets_on_dip_and_fires_after_duration() {
  auto sm = std::make_shared<StateMachine>(
      "detumble", std::vector<Mode>{Mode("detumble"), Mode("nominal")},
      std::vector<Transition>{Transition(
          "detumble", "nominal",
          std::make_shared<HoldFor>(std::make_shared<RateBelow>(0.05), 5.0))});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);

  const Eigen::VectorXd low_rate =
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(0.01, 0.0, 0.0));
  const Eigen::VectorXd high_rate =
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(0.10, 0.0, 0.0));

  auto [st, cm, cg] = step_obc(low_rate, 0.0, kEpochJd, 1.0, rt, work);
  (void)cm;
  (void)cg;
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "detumble");

  std::tie(st, cm, cg) = step_obc(low_rate, 4.0, kEpochJd, 1.0, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "detumble");

  // Dip false resets hold timer.
  std::tie(st, cm, cg) = step_obc(high_rate, 4.5, kEpochJd, 0.5, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "detumble");

  std::tie(st, cm, cg) = step_obc(low_rate, 5.0, kEpochJd, 0.5, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "detumble");

  std::tie(st, cm, cg) = step_obc(low_rate, 9.0, kEpochJd, 0.5, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "detumble");

  std::tie(st, cm, cg) = step_obc(low_rate, 10.0, kEpochJd, 0.5, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal");
}

void test_hold_for_starts_timer_at_entry_tick() {
  auto sm = std::make_shared<StateMachine>(
      "init",
      std::vector<Mode>{Mode("init"), Mode("detumble"), Mode("nominal")},
      std::vector<Transition>{
          Transition("init", "detumble", std::make_shared<Telecommand>("GO")),
          Transition("detumble", "nominal",
                     std::make_shared<HoldFor>(
                         std::make_shared<RateBelow>(0.05), 5.0))},
      std::vector<TimelineEntry>{std::make_tuple(0.0, std::string("GO"), nullptr)});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);

  const Eigen::VectorXd low_rate =
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(0.01, 0.0, 0.0));

  // The telecommand enters detumble at t=0, so the HoldFor timer must start
  // on the entry tick and nominal must fire at exactly t=5.0.
  auto [st, cm, cg] = step_obc(low_rate, 0.0, kEpochJd, 0.5, rt, work);
  (void)cm;
  (void)cg;
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "detumble");

  std::tie(st, cm, cg) = step_obc(low_rate, 4.5, kEpochJd, 0.5, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "detumble");

  std::tie(st, cm, cg) = step_obc(low_rate, 5.0, kEpochJd, 0.5, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal");
}

void test_hold_for_survives_submode_switch() {
  auto sm = std::make_shared<StateMachine>(
      "nominal.sun",
      std::vector<Mode>{
          Mode("nominal",
               std::vector<Mode>{Mode("sun"), Mode("downlink")}),
          Mode("safe")},
      std::vector<Transition>{
          Transition("nominal.sun", "nominal.downlink",
                     std::make_shared<Telecommand>("SWITCH")),
          Transition("nominal.*", "safe",
                     std::make_shared<HoldFor>(
                         std::make_shared<RateBelow>(0.05), 5.0))},
      std::vector<TimelineEntry>{
          std::make_tuple(2.0, std::string("SWITCH"), nullptr)});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);

  const Eigen::VectorXd low_rate =
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(0.01, 0.0, 0.0));

  // The timer starts at t=0 in nominal.sun, survives the submode switch at
  // t=2.0 (same parent mode), and safe fires at exactly t=5.0.
  auto [st, cm, cg] = step_obc(low_rate, 0.0, kEpochJd, 0.5, rt, work);
  (void)cm;
  (void)cg;
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal.sun");

  std::tie(st, cm, cg) = step_obc(low_rate, 2.0, kEpochJd, 0.5, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal.downlink");

  std::tie(st, cm, cg) = step_obc(low_rate, 4.0, kEpochJd, 0.5, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal.downlink");

  std::tie(st, cm, cg) = step_obc(low_rate, 5.0, kEpochJd, 0.5, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "safe");
}

void test_hold_for_after_condition_entry_counts_from_the_entry() {
  // A condition transition enters "hold" at t=2.0; the HoldFor in "hold" is
  // credited from that tick, as After(3) would be, so "done" fires at 5.0.
  auto sm = std::make_shared<StateMachine>(
      "wait", std::vector<Mode>{Mode("wait"), Mode("hold"), Mode("done")},
      std::vector<Transition>{
          Transition("wait", "hold", std::make_shared<MissionTimeAfter>(2.0)),
          Transition("hold", "done",
                     std::make_shared<HoldFor>(
                         std::make_shared<RateBelow>(0.05), 3.0))});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);
  const Eigen::VectorXd low_rate =
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(0.01, 0.0, 0.0));
  std::map<int, std::string> names;  // key: tick index (t = 0.5 * i)
  for (int i = 0; i <= 12; ++i) {
    const auto [st, cm, cg] =
        step_obc(low_rate, 0.5 * i, kEpochJd, 0.5, rt, work);
    (void)cm;
    (void)cg;
    names[i] = rt.mode_names[static_cast<std::size_t>(st)];
  }
  CHECK(names[3] == "wait");
  CHECK(names[4] == "hold");
  CHECK(names[9] == "hold");
  CHECK(names[10] == "done");
}

void test_leaf_hold_for_restarts_when_its_leaf_is_reentered() {
  // n.x -HoldFor(true, 3)-> n.y -After(1)-> n.x: every entry of n.x restarts
  // its own timer, so the leaves switch at 3, 4, 7, 8, 11.
  auto sm = std::make_shared<StateMachine>(
      "n",
      std::vector<Mode>{
          Mode("n", std::vector<Mode>{Mode("x"), Mode("y")}, std::string("x"))},
      std::vector<Transition>{
          Transition("n.x", "n.y",
                     std::make_shared<HoldFor>(
                         std::make_shared<RateBelow>(0.05), 3.0)),
          Transition("n.y", "n.x", std::make_shared<After>(1.0))});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);
  const Eigen::VectorXd low_rate =
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(0.01, 0.0, 0.0));
  std::vector<int> switch_ticks;
  int prev = -1;
  for (int i = 0; i < 24; ++i) {
    const auto [st, cm, cg] =
        step_obc(low_rate, 0.5 * i, kEpochJd, 0.5, rt, work);
    (void)cm;
    (void)cg;
    if (prev >= 0 && st != prev) {
      switch_ticks.push_back(i);
    }
    prev = st;
  }
  const std::vector<int> expected_ticks{6, 8, 14, 16, 22};
  CHECK(switch_ticks == expected_ticks);
}

void test_mission_time_after() {
  auto sm = std::make_shared<StateMachine>(
      "boot", std::vector<Mode>{Mode("boot"), Mode("ops")},
      std::vector<Transition>{
          Transition("boot", "ops", std::make_shared<MissionTimeAfter>(12.0))});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);
  const Eigen::VectorXd y = make_state();

  auto [st, cm, cg] = step_obc(y, 11.5, kEpochJd, 0.5, rt, work);
  (void)cm;
  (void)cg;
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "boot");

  std::tie(st, cm, cg) = step_obc(y, 12.0, kEpochJd, 0.5, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "ops");
}

void test_ground_station_elevation_above_and_invert() {
  CoordinateGoal gs_goal(0.0, 0.0, 0.0);
  const Eigen::Matrix3d rot =
      omni::frames::ecef_to_gcrf_matrix(kEpochJd, kEpochJd);
  const Eigen::Vector3d gs_eci = rot * gs_goal.target_ecef_m();
  const Eigen::Vector3d gs_dir = gs_eci.normalized();

  const Eigen::Vector3d overhead = (kREarthM + 500000.0) * gs_dir;
  const Eigen::Vector3d opposite = -(kREarthM + 500000.0) * gs_dir;

  auto gs_cond =
      std::make_shared<GroundStationElevationAbove>(0.0, 0.0, 0.0, 10.0);
  auto sm = std::make_shared<StateMachine>(
      "wait", std::vector<Mode>{Mode("wait"), Mode("pass")},
      std::vector<Transition>{
          Transition("wait", "pass", gs_cond),
          Transition("pass", "wait",
                     std::make_shared<GroundStationElevationAbove>(
                         gs_cond->inverted()))});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);

  auto [st, cm, cg] = step_obc(
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(), opposite),
      0.0, kEpochJd, 1.0, rt, work);
  (void)cm;
  (void)cg;
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "wait");

  std::tie(st, cm, cg) = step_obc(
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(), overhead),
      1.0, kEpochJd, 1.0, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "pass");

  std::tie(st, cm, cg) = step_obc(
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(), opposite),
      2.0, kEpochJd, 1.0, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "wait");
}

void test_sun_angle_below_and_above() {
  auto sm = std::make_shared<StateMachine>(
      "acquire",
      std::vector<Mode>{Mode("acquire"), Mode("sun_locked"), Mode("lost_sun")},
      std::vector<Transition>{
          Transition("acquire", "sun_locked",
                     std::make_shared<SunAngleBelow>(
                         std::array<double, 3>{0.0, 0.0, 1.0}, 15.0)),
          Transition("sun_locked", "lost_sun",
                     std::make_shared<SunAngleAbove>(
                         std::array<double, 3>{0.0, 0.0, 1.0}, 45.0))});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);

  const Eigen::VectorXd y_aligned = make_state();
  auto [st, cm, cg, ent, ftc] = step_obc_core(
      y_aligned, 0.0, kEpochJd, 1.0, rt, work,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(), false,
      std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 1.5e11, true);
  (void)cm;
  (void)cg;
  (void)ent;
  (void)ftc;
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "sun_locked");

  const double s = std::sqrt(0.5);
  const Eigen::VectorXd y_rot90 = make_state(Eigen::Vector4d(s, s, 0.0, 0.0));
  std::tie(st, cm, cg, ent, ftc) = step_obc_core(
      y_rot90, 1.0, kEpochJd, 1.0, rt, work,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(), false,
      std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 1.5e11, true);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "lost_sun");
}

void test_altitude_below_and_above() {
  auto sm = std::make_shared<StateMachine>(
      "cruise",
      std::vector<Mode>{Mode("cruise"), Mode("perigee"), Mode("apogee")},
      std::vector<Transition>{
          Transition("cruise", "perigee",
                     std::make_shared<AltitudeBelow>(400000.0)),
          Transition("perigee", "apogee",
                     std::make_shared<AltitudeAbove>(600000.0))});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);

  auto [st, cm, cg] = step_obc(
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
                 Eigen::Vector3d(kREarthM + 350000.0, 0.0, 0.0)),
      0.0, kEpochJd, 1.0, rt, work);
  (void)cm;
  (void)cg;
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "perigee");

  std::tie(st, cm, cg) = step_obc(
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
                 Eigen::Vector3d(kREarthM + 650000.0, 0.0, 0.0)),
      1.0, kEpochJd, 1.0, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "apogee");
}

void test_wheel_saturation_below_and_above() {
  auto sm = std::make_shared<StateMachine>(
      "nominal", std::vector<Mode>{Mode("nominal"), Mode("desat")},
      std::vector<Transition>{
          Transition("nominal", "desat",
                     std::make_shared<WheelSaturationAbove>(0.8)),
          Transition("desat", "nominal",
                     std::make_shared<WheelSaturationBelow>(0.3))});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc, {}, nullptr, {}, {}, {}, {}, {0.10, 0.10});
  auto work = init_obc_work(rt);

  auto [st, cm, cg] = step_obc(
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
                 Eigen::Vector3d(kREarthM + 500000.0, 0.0, 0.0),
                 Eigen::Vector3d(0.0, 7612.6, 0.0), {0.09, 0.0}),
      0.0, kEpochJd, 1.0, rt, work);
  (void)cm;
  (void)cg;
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "desat");

  std::tie(st, cm, cg) = step_obc(
      make_state(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
                 Eigen::Vector3d(kREarthM + 500000.0, 0.0, 0.0),
                 Eigen::Vector3d(0.0, 7612.6, 0.0), {0.02, -0.02}),
      1.0, kEpochJd, 1.0, rt, work);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal");
}

void test_estimator_failure_uses_a_separate_latch_and_timer() {
  auto sm = std::make_shared<StateMachine>(
      "track", std::vector<Mode>{Mode("track"), Mode("safe")},
      std::vector<Transition>{
          Transition("track", "safe",
                     std::make_shared<HoldFor>(std::make_shared<EstimatorFailed>(), 2.0)),
          Transition("safe", "track", std::make_shared<EstimatorFailed>(true))});
  expect_throws([&]() { OBCSubsystem(sm, nullptr, 1, {}, "hold", 0); });
  expect_throws([&]() { OBCSubsystem(sm, nullptr, 1, {}, "zero", 2); });
  expect_throws([]() { OBCSubsystem(nullptr, nullptr, 1, {}, "zero"); });

  OBCSubsystem obc(sm, nullptr, 1, {}, "hold", 2);
  const auto rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);
  const auto mode = [&](double t) {
    const auto step = step_obc(make_state(), t, kEpochJd, 1.0, rt, work);
    return rt.mode_names.at(static_cast<std::size_t>(std::get<0>(step)));
  };
  CHECK(mode(0) == "track");
  work[ESTIMATOR_FAILED_SLOT] = 1.0;
  CHECK(mode(1) == "track");
  CHECK(mode(2) == "track");
  CHECK(mode(3) == "safe");
  CHECK(mode(4) == "safe");
  work[ESTIMATOR_FAILED_SLOT] = 0.0;
  CHECK(mode(5) == "track");
}

void test_rate_error_and_estimator_valid() {
  auto sm = std::make_shared<StateMachine>(
      "slew",
      std::vector<Mode>{Mode("slew"), Mode("settled"), Mode("fallback")},
      std::vector<Transition>{
          Transition("slew", "settled",
                     std::make_shared<And>(std::vector<std::shared_ptr<Trigger>>{
                         std::make_shared<RateErrorBelow>(0.01),
                         std::make_shared<EstimatorValid>(false)})),
          Transition("settled", "fallback",
                     std::make_shared<Or>(std::vector<std::shared_ptr<Trigger>>{
                         std::make_shared<RateErrorAbove>(0.05),
                         std::make_shared<EstimatorValid>(true)}))});
  OBCSubsystem obc(sm);
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);
  const Eigen::VectorXd y = make_state();

  auto [st, cm, cg, ent, ftc] = step_obc_core(
      y, 0.0, kEpochJd, 1.0, rt, work,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(), false, 0.001,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(), false);
  (void)cm;
  (void)cg;
  (void)ent;
  (void)ftc;
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "slew");

  std::tie(st, cm, cg, ent, ftc) = step_obc_core(
      y, 1.0, kEpochJd, 1.0, rt, work,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(), false, 0.005,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(), true);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "settled");

  std::tie(st, cm, cg, ent, ftc) = step_obc_core(
      y, 2.0, kEpochJd, 1.0, rt, work,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(), false, 0.005,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN(), false);
  CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "fallback");
}

void test_new_fdir_monitors() {
  auto make_obc = []() {
    auto sm = std::make_shared<StateMachine>(
        "nominal",
        std::vector<Mode>{Mode("nominal"), Mode("safe_mode"), Mode("cov_safe")},
        std::vector<Transition>{Transition(
            "nominal", "cov_safe",
            std::make_shared<FDIRTriggered>("covariance"))});
    auto fdir = std::make_shared<FDIR>(
        std::vector<std::shared_ptr<FDIRMonitor>>{
            std::make_shared<WheelSaturationMonitor>(0.85),
            std::make_shared<ACEMonitor>(0.1),
            std::make_shared<CovarianceMonitor>(1.0)},
        "safe_mode");
    return OBCSubsystem(sm, fdir);
  };

  // 1. Wheel saturation monitor
  {
    const OBCSubsystem obc = make_obc();
    const OBCRuntime rt =
        prepare_obc(&obc, {}, nullptr, {}, {}, {}, {}, {0.10, 0.10});
    auto work = init_obc_work(rt);
    const Eigen::VectorXd y = make_state(
        Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(kREarthM + 500000.0, 0.0, 0.0),
        Eigen::Vector3d(0.0, 7612.6, 0.0), {0.09, 0.0});
    const auto [st, cm, cg, ent, ftc] =
        step_obc_core(y, 0.0, kEpochJd, 1.0, rt, work);
    (void)cm;
    (void)cg;
    (void)ent;
    (void)ftc;
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "safe_mode");
  }

  // 2. ACE monitor
  {
    const OBCSubsystem obc = make_obc();
    const OBCRuntime rt = prepare_obc(&obc);
    auto work = init_obc_work(rt);
    const auto [st, cm, cg, ent, ftc] =
        step_obc_core(make_state(), 0.0, kEpochJd, 1.0, rt, work, 0.2);
    (void)cm;
    (void)cg;
    (void)ent;
    (void)ftc;
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "safe_mode");
  }

  // 3. Covariance monitor -> custom FDIRTriggered target
  {
    const OBCSubsystem obc = make_obc();
    const OBCRuntime rt = prepare_obc(&obc);
    auto work = init_obc_work(rt);
    const auto [st, cm, cg, ent, ftc] = step_obc_core(
        make_state(), 0.0, kEpochJd, 1.0, rt, work,
        std::numeric_limits<double>::quiet_NaN(), 2.5);
    (void)cm;
    (void)cg;
    (void)ent;
    (void)ftc;
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "cov_safe");
  }
}

void test_ace_monitor_debounce_and_scope() {
  // Debounce: 5 s of continuous exceedance trips; a dip restarts the window.
  {
    auto sm = std::make_shared<StateMachine>(
        "nominal",
        std::vector<Mode>{Mode("nominal"), Mode("safe_mode")},
        std::vector<Transition>{Transition(
            "nominal", "safe_mode", std::make_shared<FDIRTriggered>("ace"))});
    auto fdir = std::make_shared<FDIR>(
        std::vector<std::shared_ptr<FDIRMonitor>>{
            std::make_shared<ACEMonitor>(0.1, "ace", std::nullopt, 5.0)},
        "safe_mode");
    const OBCSubsystem obc(sm, fdir);
    const OBCRuntime rt = prepare_obc(&obc);
    auto work = init_obc_work(rt);
    int st = 0;
    std::tie(st, std::ignore, std::ignore, std::ignore, std::ignore) =
        step_obc_core(make_state(), 0.0, kEpochJd, 1.0, rt, work, 0.2);
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal");
    std::tie(st, std::ignore, std::ignore, std::ignore, std::ignore) =
        step_obc_core(make_state(), 3.0, kEpochJd, 1.0, rt, work, 0.2);
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal");
    std::tie(st, std::ignore, std::ignore, std::ignore, std::ignore) =
        step_obc_core(make_state(), 3.5, kEpochJd, 1.0, rt, work, 0.05);
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal");
    std::tie(st, std::ignore, std::ignore, std::ignore, std::ignore) =
        step_obc_core(make_state(), 4.0, kEpochJd, 1.0, rt, work, 0.2);
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal");
    std::tie(st, std::ignore, std::ignore, std::ignore, std::ignore) =
        step_obc_core(make_state(), 8.0, kEpochJd, 1.0, rt, work, 0.2);
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "nominal");
    std::tie(st, std::ignore, std::ignore, std::ignore, std::ignore) =
        step_obc_core(make_state(), 9.0, kEpochJd, 1.0, rt, work, 0.2);
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "safe_mode");
  }

  // Scope: inert outside the listed mode, active inside it.
  {
    auto sm = std::make_shared<StateMachine>(
        "slew",
        std::vector<Mode>{Mode("slew"), Mode("point"), Mode("safe_mode")},
        std::vector<Transition>{Transition(
            "slew", "safe_mode", std::make_shared<FDIRTriggered>("ace"))});
    auto fdir = std::make_shared<FDIR>(
        std::vector<std::shared_ptr<FDIRMonitor>>{
            std::make_shared<ACEMonitor>(
                0.1, "ace", std::nullopt, 0.0,
                std::vector<std::string>{"point"})},
        "safe_mode");
    const OBCSubsystem obc(sm, fdir);
    const OBCRuntime rt = prepare_obc(&obc);
    auto work = init_obc_work(rt);
    const auto [st, cm, cg, ent, ftc] =
        step_obc_core(make_state(), 0.0, kEpochJd, 1.0, rt, work, 0.2);
    (void)cm;
    (void)cg;
    (void)ent;
    (void)ftc;
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "slew");
  }
  {
    auto sm = std::make_shared<StateMachine>(
        "point",
        std::vector<Mode>{Mode("slew"), Mode("point"), Mode("safe_mode")},
        std::vector<Transition>{Transition(
            "point", "safe_mode", std::make_shared<FDIRTriggered>("ace"))});
    auto fdir = std::make_shared<FDIR>(
        std::vector<std::shared_ptr<FDIRMonitor>>{
            std::make_shared<ACEMonitor>(
                0.1, "ace", std::nullopt, 0.0,
                std::vector<std::string>{"point"})},
        "safe_mode");
    const OBCSubsystem obc(sm, fdir);
    const OBCRuntime rt = prepare_obc(&obc);
    auto work = init_obc_work(rt);
    const auto [st, cm, cg, ent, ftc] =
        step_obc_core(make_state(), 0.0, kEpochJd, 1.0, rt, work, 0.2);
    (void)cm;
    (void)cg;
    (void)ent;
    (void)ftc;
    CHECK(rt.mode_names[static_cast<std::size_t>(st)] == "safe_mode");
  }

  // Validation: negative duration and empty modes are rejected.
  {
    bool threw = false;
    try {
      ACEMonitor(0.1, "ace", std::nullopt, -1.0);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
      ACEMonitor(0.1, "ace", std::nullopt, 0.0, std::vector<std::string>{});
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
  }
}

} // namespace

int main() {
  test_validation_errors();
  test_condition_stack_limit();
  test_hold_for_resets_on_dip_and_fires_after_duration();
  test_hold_for_starts_timer_at_entry_tick();
  test_hold_for_survives_submode_switch();
  test_hold_for_after_condition_entry_counts_from_the_entry();
  test_leaf_hold_for_restarts_when_its_leaf_is_reentered();
  test_mission_time_after();
  test_ground_station_elevation_above_and_invert();
  test_sun_angle_below_and_above();
  test_altitude_below_and_above();
  test_wheel_saturation_below_and_above();
  test_estimator_failure_uses_a_separate_latch_and_timer();
  test_rate_error_and_estimator_valid();
  test_new_fdir_monitors();
  test_ace_monitor_debounce_and_scope();
  return 0;
}
