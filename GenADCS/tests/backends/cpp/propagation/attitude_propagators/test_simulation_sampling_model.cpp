// Each estimator measures through its own model satellite's sensors, not the
// plant's.
//
// A star tracker mounted without misalignment reads the true attitude. A
// filter that believes it is misaligned by M solves C(M) C(q_est) = C(q), so
// one confident update leaves C(q_est) = C(M)^T C(q). C(q) is the
// inertial-to-body DCM of a scalar-first quaternion, coded here by hand.
#include "propagation/attitude_propagators/simulation_sampling.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using namespace omni::propagation;
namespace sensors = omni::hardware::sensors;
namespace est = omni::hardware::estimator;

void check(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

Eigen::Matrix3d dcm(const Eigen::Vector4d &q_in) {
  const Eigen::Vector4d q = q_in.normalized();
  const double w = q[0];
  const Eigen::Vector3d v = q.tail<3>();
  Eigen::Matrix3d skew;
  skew << 0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0;
  return (w * w - v.dot(v)) * Eigen::Matrix3d::Identity() +
         2.0 * v * v.transpose() + 2.0 * w * skew;
}

double angle(const Eigen::Matrix3d &c) {
  return std::acos(std::clamp(0.5 * (c.trace() - 1.0), -1.0, 1.0));
}

sensors::AutonomousStarTracker tracker(const std::array<double, 4> &mis) {
  return sensors::AutonomousStarTracker(
      {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, mis, 10.0,
      {{{1e-14, 0.0, 0.0}, {0.0, 1e-14, 0.0}, {0.0, 0.0, 1e-14}}},
      {0.0, 0.0, 0.0}, 0.1);  // 0.1 rad Sun and Earth exclusion cone
}

Runtime runtime() {
  Runtime r;
  r.mu = 3.986004418e14;
  r.radius = 6378137.0;
  r.inertia = Eigen::Vector3d(0.03, 0.04, 0.05).asDiagonal();
  r.inverse_inertia = r.inertia.inverse();
  r.wheel_axes = Eigen::Matrix3d::Identity();
  r.wheel_inertias = Eigen::Vector3d::Constant(1e-5);
  r.wheel_commands = Eigen::Vector3d::Zero();
  r.wheel_max_momentum = Eigen::Vector3d::Constant(0.05);
  r.mtq_axes.resize(0, 3);
  r.mtq_max_dipole.resize(0);
  r.dipole_commands.resize(0);
  r.inverse_bus_inertia =
      (r.inertia - 1e-5 * Eigen::Matrix3d::Identity()).inverse();
  return r;
}

Eigen::Vector4d estimate_after_one_update(const ModelSatellite *model,
                                          const Eigen::Vector4d &q_true) {
  Runtime r = runtime();
  Eigen::VectorXd state = Eigen::VectorXd::Zero(16);
  state.head<4>() = q_true;
  state[7] = 7e6;
  state[11] = 7.5e3;
  Eigen::VectorXd p0(6);
  p0 << 1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4;
  const est::AttitudeMEKF mekf(q_true, Eigen::Vector3d::Zero(),
                               Eigen::MatrixXd(p0.asDiagonal()),
                               1e-8 * Eigen::Matrix3d::Identity());
  EstimatorModels models;
  if (model)
    models[&mekf] = *model;
  SimulationSampler sampler(r, {tracker({1.0, 0.0, 0.0, 0.0})}, &mekf,
                            2461000.5, 7, {}, {}, nullptr, true, &models);
  sampler.sample(state, 0.0, 0);
  return sampler.estimate().quaternion;
}

ModelSatellite tilted_model(const std::array<double, 4> &mis) {
  ModelSatellite model;
  model.sensors = {tracker(mis)};
  model.inertia = runtime().inertia;
  model.wheel_axes = Eigen::Matrix3d::Identity();
  model.wheel_inertias = Eigen::Vector3d::Constant(1e-5);
  model.wheel_max_torque = Eigen::Vector3d::Constant(5e-3);
  model.mtq_axes.resize(0, 3);
  model.mtq_max_dipole.resize(0);
  return model;
}

// Two estimators of one run, each with its own model: a switch changes the
// measurement model with the estimator. After a reset and one confident
// update, estimator k reports C(M_k)^T C(q).
void each_estimator_keeps_its_own_model() {
  const double tilt_a = 1e-3, tilt_b = 3e-3;
  const std::array<double, 4> mis_a{std::cos(tilt_a / 2.0), 0.0, 0.0,
                                    std::sin(tilt_a / 2.0)};
  const std::array<double, 4> mis_b{std::cos(tilt_b / 2.0),
                                    std::sin(tilt_b / 2.0), 0.0, 0.0};
  Eigen::Vector4d q_true(0.9, 0.1, -0.3, 0.2);
  q_true.normalize();
  Runtime r = runtime();
  Eigen::VectorXd state = Eigen::VectorXd::Zero(16);
  state.head<4>() = q_true;
  state[7] = 7e6;
  state[11] = 7.5e3;
  Eigen::VectorXd p0(6);
  p0 << 1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4;
  const est::AttitudeMEKF first(q_true, Eigen::Vector3d::Zero(),
                                Eigen::MatrixXd(p0.asDiagonal()),
                                1e-8 * Eigen::Matrix3d::Identity());
  const est::AttitudeMEKF second(q_true, Eigen::Vector3d::Zero(),
                                 Eigen::MatrixXd(p0.asDiagonal()),
                                 1e-8 * Eigen::Matrix3d::Identity());
  const est::AttitudeMEKF plain(q_true, Eigen::Vector3d::Zero(),
                                Eigen::MatrixXd(p0.asDiagonal()),
                                1e-8 * Eigen::Matrix3d::Identity());
  EstimatorModels models;
  models[&first] = tilted_model(mis_a);
  models[&second] = tilted_model(mis_b);
  SimulationSampler sampler(r, {tracker({1.0, 0.0, 0.0, 0.0})}, &first,
                            2461000.5, 7, {}, {&second, &plain}, nullptr, true,
                            &models);
  const auto expected = [&](const std::array<double, 4> &mis) {
    const Eigen::Vector4d m(mis[0], mis[1], mis[2], mis[3]);
    return Eigen::Matrix3d(dcm(m).transpose() * dcm(q_true));
  };
  sampler.sample(state, 0.0, 0);
  check(angle(dcm(sampler.estimate().quaternion) *
              expected(mis_a).transpose()) < 1e-6,
        "the first estimator must follow its own model");
  sampler.switch_estimator(&second, true);
  sampler.sample(state, 1.0, 1);
  check(angle(dcm(sampler.estimate().quaternion) *
              expected(mis_b).transpose()) < 1e-6,
        "the second estimator must follow its own model");
  sampler.switch_estimator(&plain, true);
  sampler.sample(state, 2.0, 2);
  check(angle(dcm(sampler.estimate().quaternion) * dcm(q_true).transpose()) <
            1e-6,
        "an estimator without a model must measure through the plant");
  sampler.switch_estimator(&first, true);
  sampler.sample(state, 3.0, 3);
  check(angle(dcm(sampler.estimate().quaternion) *
              expected(mis_a).transpose()) < 1e-6,
        "switching back must restore the first estimator's model");
}

// A copied run owns different output matrices. Switching back to the filter
// also replaces the per-estimator matrices in the original run.
template <class Filter> void diagnostics_follow_the_active_sampler() {
  auto r = runtime();
  const Eigen::Vector4d q = Eigen::Vector4d(0.9, 0.1, -0.3, 0.2).normalized();
  Eigen::VectorXd state = Eigen::VectorXd::Zero(16);
  state.head<4>() = q;
  state[7] = 7e6;
  state[11] = 7.5e3;
  const auto psd = 1e-8 * Eigen::Matrix3d::Identity();
  const est::Matrix6 p = 1e-3 * est::Matrix6::Identity();
  const Filter ukf(q, Eigen::Vector3d::Zero(), p, psd);
  const est::AttitudeMEKF mekf(q, Eigen::Vector3d::Zero(), p, psd);
  SimulationSampler sampler(r, {tracker({1.0, 0.0, 0.0, 0.0})}, &ukf,
                            2461000.5, 7,
                            {"estimated_attitude", "measurement_innovation"},
                            {&mekf});
  sampler.allocate(3);
  sampler.sample(state, 0.0, 0);
  auto copy = sampler;
  auto check_row = [](SimulationSampler &run, int row) {
    run.record(row);
    check(run.output.at("estimated_attitude").row(row).transpose() ==
              run.estimate().quaternion,
          "the active sampler must record its own estimate");
    check(run.output.at("measurement_innovation").row(row).allFinite(),
          "the active sampler must record its own tracker innovation");
  };
  copy.sample(state, 1.0, 1);
  check_row(copy, 1);
  auto moved = std::move(copy);
  moved.sample(state, 2.0, 2);
  check_row(moved, 2);
  check_row(sampler, 0);
  sampler.switch_estimator(&mekf, true);
  sampler.sample(state, 1.0, 1);
  sampler.switch_estimator(&ukf, true);
  sampler.sample(state, 2.0, 2);
  check_row(sampler, 2);
}

// Two gyro axes correlated to 1 - 1e-14 make the innovation covariance singular
// when the prior rate is exactly known, so every update is skipped.
void copied_samplers_count_their_own_skips() {
  auto r = runtime();
  Eigen::VectorXd state = Eigen::VectorXd::Zero(16);
  state[0] = 1.0;
  state[7] = 7e6;
  state[11] = 7.5e3;
  const double c = 1e-6 * (1.0 - 1e-14);
  const sensors::Gyroscope gyro({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, 10.0,
                                {{{1e-6, c, 0.0}, {c, 1e-6, 0.0}, {0.0, 0.0, 1e-6}}},
                                {0.0, 0.0, 0.0});
  est::Matrix6 p = est::Matrix6::Zero();
  p.topLeftCorner<3, 3>() = 1e-4 * Eigen::Matrix3d::Identity();
  const est::AttitudeMEKF mekf(state.head<4>(), Eigen::Vector3d::Zero(), p,
                               Eigen::Matrix3d::Zero());
  SimulationSampler sampler(r, {gyro}, &mekf, 2461000.5, 7, {"skipped_measurements"});
  sampler.allocate(4);
  auto count = [](SimulationSampler &run, int row) {
    run.record(row);
    return run.output.at("skipped_measurements")(row, 0);
  };
  sampler.sample(state, 0.0, 0);
  check(count(sampler, 0) == 1.0, "the first skip must be counted");
  auto copy = sampler;
  copy.sample(state, 1.0, 1);
  copy.sample(state, 2.0, 2);
  check(count(copy, 2) == 3.0, "a copy must continue from the count it had");
  check(count(sampler, 1) == 1.0, "a copy must not count for the original");
  auto moved = std::move(copy);
  moved.sample(state, 3.0, 3);
  check(count(moved, 3) == 4.0, "a moved sampler must keep its count");
}

void estimator_uses_model_misalignment() {
  const double tilt = 1e-3;
  const std::array<double, 4> mis{std::cos(tilt / 2.0), 0.0, 0.0,
                                  std::sin(tilt / 2.0)};
  Eigen::Vector4d q_true(0.9, 0.1, -0.3, 0.2);
  q_true.normalize();
  const ModelSatellite model = tilted_model(mis);

  const Eigen::Vector4d own = estimate_after_one_update(nullptr, q_true);
  check(angle(dcm(own) * dcm(q_true).transpose()) < 1e-6,
        "without a model the estimate must stay on the truth");

  const Eigen::Vector4d believed = estimate_after_one_update(&model, q_true);
  const Eigen::Vector4d m(mis[0], mis[1], mis[2], mis[3]);
  const Eigen::Matrix3d expected = dcm(m).transpose() * dcm(q_true);
  check(angle(dcm(believed) * expected.transpose()) < 1e-6,
        "the estimate must follow the model's misalignment");
  check(std::abs(angle(dcm(believed) * dcm(q_true).transpose()) - tilt) < 1e-6,
        "the estimate must be the model misalignment away from the truth");
}

void model_must_list_the_same_devices() {
  Runtime r = runtime();
  Eigen::VectorXd p0(6);
  p0 << 1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4;
  const est::AttitudeMEKF mekf(Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
                               Eigen::Vector3d::Zero(),
                               Eigen::MatrixXd(p0.asDiagonal()),
                               1e-8 * Eigen::Matrix3d::Identity());
  ModelSatellite model;
  model.wheel_axes = Eigen::Matrix3d::Identity();
  model.wheel_inertias = Eigen::Vector3d::Constant(1e-5);
  model.mtq_axes.resize(0, 3);
  EstimatorModels models;
  models[&mekf] = model;
  bool threw = false;
  try {
    SimulationSampler sampler(r, {tracker({1.0, 0.0, 0.0, 0.0})}, &mekf,
                              2461000.5, 7, {}, {}, nullptr, true, &models);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  check(threw, "a model without the plant's sensors must be rejected");
  model.sensors = {tracker({1.0, 0.0, 0.0, 0.0})};
  model.wheel_axes = Eigen::MatrixXd::Identity(2, 3);
  model.wheel_inertias = Eigen::Vector2d::Constant(1e-5);
  models[&mekf] = model;
  threw = false;
  try {
    SimulationSampler sampler(r, {tracker({1.0, 0.0, 0.0, 0.0})}, &mekf,
                              2461000.5, 7, {}, {}, nullptr, true, &models);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  check(threw, "a model without the plant's wheels must be rejected");
}

void numerical_failure_requires_a_new_prior() {
  Runtime r = runtime();
  Eigen::VectorXd state = Eigen::VectorXd::Zero(16);
  state[0] = 1.0;
  state[7] = 7e6;
  state[11] = 7.5e3;
  // A finite PSD prior. With constant rate the attitude variance grows
  // by dt^2 * 1e300, exceeding double range after 1e6 seconds.
  const auto options = est::PropagationOptions::make("constant_rate");
  est::Matrix6 covariance = est::Matrix6::Zero();
  covariance(5, 5) = 1e300;
  const est::AttitudeMEKF filter(Eigen::Vector4d::UnitX(), Eigen::Vector3d::Zero(), covariance,
                                 Eigen::Matrix3d::Zero(), {}, options);
  const Eigen::Vector3d fresh_rate(0, 0, 0.01);
  const est::AttitudeMEKF fresh(Eigen::Vector4d::UnitX(), fresh_rate, est::Matrix6::Identity(),
                                Eigen::Matrix3d::Zero(), {}, options);
  for (bool recover : {false, true}) {
    SimulationSampler sampler(r, {}, &filter, 2461000.5, 7,
                              {"estimated_attitude", "estimated_covariance"});
    sampler.allocate(1);
    sampler.set_estimator_recovery(recover);
    sampler.sample(state, 0.0, 0);
    check(sampler.estimator_valid(), "a large finite variance is valid");
    try {
      sampler.sample(state, 1e6, 1);
      check(recover, "the default must stop on a non-finite covariance");
    } catch (const est::EstimatorFailure &e) {
      const std::string message = e.what();
      check(!recover && message.find("AttitudeMEKF") != std::string::npos &&
                message.find("tick 1") != std::string::npos,
            "the error must identify the filter and tick");
      continue;
    }
    sampler.record(0);
    check(sampler.estimator_failed() && !sampler.estimator_valid(), "numerical failure must latch");
    check(sampler.output.at("estimated_attitude").array().isNaN().all() &&
              sampler.output.at("estimated_covariance").array().isNaN().all(),
          "no partial estimate may be recorded");
    sampler.switch_estimator(nullptr);
    sampler.sample(state, 1e6 + 1, 2);
    check(sampler.estimator_failed(), "disabling cannot acknowledge a fault");
    sampler.switch_estimator(&fresh);
    check(sampler.estimator_failed(), "verify a fresh result before clearing");
    sampler.sample(state, 1e6 + 2, 3);
    check(sampler.estimator_valid() && sampler.estimate().rate == fresh_rate,
          "a successful replacement uses its own prior");
  }
}

// For spherical inertia J and one active z wheel, the transverse rate
// rotates by the integral of h(t) / J. The z rate follows angular impulse.
void wheel_momentum_spans_a_thruster_switch() {
  Runtime r = runtime();
  r.inertia.setIdentity();
  r.inverse_inertia.setIdentity();
  r.inverse_bus_inertia = r.inertia / (1.0 - 1e-5);
  r.wheel_commands[2] = -0.16;
  r.thruster_arms = Eigen::RowVector3d::UnitX();
  r.thruster_axes = Eigen::RowVector3d::UnitY();
  r.thruster_thrust = Eigen::VectorXd::Constant(1, 0.016);
  r.thruster_enabled = {true};
  const Eigen::Vector4d q(1.0, 0.0, 0.0, 0.0);
  const Eigen::Vector3d rate(0.25, 0.0, 0.0);
  const est::AugmentedAttitudeMEKF filter(
      q, rate, Eigen::MatrixXd::Identity(9, 9), Eigen::Matrix3d::Zero(), true, 0.0, {},
      std::nullopt, false, std::nullopt, est::Vector6::Zero(), false, std::nullopt,
      Eigen::Vector3d::Zero(), true, std::nullopt, Eigen::Vector3d::Zero(), std::nullopt, {},
      "dynamics", {"thruster"});
  SimulationSampler sampler(r, {}, nullptr, 2461000.5, 7, {}, {&filter});
  Eigen::VectorXd state = Eigen::VectorXd::Zero(16);
  state.head<4>() = q;
  state.segment<3>(4) = rate;
  state[7] = 7e6;
  state[15] = 0.01;
  sampler.sample(state, 0.0, 0);

  // The wheel fills just as the thruster switches off. Its request stays
  // unchanged but its momentum stays at the limit for the next half second.
  state[15] = 0.05;
  sampler.remember_actuator_switch(state, 0.25, {}, {}, {false});
  r.thruster_enabled = {false};
  sampler.switch_estimator(&filter, true);
  sampler.sample(state, 0.75, 1);

  const double phase = 0.25 * (0.01 + 0.05) / 2.0 + 0.5 * 0.05;
  const Eigen::Vector3d expected(0.25 * std::cos(phase), 0.25 * std::sin(phase),
                                 0.25 * 0.016 + 0.01 - 0.05);
  check((sampler.estimate().rate - expected).norm() < 1e-9,
        "propagate each wheel segment and count both impulses once");
}

void signed_encoder_and_wandering_bias() {
  Runtime r = runtime();
  r.onboard_inputs = OnboardInputs{false, false, true, false, 0};
  r.wheel_inertias.setConstant(1.0 / 1024.0);
  r.wheel_speed_sensors.resize(3);
  auto &primary = r.wheel_speed_sensors[0];
  primary.resolution = 0.5;
  primary.bias = 0.25;
  primary.lower = -1.0;
  primary.upper = 0.625;
  primary.drift = 1.0;
  primary.scale_error = 0.5;
  r.wheel_speed_sensors[1].bias = -0.25;
  r.wheel_speed_sensors[1].walk = 0.01;
  r.wheel_speed_sensors[2].enabled = false;
  Vector state = Vector::Zero(16);
  state[0] = 1.0;
  state[7] = 7.0e6;
  state[13] = -2.0 / 1024.0;
  SimulationSampler sampler(r, {}, nullptr, 2461000.5, 42, {});
  check(sampler.wheel_speeds().array().isNaN().all(), "no speed before the initial sample");
  sampler.sample(state, 0.0, 0);
  // -2 * 1.5 + 0.25 = -2.75 rad/s, halfway between -2.5 and -3.
  check(sampler.wheel_speeds()[0] == -3.0 && sampler.wheel_speeds()[1] == -0.25 &&
            std::isnan(sampler.wheel_speeds()[2]),
        "signed quantization, initial bias and disabled encoder");
  auto copy = sampler;
  sampler.sample(state, 1.0, 1);
  check(sampler.wheel_speeds()[0] == -2.5, "clamp drift before quantizing");
  check(sampler.wheel_speeds()[1] != -0.25, "advance the walk after the first sample");
  check(copy.wheel_speeds()[1] == -0.25, "sampler copies own their bias history");
  copy.sample(state, 1.0, 1);
  check(copy.wheel_speeds()[1] == sampler.wheel_speeds()[1], "same seed gives the same walk");
}

void encoder_count_at_halfway() {
  Runtime r = runtime();
  r.onboard_inputs = OnboardInputs{false, false, true, false, 0};
  r.wheel_inertias.setConstant(1.0 / 1024.0);
  r.wheel_speed_sensors.resize(3);
  for (auto &sensor : r.wheel_speed_sensors) {
    sensor.resolution = 1.0;
    sensor.bias = -3.0;
  }
  r.wheel_speed_sensors[0].scale_error = -0.3;
  r.wheel_speed_sensors[1].drift = 0.7;
  SimulationSampler sampler(r, {}, nullptr, 2461000.5, 42, {});
  Vector state = Vector::Zero(16);
  state[0] = 1.0;
  state[7] = 7.0e6;
  state[13] = 5.0 / 1024.0;
  sampler.sample(state, 0.0, 0);
  sampler.sample(state, 5.0, 1);
  // The separately rounded 0.7 * 5 - 3 is exactly a half count. Fused
  // multiplication gives slightly less, changing the reported speed by one.
  check(sampler.wheel_speeds()[1] == 1.0, "round the drift before accumulating bias");
  check(sampler.wheel_speeds()[0] == 1.0, "round the scaled speed before adding bias");
}

void dynamics_use_the_measured_speed_and_assumed_rotor() {
  Runtime r = runtime();
  r.onboard_inputs = OnboardInputs{false, false, true, false, 0};
  r.wheel_speed_sensors.resize(3);
  r.wheel_speed_sensors[2].bias = 100.0;
  const Eigen::Vector4d q = Eigen::Vector4d::UnitX();
  const Eigen::Vector3d rate(0.25, 0.0, 0.0);
  const est::AttitudeMEKF filter(q, rate, Eigen::MatrixXd::Identity(6, 6), Eigen::Matrix3d::Zero(),
                                 {}, est::PropagationOptions::make("dynamics"));
  ModelSatellite model;
  model.wheel_axes = r.wheel_axes;
  model.wheel_inertias = Eigen::Vector3d::Constant(2e-5);
  model.mtq_axes = r.mtq_axes;
  EstimatorModels models{{&filter, model}};
  SimulationSampler sampler(r, {}, &filter, 2461000.5, 7, {}, {}, nullptr, true, &models);
  Vector state = Vector::Zero(16);
  state.head<4>() = q;
  state[7] = 7e6;
  state[15] = 0.001;
  sampler.sample(state, 0.0, 0);
  state[15] = -0.001;
  sampler.sample(state, 0.5, 1);

  // The initial encoder reads 100 + 100 rad/s. With three equal rotors,
  // J_bus is spherical and h + J_rotor * w is constant for zero commands.
  // The rate therefore rotates about that fixed axis. The end reading
  // belongs to the next interval and cannot change this prediction.
  const Eigen::Vector3d axis = 2e-5 * (rate + 200.0 * Eigen::Vector3d::UnitZ());
  const double phase = axis.norm() * 0.5 / (1.0 - 2e-5);
  const Eigen::Vector3d expected = Eigen::AngleAxisd(phase, axis.normalized()) * rate;
  check((sampler.estimate().rate - expected).norm() < 1e-11,
        "the dynamics estimator must use measured speed and its own rotor inertia");
}

void bus_inertia_removes_rotor_spin_inertia() {
  ModelSatellite model;
  model.inertia << 0.03, 0.001, 0.0, 0.001, 0.04, 0.0, 0.0, 0.0, 0.05;
  model.wheel_axes.resize(2, 3);
  model.wheel_axes << 0.6, 0.0, 0.8, 0.0, 1.0, 0.0;
  model.wheel_inertias.resize(2);
  model.wheel_inertias[0] = 2e-4;
  model.wheel_inertias[1] = 1e-4;
  // J - 2e-4 [0.36 0 0.48; 0 0 0; 0.48 0 0.64] - 1e-4 e_y e_y^T.
  Eigen::Matrix3d expected;
  expected << 0.03 - 0.72e-4, 0.001, -0.96e-4, 0.001, 0.04 - 1e-4, 0.0,
      -0.96e-4, 0.0, 0.05 - 1.28e-4;
  check((model.bus_inertia() - expected).cwiseAbs().maxCoeff() < 1e-18,
        "bus inertia must subtract J_w a a^T of every wheel");
}
} // namespace

int main() {
  estimator_uses_model_misalignment();
  each_estimator_keeps_its_own_model();
  diagnostics_follow_the_active_sampler<est::AttitudeBatchedUKF>();
  diagnostics_follow_the_active_sampler<est::AttitudeSequentialUKF>();
  diagnostics_follow_the_active_sampler<est::AttitudeSequentialSRUKF>();
  copied_samplers_count_their_own_skips();
  model_must_list_the_same_devices();
  numerical_failure_requires_a_new_prior();
  wheel_momentum_spans_a_thruster_switch();
  signed_encoder_and_wandering_bias();
  encoder_count_at_halfway();
  dynamics_use_the_measured_speed_and_assumed_rotor();
  bus_inertia_removes_rotor_spin_inertia();
  std::cout << "simulation sampling model tests passed\n";
  return 0;
}
