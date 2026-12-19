// The filters' discrete transitions against Richardson-extrapolated central
// differences of the RK4 step they take (issue #882, part 4).
//
// error_transition (MEKF, augmented MEKF): Phi in the left error, the command
// columns Gamma and the parameter columns, of propagate() with the
// parameters substituted. AttitudeEKF::dynamics_transition: F and Gamma in
// the raw seven-state of propagate(q / |q|, w) with the substep count of the
// prior rate. AttitudeEKF::constant_rate_transition, and the standalone
// augmented prediction's rk4_transition_state against predict_augmented.
// Steps of 0.1 to 2 s and 1 to 23 substeps; drag and SRP only on the slow
// cases, with the panels 0.1 from grazing at both ends of the step.
//
// The reference differences with steps h, h/2, h/4 and removes the h^2 and
// h^4 terms. Tolerance: 1e-9 of the largest entry of each block plus 1e-11,
// the reference's rounding: about 2e-15 of the propagated state over steps
// down to 1e-4, times about 3 from the extrapolation. The steps are large
// where the map is nearly linear (commands, dipole, torque: 0.1 of the
// entry) to keep that floor low.
//
// The unscented filters (issue #926) add held command noise through the same
// command columns: the covariance a prediction gains from control noise is
// checked against Gamma diag(sigma^2) Gamma^T with the differenced Gamma.
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_batched_ukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_ekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_srukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_ukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_mekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_srukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_ukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_process.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/process_model.hpp"
#include "helpers/math/rotations/attitude_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <utility>
#include <vector>

using namespace omni::hardware::estimator;
using V3 = Eigen::Vector3d;
using V4 = Eigen::Vector4d;
using Layout = std::array<Eigen::Index, 8>;

namespace {
constexpr double kTolerance = 1e-9;
constexpr double kRounding = 1e-11;
constexpr double kMu = 3.986004418e14;

Eigen::VectorXd richardson(const std::function<Eigen::VectorXd(double)> &f, double h) {
  auto central = [&](double step) { return ((f(step) - f(-step)) / (2.0 * step)).eval(); };
  const Eigen::VectorXd d1 = central(h), d2 = central(h / 2), d3 = central(h / 4);
  const Eigen::VectorXd r1 = (4.0 * d2 - d1) / 3.0;
  const Eigen::VectorXd r2 = (4.0 * d3 - d2) / 3.0;
  return (16.0 * r2 - r1) / 15.0;
}

V4 left(const V4 &q, const V3 &e) {
  return omni::math::vec(omni::math::expmap(e) * omni::math::quat(q));
}

// [Log(q (x) reference^-1), w]: the left error about `reference`.
Eigen::VectorXd error(const V4 &q, const V3 &w, const V4 &reference) {
  Eigen::VectorXd result(6);
  result.head<3>() =
      omni::math::logmap(omni::math::quat(q) * omni::math::quat(reference).conjugate());
  result.tail<3>() = w;
  return result;
}

// Each column block on its own scale.
void check_blocks(const Eigen::MatrixXd &actual, const Eigen::MatrixXd &expected,
                  const std::vector<std::pair<Eigen::Index, Eigen::Index>> &blocks) {
  CHECK(actual.rows() == expected.rows() && actual.cols() == expected.cols());
  for (const auto &[first, width] : blocks) {
    if (width == 0)
      continue;
    const double scale = expected.middleCols(first, width).cwiseAbs().maxCoeff();
    const double diff =
        (actual.middleCols(first, width) - expected.middleCols(first, width)).cwiseAbs().maxCoeff();
    CHECK(diff < kTolerance * scale + kRounding);
  }
}

struct Random {
  std::mt19937 engine;
  explicit Random(unsigned seed) : engine(seed) {}
  double normal() { return std::normal_distribution<double>()(engine); }
  double uniform(double a, double b) {
    return std::uniform_real_distribution<double>(a, b)(engine);
  }
  V3 vector() { return V3(normal(), normal(), normal()); }
  V3 unit() { return vector().normalized(); }
  V4 quaternion() { return V4(normal(), normal(), normal(), normal()).normalized(); }
};

// Three wheels, three magnetorquers, six panels; inertia, dipole, torque and
// two biases augmented.
struct Case {
  unsigned flags = 0;
  Eigen::Matrix3d inertia;
  Eigen::MatrixXd wheel_axes = Eigen::MatrixXd(3, 3), mtq_axes = Eigen::Matrix3d::Identity();
  Eigen::VectorXd wheel_inertias = Eigen::VectorXd(3);
  Eigen::MatrixXd normals = Eigen::MatrixXd(6, 3), arms = Eigen::MatrixXd(6, 3),
                  optical = Eigen::MatrixXd(6, 3);
  Eigen::VectorXd areas = Eigen::VectorXd(6), drag = Eigen::VectorXd(6);
  V3 dipole;
  ProcessInputs inputs;
  Layout meta{2, 1, 2, 1, 8, 1, 11, 14};
  Eigen::VectorXd state = Eigen::VectorXd(14);
  V4 q;
  V3 w;

  // `noise`: one-sigma command noise, wheels then magnetorquers.
  ProcessModel model(const Eigen::VectorXd &noise = Eigen::VectorXd::Zero(6)) const {
    return ProcessModel(flags, inertia, wheel_axes, wheel_inertias, mtq_axes, noise, normals, arms,
                        areas, drag, optical, dipole, kMu);
  }
  // propagate() with the commands u and the parameters s substituted.
  std::pair<V4, V3> propagate_with(const V4 &x, const V3 &v, const Eigen::VectorXd &u,
                                   const Eigen::VectorXd &s, double dt, int steps) const {
    ProcessInputs local = inputs;
    local.commands = u;
    AugmentedProcess process(model(), local, meta);
    process.acceleration(x, v, s);
    return propagate(x, v, process.model(), process.inputs(), dt, steps);
  }
  bool clear(const V4 &x) const {
    const Eigen::Matrix3d rot = omni::math::quat(x).normalized().toRotationMatrix();
    const std::array<V3, 2> directions = {
        V3(rot * inputs.start.segment<3>(3).normalized()),
        V3(rot * (V3(inputs.end.segment<3>(9)) - V3(inputs.start.segment<3>(0))).normalized())};
    for (const V3 &d : directions)
      if ((normals * d).cwiseAbs().minCoeff() < 0.1)
        return false;
    return true;
  }
};

// |w| dt = angle; panels (drag, SRP) only when `panels`.
Case make_case(unsigned seed, double dt, double angle, bool panels) {
  Random rng(seed);
  Case c;
  c.flags = kGravityGradient | kResidualDipole | kThruster | (panels ? kDrag | kSrp : 0u);
  c.inertia =
      V3(rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2)).asDiagonal();
  c.inertia(0, 1) = c.inertia(1, 0) = rng.uniform(-0.005, 0.005);
  c.inertia(0, 2) = c.inertia(2, 0) = rng.uniform(-0.005, 0.005);
  c.inertia(1, 2) = c.inertia(2, 1) = rng.uniform(-0.005, 0.005);
  for (int i = 0; i < 3; ++i) {
    c.wheel_axes.row(i) = rng.unit().transpose();
    c.wheel_inertias[i] = rng.uniform(1e-5, 1e-4);
  }
  for (int i = 0; i < 6; ++i) {
    c.normals.row(i) = rng.unit().transpose();
    c.arms.row(i) = 0.1 * rng.vector().transpose();
    c.areas[i] = rng.uniform(0.01, 0.1);
    c.drag[i] = rng.uniform(1.8, 2.6);
    const V3 o(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0, 1));
    c.optical.row(i) = (o / o.sum()).transpose();
  }
  c.dipole = 0.02 * rng.vector();
  ProcessInputs &u = c.inputs;
  u.commands.resize(6);
  for (int i = 0; i < 3; ++i)
    u.commands[i] = 1e-4 * rng.normal();
  for (int i = 3; i < 6; ++i)
    u.commands[i] = 0.2 * rng.normal();
  u.momentum = 1e-2 * Eigen::VectorXd::NullaryExpr(3, [&]() { return rng.normal(); });
  const V3 position = 7.0e6 * rng.unit();
  u.start.segment<3>(0) = position;
  u.end.segment<3>(0) = position + 7.5e3 * rng.unit();
  u.start.segment<3>(3) = u.end.segment<3>(3) = 7.6e3 * rng.unit();
  u.start.segment<3>(6) = 3e-5 * rng.vector();
  u.end.segment<3>(6) = u.start.segment<3>(6) + 1e-7 * rng.vector();
  u.end.segment<3>(9) = 1.496e11 * rng.unit();
  u.end[12] = 1e-11;
  u.end[13] = 1.0;
  u.end.segment<3>(14) = 1e-5 * rng.vector();
  c.state = 0.01 * Eigen::VectorXd::NullaryExpr(14, [&]() { return rng.normal(); });
  const Eigen::Matrix3d j = c.inertia * rng.uniform(0.9, 1.1);
  c.state.segment<6>(2) << j(0, 0), j(1, 1), j(2, 2), j(0, 1), j(0, 2), j(1, 2);
  c.state.segment<3>(11) = 1e-5 * rng.vector();
  for (int attempt = 0; attempt < 10000; ++attempt) {
    c.q = rng.quaternion();
    c.w = angle / dt * rng.unit();
    if (!panels)
      return c;
    const V4 end = c.propagate_with(c.q, c.w, c.inputs.commands, c.state, dt, 0).first;
    if (c.clear(c.q) && c.clear(end))
      return c;
  }
  throw std::runtime_error("no attitude away from grazing incidence");
}

struct Config {
  double dt, angle;
  bool panels;
};
const std::vector<Config> kConfigs = {
    {0.1, 0.005, true}, {1.0, 0.05, true}, {2.0, 0.35, false}, {1.0, 2.25, false}};

// error_transition: [Phi, Gamma, P] against the left-error derivative of the mean.
void error_transition_matches_the_rk4_step() {
  for (const Config &config : kConfigs) {
    for (unsigned seed = 0; seed < 3; ++seed) {
      const Case c = make_case(seed, config.dt, config.angle, config.panels);
      const double dt = config.dt;
      AugmentedProcess process(c.model(), c.inputs, c.meta);
      process.acceleration(c.q, c.w, c.state);
      const ErrorTransition t =
          error_transition(c.q, c.w, process.model(), process.inputs(), dt, c.meta, 14);
      const auto mean = c.propagate_with(c.q, c.w, c.inputs.commands, c.state, dt, 0);
      CHECK(t.quaternion == mean.first && t.rate == mean.second);
      const Eigen::VectorXd &u0 = c.inputs.commands;
      auto f = [&](const V4 &x, const V3 &v, const Eigen::VectorXd &u, const Eigen::VectorXd &s) {
        const auto [qn, wn] = c.propagate_with(x, v, u, s, dt, 0);
        return error(qn, wn, mean.first);
      };
      Eigen::MatrixXd expected(6, 6 + 6 + 14);
      for (int j = 0; j < 3; ++j) {
        expected.col(j) = richardson(
            [&](double h) -> Eigen::VectorXd {
              return f(left(c.q, h * V3::Unit(j)), c.w, u0, c.state);
            },
            1e-3);
        expected.col(3 + j) = richardson(
            [&](double h) -> Eigen::VectorXd { return f(c.q, c.w + h * V3::Unit(j), u0, c.state); },
            1e-4);
      }
      for (int j = 0; j < 6; ++j) {
        expected.col(6 + j) = richardson(
            [&](double h) -> Eigen::VectorXd {
              Eigen::VectorXd u = u0;
              u[j] += h;
              return f(c.q, c.w, u, c.state);
            },
            0.1 * std::max(1e-3, std::abs(u0[j])));
      }
      for (int j = 0; j < 14; ++j) {
        expected.col(12 + j) = richardson(
            [&](double h) -> Eigen::VectorXd {
              Eigen::VectorXd s = c.state;
              s[j] += h;
              return f(c.q, c.w, u0, s);
            },
            (j >= 2 && j < 8 ? 1e-2 : 0.1) * std::max(0.01, std::abs(c.state[j])));
      }
      Eigen::MatrixXd actual(6, 26);
      actual << t.phi, t.gamma, t.parameters;
      CHECK(t.parameters.leftCols<2>().cwiseAbs().maxCoeff() == 0.0);
      check_blocks(actual, expected,
                   {{0, 3}, {3, 3}, {6, 3}, {9, 3}, {12, 2}, {14, 6}, {20, 3}, {23, 3}});
    }
  }
}

// AttitudeEKF::dynamics_transition: [F, Gamma] in the raw seven-state.
void ekf_dynamics_transition_matches_the_rk4_step() {
  for (const Config &config : kConfigs) {
    for (unsigned seed = 0; seed < 3; ++seed) {
      Case c = make_case(seed, config.dt, config.angle, config.panels);
      c.meta = Layout{};
      c.state.resize(0);
      const double dt = config.dt;
      const V4 raw = 1.3 * c.q;
      const EKFTransition t = AttitudeEKF::dynamics_transition(raw, c.w, c.model(), c.inputs, dt);
      const int steps = substeps(c.w, dt);
      const V4 mean = c.propagate_with(c.q, c.w, c.inputs.commands, c.state, dt, steps).first;
      const double sign = mean.dot(c.q) < 0.0 ? -1.0 : 1.0;
      CHECK(t.quaternion.dot(c.q) >= 0.0);
      auto f = [&](const Eigen::Matrix<double, 7, 1> &x, const Eigen::VectorXd &u) {
        const auto [qn, wn] =
            c.propagate_with(V4(x.head<4>().normalized()), V3(x.tail<3>()), u, c.state, dt, steps);
        Eigen::VectorXd result(7);
        result << sign * qn, wn;
        return result;
      };
      Eigen::Matrix<double, 7, 1> x0;
      x0 << raw, c.w;
      Eigen::MatrixXd expected(7, 13);
      for (int j = 0; j < 7; ++j) {
        expected.col(j) = richardson(
            [&](double h) -> Eigen::VectorXd {
              Eigen::Matrix<double, 7, 1> x = x0;
              x[j] += h;
              return f(x, c.inputs.commands);
            },
            1e-4);
      }
      for (int j = 0; j < 6; ++j) {
        expected.col(7 + j) = richardson(
            [&](double h) -> Eigen::VectorXd {
              Eigen::VectorXd u = c.inputs.commands;
              u[j] += h;
              return f(x0, u);
            },
            0.1 * std::max(1e-3, std::abs(c.inputs.commands[j])));
      }
      Eigen::MatrixXd actual(7, 13);
      actual << t.f, t.gamma;
      check_blocks(actual, expected, {{0, 4}, {4, 3}, {7, 3}, {10, 3}});
    }
  }
}

void ekf_constant_rate_transition_matches_its_step() {
  Random rng(5);
  for (const Config &config : kConfigs) {
    for (int k = 0; k < 4; ++k) {
      const V4 q = rng.uniform(0.5, 2.0) * rng.quaternion();
      const V3 w = config.angle / config.dt * rng.unit();
      const EKFTransition t = AttitudeEKF::constant_rate_transition(q, w, config.dt);
      CHECK(std::abs(t.quaternion.norm() - 1.0) < 1e-15);
      Eigen::Matrix<double, 7, 1> x0;
      x0 << q, w;
      Eigen::MatrixXd expected(7, 7);
      for (int j = 0; j < 7; ++j) {
        expected.col(j) = richardson(
            [&](double h) -> Eigen::VectorXd {
              Eigen::Matrix<double, 7, 1> x = x0;
              x[j] += h;
              const EKFTransition s =
                  AttitudeEKF::constant_rate_transition(x.head<4>(), x.tail<3>(), config.dt);
              const double sign = s.quaternion.dot(t.quaternion) < 0.0 ? -1.0 : 1.0;
              Eigen::VectorXd result(7);
              result << sign * s.quaternion, s.rate;
              return result;
            },
            1e-4);
      }
      check_blocks(t.f, expected, {{0, 4}, {4, 3}});
    }
  }
}

// rk4_transition_state against predict_augmented's mean.
void standalone_transition_matches_the_prediction() {
  const Layout meta{2, 1, 2, 1, 8, 1, 11, 14};
  for (const double dt : {0.1, 1.0, 5.0}) {
    for (unsigned seed = 0; seed < 3; ++seed) {
      Random rng(100 + seed);
      Eigen::Matrix3d nominal =
          V3(rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2)).asDiagonal();
      nominal(0, 1) = nominal(1, 0) = 0.004;
      Eigen::VectorXd state =
          0.01 * Eigen::VectorXd::NullaryExpr(14, [&]() { return rng.normal(); });
      const Eigen::Matrix3d j = nominal * rng.uniform(0.9, 1.1);
      state.segment<6>(2) << j(0, 0), j(1, 1), j(2, 2), j(0, 1), j(0, 2), j(1, 2);
      state.segment<3>(11) = 1e-5 * rng.vector();
      const V4 q = rng.quaternion();
      const V3 w = 0.01 * rng.vector();
      const V3 torque = 1e-5 * rng.vector(), momentum = 1e-3 * rng.vector(),
               field = 3e-5 * rng.vector();
      auto mean = [&](const V4 &x, const V3 &v, const Eigen::VectorXd &s) {
        const AugmentedState next = AugmentedAttitudeMEKF::predict_augmented(
            x, v, s, 1e-4 * Eigen::MatrixXd::Identity(20, 20), Eigen::Matrix3d::Zero(),
            Eigen::VectorXd::Zero(14), meta, nominal, torque, momentum, field, dt);
        return std::make_pair(V4(next.quaternion), V3(next.rate));
      };
      const StandaloneTransition t =
          rk4_transition_state(q, w, state, meta, nominal, torque, momentum, field, dt);
      const auto centre = mean(q, w, state);
      CHECK(t.quaternion == centre.first && t.rate == centre.second);
      auto f = [&](const V4 &x, const V3 &v, const Eigen::VectorXd &s) {
        const auto [qn, wn] = mean(x, v, s);
        return error(qn, wn, centre.first);
      };
      Eigen::MatrixXd expected(6, 20);
      for (int k = 0; k < 3; ++k) {
        expected.col(k) = richardson(
            [&](double h) -> Eigen::VectorXd { return f(left(q, h * V3::Unit(k)), w, state); },
            1e-3);
        expected.col(3 + k) = richardson(
            [&](double h) -> Eigen::VectorXd { return f(q, w + h * V3::Unit(k), state); }, 1e-4);
      }
      for (int k = 0; k < 14; ++k) {
        expected.col(6 + k) = richardson(
            [&](double h) -> Eigen::VectorXd {
              Eigen::VectorXd s = state;
              s[k] += h;
              return f(q, w, s);
            },
            (k >= 2 && k < 8 ? 1e-2 : 0.1) * std::max(0.01, std::abs(state[k])));
      }
      check_blocks(t.phi, expected, {{0, 3}, {3, 3}, {8, 6}, {14, 3}, {17, 3}});
      CHECK(t.phi.middleCols(6, 2).cwiseAbs().maxCoeff() == 0.0);
    }
  }
}

// The unscented filters' held command noise (issue #926): the covariance a
// prediction gains from control noise, P+(sigma) - P+(0), is
// Gamma diag(sigma^2) Gamma^T with Gamma = d x+ / d commands of the step the
// prior mean takes, differenced here from propagate(). The plain filters
// predict the model as configured, the augmented ones with their parameters
// substituted. Each column of the reference is good to kTolerance of its
// largest entry plus kRounding; the bound carries that through the product
// and adds the rounding of the predicted covariance. The noise is large
// against the prior so that the difference keeps its digits.
void unscented_filters_add_the_exact_command_noise() {
  const Eigen::Matrix3d psd = V3(2e-9, 3e-9, 4e-9).asDiagonal();
  const V3 zero = V3::Zero();
  for (const Config &config : kConfigs) {
    for (unsigned seed = 0; seed < 2; ++seed) {
      const double dt = config.dt;
      const Case augmented = make_case(seed, dt, config.angle, config.panels);
      Case plain = augmented;
      plain.meta = Layout{};
      plain.state.resize(0);
      Random rng(50 + seed);
      Eigen::VectorXd sigma(6);
      for (int k = 0; k < 6; ++k)
        sigma[k] = (k < 3 ? 1e-4 : 0.5) * rng.uniform(0.5, 1.5);
      const Eigen::VectorXd variance = sigma.array().square().matrix();

      auto gamma = [&](const Case &c) {
        const V4 reference = c.propagate_with(c.q, c.w, c.inputs.commands, c.state, dt, 0).first;
        Eigen::MatrixXd columns(6, 6);
        for (int j = 0; j < 6; ++j) {
          columns.col(j) = richardson(
              [&](double h) -> Eigen::VectorXd {
                Eigen::VectorXd u = c.inputs.commands;
                u[j] += h;
                const auto [qn, wn] = c.propagate_with(c.q, c.w, u, c.state, dt, 0);
                return error(qn, wn, reference);
              },
              0.1 * std::max(1e-3, std::abs(c.inputs.commands[j])));
        }
        return columns;
      };
      // predict(noise) -> P+ of one filter; n = its covariance size.
      auto check = [&](const Eigen::MatrixXd &columns, Eigen::Index n,
                       const std::function<Eigen::MatrixXd(const Eigen::VectorXd &)> &predict) {
        const Eigen::MatrixXd quiet = predict(Eigen::VectorXd::Zero(6));
        const Eigen::MatrixXd noisy = predict(sigma);
        Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(n, n);
        expected.topLeftCorner(6, 6) = columns * variance.asDiagonal() * columns.transpose();
        const Eigen::VectorXd b =
            (kTolerance * columns.cwiseAbs().colwise().maxCoeff().transpose().array() + kRounding)
                .matrix();
        Eigen::VectorXd reach = Eigen::VectorXd::Zero(n);
        reach.head(6) = columns.cwiseAbs() * variance.cwiseProduct(b);
        const Eigen::VectorXd spread = noisy.diagonal().cwiseSqrt();
        const double floor = variance.dot(b.cwiseProduct(b));
        for (Eigen::Index i = 0; i < n; ++i) {
          for (Eigen::Index j = 0; j < n; ++j) {
            const double bound = reach[i] + reach[j] + (i < 6 && j < 6 ? floor : 0.0) +
                                 256.0 * 2.220446049250313e-16 * spread[i] * spread[j];
            CHECK(std::abs(noisy(i, j) - quiet(i, j) - expected(i, j)) < bound);
          }
        }
        CHECK(expected.diagonal().head(6).minCoeff() > 0.0);
        return noisy;
      };

      const Eigen::MatrixXd plain_gamma = gamma(plain);
      const State prior{plain.q, plain.w, 1e-10 * Eigen::MatrixXd::Identity(6, 6)};
      const Eigen::MatrixXd full = check(plain_gamma, 6, [&](const Eigen::VectorXd &noise) {
        return AttitudeSequentialUKF::predict_dynamics(prior, psd, dt, plain.model(noise),
                                                       plain.inputs)
            .covariance;
      });
      const Eigen::MatrixXd root = check(plain_gamma, 6, [&](const Eigen::VectorXd &noise) {
        return AttitudeSequentialSRUKF::predict_dynamics(prior, psd, dt, plain.model(noise),
                                                         plain.inputs)
            .covariance;
      });
      const Eigen::MatrixXd batched = check(plain_gamma, 6, [&](const Eigen::VectorXd &noise) {
        return AttitudeBatchedUKF::predict_dynamics(prior, psd, dt, plain.model(noise),
                                                    plain.inputs)
            .covariance;
      });
      // The square-root form folds the same noise into its QR.
      CHECK((root - full).cwiseAbs().maxCoeff() < 1e-12 * full.cwiseAbs().maxCoeff());
      CHECK((batched - full).cwiseAbs().maxCoeff() < 1e-12 * full.cwiseAbs().maxCoeff());

      const Eigen::MatrixXd augmented_gamma = gamma(augmented);
      const Eigen::MatrixXd p = 1e-10 * Eigen::MatrixXd::Identity(20, 20);
      const Eigen::VectorXd walk = Eigen::VectorXd::Zero(14);
      const Case &c = augmented;
      const Eigen::MatrixXd full20 = check(augmented_gamma, 20, [&](const Eigen::VectorXd &noise) {
        AugmentedProcess process(c.model(noise), c.inputs, c.meta);
        return AugmentedAttitudeUKF::predict_augmented_ukf(c.q, c.w, c.state, p, psd, walk, c.meta,
                                                           c.inertia, zero, zero, zero, dt, 1.0,
                                                           2.0, std::nullopt, &process)
            .covariance;
      });
      const Eigen::MatrixXd root20 = check(augmented_gamma, 20, [&](const Eigen::VectorXd &noise) {
        AugmentedProcess process(c.model(noise), c.inputs, c.meta);
        return AugmentedAttitudeSRUKF::predict_augmented_srukf(c.q, c.w, c.state, p, psd, walk,
                                                               c.meta, c.inertia, zero, zero, zero,
                                                               dt, 1.0, 2.0, std::nullopt, &process)
            .covariance;
      });
      CHECK((root20 - full20).cwiseAbs().maxCoeff() < 1e-12 * full20.cwiseAbs().maxCoeff());
    }
  }
}
} // namespace

int main() {
  error_transition_matches_the_rk4_step();
  ekf_dynamics_transition_matches_the_rk4_step();
  ekf_constant_rate_transition_matches_its_step();
  standalone_transition_matches_the_prediction();
  unscented_filters_add_the_exact_command_noise();
  return 0;
}
