// Process-model propagation of the plain filters against closed forms.
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_batched_ukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_ekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_mekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_srukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_ukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/process_model.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
using namespace omni::hardware::estimator;
using V3 = Eigen::Vector3d;
using V4 = Eigen::Vector4d;

namespace {
ProcessModel model(const Eigen::Matrix3d &inertia) {
  return ProcessModel(kThruster, inertia, Eigen::MatrixXd(0, 3),
                      Eigen::VectorXd(0), Eigen::MatrixXd(0, 3),
                      Eigen::VectorXd(0));
}
ProcessInputs inputs(const V3 &torque) {
  ProcessInputs in;
  in.commands = Eigen::VectorXd(0);
  in.momentum = Eigen::VectorXd(0);
  ProcessEnvironment env = ProcessEnvironment::Zero();
  env[0] = 7.0e6;
  env.segment<3>(6).setConstant(std::numeric_limits<double>::quiet_NaN());
  env.segment<3>(14) = torque;
  in.start = env;
  in.end = env;
  return in;
}
V4 multiply(const V4 &a, const V4 &b) {
  return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
          a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
          a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
          a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}
// Closed form for rotation about a fixed body axis: q(t) = Exp(-theta n) q0.
V4 rotated(const V4 &q0, const V3 &axis, double theta) {
  const double s = std::sin(0.5 * theta);
  return multiply(V4(std::cos(0.5 * theta), -s * axis.x(), -s * axis.y(),
                     -s * axis.z()),
                  q0);
}
bool quat_close(const V4 &a, const V4 &b, double tol) {
  const double sign = a.dot(b) < 0 ? -1.0 : 1.0;
  return (a - sign * b).cwiseAbs().maxCoeff() < tol;
}
// Body-from-inertial rotation, written out independently of the model.
Eigen::Matrix3d body_from_inertial(const V4 &q) {
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  Eigen::Matrix3d r;
  r << 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y);
  return r;
}

void spherical_torque_free() {
  const V4 q0 = V4(0.9, 0.1, -0.3, 0.2).normalized();
  const V3 w0(0.02, -0.01, 0.03);
  const ProcessModel m = model(2.0 * Eigen::Matrix3d::Identity());
  const ProcessInputs u = inputs(V3::Zero());
  V4 q = q0;
  V3 w = w0;
  for (int i = 0; i < 200; ++i) {
    std::tie(q, w) = propagate(q, w, m, u, 0.5);
  }
  CHECK(quat_close(q, rotated(q0, w0.normalized(), w0.norm() * 100.0), 1e-8));
  CHECK((w - w0).cwiseAbs().maxCoeff() < 1e-15);
}

void fast_rotation_uses_substeps() {
  // 2.5 rad in one 5 s prediction: a single RK4 step is off by ~1e-3 rad,
  // 25 substeps of 0.1 rad keep the closed form to ~1e-7.
  const V4 q0(1, 0, 0, 0);
  const auto [q, w] = propagate(q0, V3(0, 0.3, 0.4),
                                model(Eigen::Matrix3d::Identity()),
                                inputs(V3::Zero()), 5.0);
  CHECK(quat_close(q, rotated(q0, V3(0, 0.6, 0.8), 2.5), 1e-6));
  CHECK(substeps(V3(0, 0.3, 0.4), 5.0) == 25);
}

void axisymmetric_nutation() {
  const double it = 0.10, i3 = 0.05;
  const V3 w0(0.03, -0.01, 0.04);
  const double lambda = (i3 - it) / it * w0.z();
  const ProcessModel m = model(V3(it, it, i3).asDiagonal());
  const ProcessInputs u = inputs(V3::Zero());
  V4 q(1, 0, 0, 0);
  V3 w = w0;
  const V3 h0 = body_from_inertial(q).transpose() * V3(it, it, i3).cwiseProduct(w0);
  for (int i = 0; i < 800; ++i) {
    std::tie(q, w) = propagate(q, w, m, u, 0.25);
  }
  const double t = 200.0;
  const V3 expected(w0.x() * std::cos(lambda * t) - w0.y() * std::sin(lambda * t),
                    w0.x() * std::sin(lambda * t) + w0.y() * std::cos(lambda * t),
                    w0.z());
  CHECK((w - expected).cwiseAbs().maxCoeff() < 1e-9);
  const V3 h = body_from_inertial(q).transpose() * V3(it, it, i3).cwiseProduct(w);
  CHECK((h - h0).cwiseAbs().maxCoeff() < 1e-10);
}

void constant_torque_closed_form() {
  const double inertia = 0.4, w0n = 0.01, taun = 2e-4;
  const V3 axis(0.6, 0.0, 0.8);
  const ProcessModel m = model(inertia * Eigen::Matrix3d::Identity());
  const ProcessInputs u = inputs(axis * taun);
  const V4 q0(0.8, 0.0, 0.6, 0.0);
  V4 q = q0;
  V3 w = axis * w0n;
  for (int i = 0; i < 60; ++i) {
    std::tie(q, w) = propagate(q, w, m, u, 1.0);
  }
  const double t = 60.0;
  CHECK((w - axis * (w0n + taun * t / inertia)).cwiseAbs().maxCoeff() < 1e-14);
  CHECK(quat_close(q, rotated(q0, axis, w0n * t + taun * t * t / (2 * inertia)),
                   1e-8));
}

void wheel_exchange_conserves_momentum() {
  Eigen::Matrix3d inertia;
  inertia << 0.12, 0.01, 0.0, 0.01, 0.10, -0.004, 0.0, -0.004, 0.06;
  const ProcessModel m(0, inertia, Eigen::Matrix3d::Identity(),
                       V3(2e-4, 2e-4, 3e-4), Eigen::MatrixXd(0, 3),
                       Eigen::VectorXd::Zero(3));
  ProcessInputs in;
  in.commands = V3(1e-5, -2e-5, 5e-6);
  in.start.segment<3>(6).setConstant(std::numeric_limits<double>::quiet_NaN());
  in.end = in.start;
  V4 q(1, 0, 0, 0);
  V3 w(0.01, -0.02, 0.015);
  Eigen::VectorXd h = V3(0.002, -0.001, 0.0005);
  auto total = [&](const V4 &qq, const V3 &ww, const Eigen::VectorXd &hh) {
    return V3(body_from_inertial(qq).transpose() * (inertia * ww + hh));
  };
  const V3 h_total0 = total(q, w, h);
  for (int i = 0; i < 400; ++i) {
    in.momentum = h;
    const ProcessState next = rk4_step(q, w, h, m, in, 0.25);
    q = next.quaternion;
    w = next.rate;
    h = next.momentum;
  }
  // Bound: RK4 truncation, about (|w| dt)^5 |H| per step.
  CHECK((total(q, w, h) - h_total0).cwiseAbs().maxCoeff() < 1e-10);
  CHECK(std::abs(h[0] - (0.002 - 1e-5 * 100.0)) < 5e-4);
}

// Phi as the numerical derivative of the propagated mean over left errors:
// central differences with steps h, h/2, h/4 (h = 1e-3), Richardson
// extrapolated, good to about 1e-10 here.
Matrix6 numerical_transition(const V4 &q, const V3 &w, const ProcessModel &m,
                             const ProcessInputs &u, double dt) {
  const auto propagated = propagate(q, w, m, u, dt);
  const V4 q1 = propagated.first;
  const V3 w1 = propagated.second;
  auto error = [&](const Eigen::Matrix<double, 6, 1> &d) {
    const double angle = d.head<3>().norm();
    const V4 dq =
        angle > 0 ? V4(std::cos(0.5 * angle), std::sin(0.5 * angle) * d[0] / angle,
                       std::sin(0.5 * angle) * d[1] / angle, std::sin(0.5 * angle) * d[2] / angle)
                  : V4(1, 0, 0, 0);
    const auto [qp, wp] = propagate(multiply(dq, q), w + d.tail<3>(), m, u, dt);
    V4 rel = multiply(qp, V4(q1[0], -q1[1], -q1[2], -q1[3]));
    if (rel[0] < 0)
      rel = -rel;
    const double vn = rel.tail<3>().norm();
    const double scale = vn > 0 ? 2.0 * std::atan2(vn, rel[0]) / vn : 2.0;
    Eigen::Matrix<double, 6, 1> e;
    for (int i = 0; i < 3; ++i) {
      e[i] = scale * rel[i + 1];
      e[i + 3] = wp[i] - w1[i];
    }
    return e;
  };
  Matrix6 phi = Matrix6::Zero();
  for (int j = 0; j < 6; ++j) {
    auto central = [&](double h) {
      Eigen::Matrix<double, 6, 1> d = Eigen::Matrix<double, 6, 1>::Zero();
      d[j] = h;
      const Eigen::Matrix<double, 6, 1> plus = error(d);
      d[j] = -h;
      return ((plus - error(d)) / (2.0 * h)).eval();
    };
    const double h = 1e-3;
    const auto d1 = central(h), d2 = central(h / 2), d3 = central(h / 4);
    const auto r1 = ((4.0 * d2 - d1) / 3.0).eval();
    const auto r2 = ((4.0 * d3 - d2) / 3.0).eval();
    phi.col(j) = (16.0 * r2 - r1) / 15.0;
  }
  return phi;
}

// Van Loan's exp(F dt) against the RK4 step's own derivative: the gap,
// 3.6e-7 here, is exp(F dt) with F frozen at the step start, not F.
void transition_matches_the_rk4_step() {
  const ProcessModel m = model(V3(0.12, 0.09, 0.05).asDiagonal());
  const ProcessInputs u = inputs(V3(1e-5, -2e-5, 3e-5));
  const V4 q = V4(0.9, 0.3, -0.2, 0.1).normalized();
  const V3 w(0.04, -0.03, 0.05);
  const auto phi =
      discrete_noise(q, w, Eigen::Matrix3d::Zero(), m, u, 0.02).first;
  const Matrix6 expected = numerical_transition(q, w, m, u, 0.02);
  CHECK((phi - expected).cwiseAbs().maxCoeff() < 5e-7);
}

void zero_rate_matches_constant_rate() {
  const ProcessModel m = model(Eigen::Matrix3d::Identity());
  const ProcessInputs u = inputs(V3::Zero());
  const State state{V4(1, 0, 0, 0), V3::Zero(), 1e-3 * Matrix6::Identity()};
  const Eigen::Matrix3d psd = V3(2e-6, 3e-6, 4e-6).asDiagonal();
  const State a = AttitudeMEKF::predict(state, psd, 3.0);
  const State b = AttitudeMEKF::predict_dynamics(state, psd, 3.0, m, u);
  CHECK((a.covariance - b.covariance).cwiseAbs().maxCoeff() < 1e-17);
}

void gravity_gradient_requires_a_nonzero_sampled_position() {
  ProcessModel m = model(V3(1, 2, 3).asDiagonal());
  ProcessInputs u = inputs(V3::Zero());
  State state{V4(1, 0, 0, 0), V3::Zero(), 1e-3 * Matrix6::Identity()};
  const auto predict = [&] {
    return AttitudeMEKF::predict_dynamics(state, Eigen::Matrix3d::Zero(), 1.0,
                                         m, u);
  };
  u.start[0] = u.end[0] = 0.0;
  // With no gravity-gradient term, the position slots are unused.
  CHECK(predict().covariance.allFinite());
  m.flags = kGravityGradient;
  const auto expect_centre_error = [&] {
    try {
      predict();
    } catch (const std::invalid_argument &error) {
      CHECK(std::string(error.what()) ==
            "gravity gradient is undefined at the body's centre");
      return;
    }
    throw std::runtime_error("gravity gradient accepted a zero radius");
  };
  expect_centre_error();
  u.start[0] = 7e6;
  expect_centre_error();
  u.end[0] = -7e6;
  expect_centre_error();
  // A single RK4 step samples 0, 1/2 and 1, never the crossing at 1/4.
  u.end[0] = -21e6;
  CHECK(predict().covariance.allFinite());
  // At 0.15 rad/s the prediction uses two substeps and now samples 1/4.
  state.rate[0] = 0.15;
  expect_centre_error();
}

void every_filter_follows_constant_torque() {
  const double inertia = 0.4, w0n = 0.01, taun = 2e-4, dt = 2.0;
  const V3 axis(0.0, 0.6, 0.8);
  const ProcessModel m = model(inertia * Eigen::Matrix3d::Identity());
  const ProcessInputs u = inputs(axis * taun);
  const V4 q0(1, 0, 0, 0);
  const State state{q0, axis * w0n, 1e-10 * Matrix6::Identity()};
  const State state7{q0, axis * w0n,
                     1e-10 * Eigen::Matrix<double, 7, 7>::Identity()};
  const Eigen::Matrix3d psd = 1e-12 * Eigen::Matrix3d::Identity();
  const V4 expected_q = rotated(q0, axis, w0n * dt + taun * dt * dt / (2 * inertia));
  const V3 expected_w = axis * (w0n + taun * dt / inertia);
  // RK4 is exact for the rate (constant wdot); the attitude carries the
  // O((w dt)^5) RK4 truncation error.
  auto check = [&](const State &s, double tol) {
    CHECK(quat_close(s.quaternion, expected_q, 1e-8));
    CHECK((s.rate - expected_w).cwiseAbs().maxCoeff() < tol);
  };
  check(AttitudeMEKF::predict_dynamics(state, psd, dt, m, u), 1e-14);
  check(AttitudeEKF::predict_dynamics(state7, psd, dt, m, u), 1e-14);
  check(AttitudeSequentialUKF::predict_dynamics(state, psd, dt, m, u), 1e-10);
  check(AttitudeBatchedUKF::predict_dynamics(state, psd, dt, m, u), 1e-10);
  check(AttitudeSequentialSRUKF::predict_dynamics(state, psd, dt, m, u), 1e-10);
}

void options_validate() {
  const auto options = PropagationOptions::make(
      "dynamics", Eigen::Matrix3d(V3(1, 2, 3).asDiagonal()),
      {"drag", "gravity_gradient"}, Eigen::VectorXd(V3(1e-4, 0.1, 0.0)));
  CHECK(options.flags() == (kGravityGradient | kDrag));
  CHECK(options.propagation_name() == "dynamics");
  CHECK(PropagationOptions{}.propagation == Propagation::dynamics);
  auto throws = [](auto f) {
    try {
      f();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  Eigen::Matrix3d j = 10.0 * Eigen::Matrix3d::Identity();
  j(0, 1) = 1e-7;
  Eigen::Matrix3d expected = j;
  expected(0, 1) = expected(1, 0) = 5e-8;
  CHECK(PropagationOptions::make("dynamics", j).inertia.value() == expected);
  CHECK(model(j).inertia == expected);
  j(0, 1) = 0.200001;
  j(1, 0) = 0.2;
  CHECK(throws([&] { PropagationOptions::make("dynamics", j); }));
  // The lower triangle alone would give a positive definite matrix.
  j(0, 1) = 10.0 + 2e-8;
  j(1, 0) = 10.0 - 1e-8;
  CHECK(throws([&] { PropagationOptions::make("dynamics", j); }));
  CHECK(throws([] { PropagationOptions::make("rk4"); }));
  CHECK(throws([] {
    PropagationOptions::make("dynamics", Eigen::Matrix3d(V3(1, -1, 1).asDiagonal()));
  }));
  CHECK(throws([] { PropagationOptions::make("dynamics", std::nullopt, {"sgp4"}); }));
  CHECK(throws([] {
    PropagationOptions::make("dynamics", std::nullopt, {"drag", "drag"});
  }));
  CHECK(throws([] {
    PropagationOptions::make("dynamics", std::nullopt, {},
                             Eigen::VectorXd::Constant(1, -1.0));
  }));
  CHECK(PropagationOptions::make("constant_rate").propagation ==
        Propagation::constant_rate);
  // The estimator keeps the options; the default is dynamics propagation.
  const AttitudeMEKF mekf(V4(1, 0, 0, 0), V3::Zero(), Matrix6::Identity(),
                          Eigen::Matrix3d::Identity());
  CHECK(mekf.options.propagation == Propagation::dynamics);
}
// Hand-computed torques: m x (R B) for the magnetorquers, d x (R B) for the
// residual dipole and 3 mu / r^3 rhat x (J rhat) for gravity gradient, with
// the field and position interpolated linearly at the requested fraction.
V3 cross(const V3 &a, const V3 &b) {
  return V3(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]);
}
struct TorqueCase {
  Eigen::Matrix3d inertia = V3(0.13, 0.10, 0.05).asDiagonal();
  Eigen::MatrixXd axes = Eigen::MatrixXd(3, 3);
  V3 dipole{0.05, -0.03, 0.02};
  V3 command{0.2, -0.4, 0.3};
  V3 field0{2.0e-5, -1.0e-5, 3.0e-5}, field1{2.4e-5, -0.6e-5, 2.6e-5};
  V3 pos0{7.0e6, 1.0e5, -2.0e5}, pos1{6.9e6, 3.0e5, -1.0e5};
  V4 q = V4(0.9, 0.1, -0.3, 0.2).normalized();
  TorqueCase() { axes << 1, 0, 0, 0, 0.6, 0.8, 0, -0.8, 0.6; }
  ProcessModel make(unsigned flags) const {
    return ProcessModel(flags, inertia, Eigen::MatrixXd(0, 3),
                        Eigen::VectorXd(0), axes, Eigen::VectorXd::Zero(3),
                        Eigen::MatrixXd(0, 3), Eigen::MatrixXd(0, 3),
                        Eigen::VectorXd(0), Eigen::VectorXd(0),
                        Eigen::MatrixXd(0, 3), dipole, 3.986004418e14);
  }
  ProcessInputs in() const {
    ProcessInputs u;
    u.commands = command;
    u.momentum = Eigen::VectorXd(0);
    u.start.segment<3>(0) = pos0;
    u.start.segment<3>(6) = field0;
    u.end.segment<3>(0) = pos1;
    u.end.segment<3>(6) = field1;
    return u;
  }
};

void magnetic_and_gravity_torques_match_hand_computation() {
  const TorqueCase c;
  const double s = 0.25;
  const Eigen::Matrix3d r = body_from_inertial(c.q);
  const V3 field_b = r * ((1 - s) * c.field0 + s * c.field1);
  V3 moment = V3::Zero();
  for (int j = 0; j < 3; ++j) {
    moment += c.axes.row(j).transpose() * c.command[j];
  }
  const V3 mtq = cross(moment, field_b);
  const V3 torque = body_torque(c.q, c.make(0), c.in(), s);
  CHECK((torque - mtq).norm() < 1e-12 * mtq.norm());

  const V3 position = (1 - s) * c.pos0 + s * c.pos1;
  const double radius = position.norm();
  const V3 radial = r * position / radius;
  const V3 gg = 3.0 * 3.986004418e14 / (radius * radius * radius) *
                cross(radial, c.inertia * radial);
  const V3 expected = mtq + cross(c.dipole, field_b) + gg;
  const V3 all =
      body_torque(c.q, c.make(kResidualDipole | kGravityGradient), c.in(), s);
  CHECK((all - expected).norm() < 1e-12 * expected.norm());
}

void magnetorquer_columns_of_the_jacobian() {
  // B[3:6, j] = J^-1 (a_j x R B_start); the attitude rows are zero.
  const TorqueCase c;
  const V3 field_b = body_from_inertial(c.q) * c.field0;
  const auto b = error_jacobians(c.q, V3(0.01, -0.02, 0.03), c.make(0), c.in())
                     .second;
  CHECK(b.rows() == 6 && b.cols() == 3);
  for (int j = 0; j < 3; ++j) {
    const V3 col = cross(c.axes.row(j).transpose(), field_b)
                       .cwiseQuotient(V3(0.13, 0.10, 0.05));
    CHECK(b.col(j).head<3>().cwiseAbs().maxCoeff() == 0.0);
    CHECK((b.col(j).tail<3>() - col).norm() < 1e-12 * col.norm());
  }
}

void attitude_torque_block_matches_the_rk4_step() {
  // The rate-from-attitude block of Phi for magnetorquer, residual dipole
  // and gravity gradient. The commanded moment plus the residual dipole is
  // 1.5 A m^2 along the body field, so the step-start torque is only the
  // 1e-7 N m gravity gradient and the start-of-step Jacobian holds over the
  // step, while d(m x R B)/dtheta is still |m| |B| / J ~ 5e-4 s^-2. With
  // dt = 2 s the block is ~1e-3: a wrong sign would be off by ~2e-3. exp(F dt)
  // differs from the RK4 step's own derivative by 8.9e-6, the linearization
  // over the step.
  const TorqueCase c;
  const ProcessModel m = c.make(kResidualDipole | kGravityGradient);
  ProcessInputs u = c.in();
  u.end = u.start;
  const V3 field_b = body_from_inertial(c.q) * c.field0;
  // The torquer axes are orthonormal rows, so the command is A (m - d).
  u.commands = c.axes * (1.5 * field_b.normalized() - c.dipole);
  const V3 w(0.002, -0.0015, 0.0025);
  const double dt = 2.0;
  const auto phi =
      discrete_noise(c.q, w, Eigen::Matrix3d::Zero(), m, u, dt).first;
  const Matrix6 expected = numerical_transition(c.q, w, m, u, dt);
  const double block = expected.block<3, 3>(3, 0).cwiseAbs().maxCoeff();
  CHECK(block > 8e-4);
  CHECK((phi - expected).cwiseAbs().maxCoeff() < 1.2e-5);
}
} // namespace

int main() {
  spherical_torque_free();
  fast_rotation_uses_substeps();
  axisymmetric_nutation();
  constant_torque_closed_form();
  wheel_exchange_conserves_momentum();
  transition_matches_the_rk4_step();
  zero_rate_matches_constant_rate();
  gravity_gradient_requires_a_nonzero_sampled_position();
  every_filter_follows_constant_torque();
  options_validate();
  magnetic_and_gravity_torques_match_hand_computation();
  magnetorquer_columns_of_the_jacobian();
  attitude_torque_block_matches_the_rk4_step();
  return 0;
}
