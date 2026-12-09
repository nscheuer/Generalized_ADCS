// Native tests for QPWAllocator and allocate_qpw. Expected values are solved
// by hand from the weighted problem or checked with its KKT conditions.
#include "check.hpp"
#include "controllers/allocators/weighted_qp_kkt.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/qpwallocator.hpp"
#include "hardware/ADCS_subsystem/controllers/attitude_controller.hpp"
#include "hardware/ADCS_subsystem/controllers/desaturation/desaturation.hpp"
#include "hardware/ADCS_subsystem/controllers/feedback/mrpfeedbacklinearization.hpp"
#include "hardware/ADCS_subsystem/controllers/feedforward/passthrough.hpp"
#include "hardware/ADCS_subsystem/controllers/runtime.hpp"

// Command checks use 1e-10: allocate_qp's least-effort term (1e-12 in units of
// the largest actuator torque) moves an optimum by up to about 5e-11 here.

#include <Eigen/Core>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

using namespace omni::hardware::controllers;
using namespace weighted_qp_test;

namespace {

Eigen::VectorXd stack(const Eigen::VectorXd &a, const Eigen::VectorXd &b) {
  Eigen::VectorXd out(a.size() + b.size());
  out << a, b;
  return out;
}

bool throws_invalid(double w_par, double w_perp) {
  try {
    QPWAllocator alloc(w_par, w_perp);
    (void)alloc;
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

// One AttitudeController step on three unit-limit orthogonal wheels. With unit
// inertia, zero wheel momentum and the attitude on its goal, the MRP
// feedback-linearized law reduces to tau_c = -kd (omega - w_goal) with kd = 1.
Eigen::VectorXd
controller_step_wheel_torque(std::shared_ptr<Allocator> allocator,
                             const Eigen::Vector3d &omega,
                             const Eigen::Vector3d &w_goal) {
  auto ctrl = std::make_shared<AttitudeController>(
      std::make_shared<MRPFeedbackLinearized>(1.0, 1.0),
      std::make_shared<Passthrough>(), std::move(allocator),
      std::make_shared<NoDesaturation>());
  ControllerTable table;
  const std::size_t idx = table.register_controller(ctrl);
  const Eigen::MatrixXd wheel_axes = Eigen::Matrix3d::Identity();
  const Eigen::VectorXd wheel_max = Eigen::VectorXd::Ones(3);
  const Eigen::Matrix3d inertia = Eigen::Matrix3d::Identity();
  const ControllerRuntime rt = prepare_controllers(
      {}, {}, Eigen::MatrixXd::Zero(0, 3), Eigen::VectorXd::Zero(0), &table,
      &wheel_axes, &wheel_max, &inertia, &inertia);
  const Eigen::Vector4d identity(1.0, 0.0, 0.0, 0.0);
  SensorConfig sc;
  Eigen::VectorXd ctrl_work = init_controller_work();
  Eigen::VectorXd wheel_cmd = Eigen::VectorXd::Zero(3);
  Eigen::VectorXd dipole_cmd = Eigen::VectorXd::Zero(0);
  step_controller(idx, 0.1, identity, omega, identity, w_goal,
                  Eigen::VectorXd::Zero(3), Eigen::VectorXd::Zero(0), sc, rt,
                  ctrl_work, wheel_cmd, dipole_cmd);
  return wheel_cmd;
}

} // namespace

int main() {
  const Eigen::Matrix3d eye = Eigen::Matrix3d::Identity();
  const Eigen::MatrixXd no_mtq(3, 0);
  const Eigen::VectorXd no_max(0);
  const Eigen::Vector3d no_b = Eigen::Vector3d::Zero();
  const Eigen::VectorXd ones3 = Eigen::VectorXd::Ones(3);

  // 1. Kind, defaults, parameter and validation
  {
    CHECK(ALLOC_QPW == 4);
    const QPWAllocator alloc;
    CHECK(alloc.kind() == ALLOC_QPW);
    CHECK(alloc.parallel_weight() == 1.0);
    CHECK(alloc.perpendicular_weight() == 100.0);
    CHECK(alloc.to_params().size() == 1);
    CHECK(alloc.to_params()[0] == 100.0);
    CHECK(QPWAllocator(2.0, 50.0).to_params()[0] == 25.0);
    CHECK(throws_invalid(0.0, 1.0));
    CHECK(throws_invalid(1.0, -1.0));
    CHECK(throws_invalid(std::nan(""), 1.0));
    CHECK(throws_invalid(1.0, INFINITY));
  }

  // 2. Three orthogonal wheels, request inside the box: u = tau for any weights
  {
    const Eigen::Vector3d tau(0.3, -0.2, 0.5);
    for (const auto &[wp, wq] : {std::pair{1.0, 100.0}, std::pair{1.0, 1.0},
                                 std::pair{3.0, 0.5}}) {
      const auto [u_rw, u_mtq] =
          allocate_qpw(tau, eye, no_mtq, no_b, ones3, no_max, wp, wq);
      CHECK((u_rw - tau).cwiseAbs().maxCoeff() <= 1e-10);
      CHECK(u_mtq.size() == 0);
    }
  }

  // 3. Hand-solved saturation: identity axes, u_max = 1, tau = (2, 1, 0).
  //    Optimum u = (1, y, 0), y = (3 + 2r) / (1 + 4r), r = w_perp / w_par.
  {
    const Eigen::Vector3d tau(2.0, 1.0, 0.0);
    double prev_angle = 1e9;
    for (const double r : {1.0, 4.0, 100.0, 1e4}) {
      const auto [u, u_mtq] =
          allocate_qpw(tau, eye, no_mtq, no_b, ones3, no_max, 1.0, r);
      const double y = (3.0 + 2.0 * r) / (1.0 + 4.0 * r);
      CHECK(std::abs(u[0] - 1.0) <= 1e-10);
      CHECK(std::abs(u[1] - y) <= 1e-10);
      CHECK(std::abs(u[2]) <= 1e-10);
      // The direction error shrinks as the perpendicular weight grows.
      const double angle =
          std::acos(u.dot(tau) / (u.norm() * tau.norm()));
      CHECK(angle < prev_angle);
      prev_angle = angle;
      CHECK(satisfies_kkt(qpw_weight(tau, 1.0, r), eye, tau, u, ones3, 1e-10));
    }
    // r = 1 is the unweighted problem; y = 1 there.
    const auto [u1, m1] =
        allocate_qpw(tau, eye, no_mtq, no_b, ones3, no_max, 5.0, 5.0);
    CHECK((u1 - Eigen::Vector3d(1.0, 1.0, 0.0)).cwiseAbs().maxCoeff() <= 1e-10);
    // Scaling both weights leaves the solution unchanged.
    const auto [ua, ma] =
        allocate_qpw(tau, eye, no_mtq, no_b, ones3, no_max, 1.0, 100.0);
    const auto [ub, mb] =
        allocate_qpw(tau, eye, no_mtq, no_b, ones3, no_max, 7.0, 700.0);
    CHECK((ua - ub).cwiseAbs().maxCoeff() <= 1e-10);
    // Equal weights give the separable unweighted optimum clip(tau).
    const Eigen::Vector3d tau2(2.0, 1.0, 0.3);
    const auto [uc, mc] =
        allocate_qpw(tau2, eye, no_mtq, no_b, ones3, no_max, 2.0, 2.0);
    CHECK((uc - Eigen::Vector3d(1.0, 1.0, 0.3)).cwiseAbs().maxCoeff() <= 1e-10);
  }

  // 4. Four wheels (three orthogonal + (1,1,1)/sqrt3), unique optima
  {
    const double a = 1.0 / std::sqrt(3.0);
    Eigen::MatrixXd a_rw(3, 4);
    a_rw << 1.0, 0.0, 0.0, a, 0.0, 1.0, 0.0, a, 0.0, 0.0, 1.0, a;
    const Eigen::VectorXd ones4 = Eigen::VectorXd::Ones(4);
    // Large request along (1,1,1): every wheel at +u_max.
    const Eigen::Vector3d tau_diag(10.0, 10.0, 10.0);
    const auto [u_d, m_d] =
        allocate_qpw(tau_diag, a_rw, no_mtq, no_b, ones4, no_max, 1.0, 100.0);
    CHECK((u_d - ones4).cwiseAbs().maxCoeff() <= 1e-10);
    CHECK(satisfies_kkt(qpw_weight(tau_diag, 1.0, 100.0), a_rw, tau_diag, u_d,
                        ones4, 1e-10));
    // tau = (4, 4, 0): wheels 1, 2, 4 at +1 and wheel 3 cancels the skew
    // wheel's z torque, u = (1, 1, -1/sqrt3, 1).
    const Eigen::Vector3d tau_face(4.0, 4.0, 0.0);
    for (const double r : {1.0, 100.0}) {
      const auto [u_f, m_f] =
          allocate_qpw(tau_face, a_rw, no_mtq, no_b, ones4, no_max, 1.0, r);
      Eigen::VectorXd expect(4);
      expect << 1.0, 1.0, -a, 1.0;
      CHECK((u_f - expect).cwiseAbs().maxCoeff() <= 1e-10);
      CHECK(satisfies_kkt(qpw_weight(tau_face, 1.0, r), a_rw, tau_face, u_f,
                          ones4, 1e-10));
    }
  }

  // 5. One magnetorquer along x in B = (0, 0, 2e-5): torque column
  //    x cross B = (0, -2e-5, 0). For tau = (1, -1, 0) * 1e-5 the weighted
  //    projection is m = 1 / (1 + r), clipped to the dipole limit.
  {
    Eigen::MatrixXd a_mtq(3, 1);
    a_mtq << 1.0, 0.0, 0.0;
    const Eigen::Vector3d b(0.0, 0.0, 2e-5);
    const Eigen::Vector3d tau(1e-5, -1e-5, 0.0);
    const Eigen::MatrixXd no_rw(3, 0);
    for (const double r : {1.0, 100.0}) {
      const auto [u_rw, m] = allocate_qpw(tau, no_rw, a_mtq, b, no_max,
                                          Eigen::VectorXd::Constant(1, 10.0),
                                          1.0, r);
      CHECK(u_rw.size() == 0);
      CHECK(std::abs(m[0] - 1.0 / (1.0 + r)) <= 1e-12);
    }
    const auto [u_rw_c, m_c] = allocate_qpw(
        tau, no_rw, a_mtq, b, no_max, Eigen::VectorXd::Constant(1, 0.2), 1.0,
        1.0);
    CHECK(std::abs(m_c[0] - 0.2) <= 1e-12);
  }

  // 6. Zero request returns zeros
  {
    const auto [u_rw, u_mtq] = allocate_qpw(
        Eigen::Vector3d::Zero(), eye, eye, Eigen::Vector3d(1e-5, 0.0, 2e-5),
        ones3, ones3, 1.0, 100.0);
    CHECK(u_rw.cwiseAbs().maxCoeff() == 0.0);
    CHECK(u_mtq.cwiseAbs().maxCoeff() == 0.0);
  }

  // 7. KKT conditions on seeded random RW + MTQ cases, including the
  //    redundant four-wheel pyramid.
  {
    const double beta = 54.735610317245346 * std::acos(-1.0) / 180.0;
    const double s = std::sin(beta);
    const double c = std::cos(beta);
    Eigen::MatrixXd pyramid(3, 4);
    pyramid << s, 0.0, -s, 0.0, 0.0, s, 0.0, -s, c, c, c, c;
    Lcg rng(20261208ULL);
    for (int trial = 0; trial < 200; ++trial) {
      const bool use_pyramid = (trial % 2) == 0;
      const Eigen::MatrixXd a_rw = use_pyramid ? pyramid : Eigen::MatrixXd(eye);
      const Eigen::Index n_mtq = trial % 4;
      Eigen::MatrixXd a_mtq(3, n_mtq);
      for (Eigen::Index j = 0; j < n_mtq; ++j) {
        a_mtq.col(j) = eye.col(j);
      }
      const Eigen::Vector3d b(2e-5 * rng.next(), 2e-5 * rng.next(),
                              2e-5 * rng.next());
      Eigen::VectorXd rw_max(a_rw.cols());
      for (Eigen::Index j = 0; j < rw_max.size(); ++j) {
        rw_max[j] = 0.01 * (1.5 + rng.next());
      }
      const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(n_mtq, 0.5);
      const double mag = (trial % 3 == 0) ? 0.1 : 0.01;
      const Eigen::Vector3d tau(mag * rng.next(), mag * rng.next(),
                                mag * rng.next());
      const double w_par = 1.0 + 0.5 * rng.next();
      const double w_perp = 50.0 * (1.5 + rng.next());
      const auto [u_rw, u_mtq] =
          allocate_qpw(tau, a_rw, a_mtq, b, rw_max, mtq_max, w_par, w_perp);
      const Eigen::MatrixXd m = torque_columns(a_rw, a_mtq, b);
      CHECK(satisfies_kkt(qpw_weight(tau, w_par, w_perp), m, tau,
                          stack(u_rw, u_mtq), stack(rw_max, mtq_max), 1e-9));
    }
  }

  // One controller step: the controller must pass the weight ratio, not its
  // inverse. omega = (-2, -1, 0) gives tau_c = (2, 1, 0), so
  // u = (1, (3 + 2r)/(1 + 4r), 0) with r = perpendicular / parallel.
  {
    const Eigen::Vector3d omega(-2.0, -1.0, 0.0);
    const double weights[4][2] = {
        {1.0, 100.0}, {2.0, 200.0}, {1.0, 10.0}, {1.0, 1.0}};
    for (const auto &wt : weights) {
      const double r = wt[1] / wt[0];
      const Eigen::VectorXd u = controller_step_wheel_torque(
          std::make_shared<QPWAllocator>(wt[0], wt[1]), omega,
          Eigen::Vector3d::Zero());
      CHECK(std::abs(u[0] - 1.0) <= 1e-10);
      CHECK(std::abs(u[1] - (3.0 + 2.0 * r) / (1.0 + 4.0 * r)) <= 1e-10);
      CHECK(std::abs(u[2]) <= 1e-10);
    }
    const Eigen::VectorXd u_default = controller_step_wheel_torque(
        std::make_shared<QPWAllocator>(), omega, Eigen::Vector3d::Zero());
    CHECK(std::abs(u_default[1] - 203.0 / 401.0) <= 1e-10);
  }

  return 0;
}
