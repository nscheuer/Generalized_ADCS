// Native tests for QPGAllocator and allocate_qpg. Expected values are solved
// by hand from the weighted problem or checked with its KKT conditions.
#include "check.hpp"
#include "controllers/allocators/weighted_qp_kkt.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/qpgallocator.hpp"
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

using namespace omni::hardware::controllers;
using namespace weighted_qp_test;

namespace {

Eigen::VectorXd stack(const Eigen::VectorXd &a, const Eigen::VectorXd &b) {
  Eigen::VectorXd out(a.size() + b.size());
  out << a, b;
  return out;
}

bool throws_invalid(double gamma) {
  try {
    QPGAllocator alloc(gamma);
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
  const Eigen::Vector3d omega_xy = Eigen::Vector3d(1.0, 1.0, 0.0) / std::sqrt(2.0);

  // 1. Kind, parameter and validation
  {
    CHECK(ALLOC_QPG == 5);
    const QPGAllocator alloc(0.1);
    CHECK(alloc.kind() == ALLOC_QPG);
    CHECK(alloc.gamma() == 0.1);
    CHECK(alloc.to_params().size() == 1);
    CHECK(alloc.to_params()[0] == 0.1);
    CHECK(QPGAllocator(-0.5).gamma() == -0.5);
    CHECK(throws_invalid(std::nan("")));
    CHECK(throws_invalid(INFINITY));
  }

  // 2. Three orthogonal wheels, request inside the box: u = tau
  {
    const Eigen::Vector3d tau(0.3, -0.2, 0.5);
    for (const double gamma : {0.0, 0.1, 3.0}) {
      const auto [u_rw, u_mtq] = allocate_qpg(tau, eye, no_mtq, no_b, ones3,
                                              no_max, omega_xy, gamma);
      CHECK((u_rw - tau).cwiseAbs().maxCoeff() <= 1e-10);
    }
  }

  // 3. Hand-solved saturation: identity axes, u_max = 1, tau = (2, 0, 0),
  //    omega along (1, 1, 0). Optimum u = (1, y, 0), y = c / (2 + c),
  //    c = 2 gamma + gamma^2.
  {
    const Eigen::Vector3d tau(2.0, 0.0, 0.0);
    double prev_spin_residual = 1e9;
    for (const double gamma : {0.0, 0.1, 1.0, 10.0}) {
      const auto [u, u_mtq] = allocate_qpg(tau, eye, no_mtq, no_b, ones3,
                                           no_max, 3.0 * omega_xy, gamma);
      const double c = 2.0 * gamma + gamma * gamma;
      const double y = c / (2.0 + c);
      CHECK(std::abs(u[0] - 1.0) <= 1e-10);
      CHECK(std::abs(u[1] - y) <= 1e-10);
      CHECK(std::abs(u[2]) <= 1e-10);
      if (gamma > 0.0) {
        CHECK(u[1] > 0.0);
      }
      // The torque error along the spin axis shrinks as gamma grows.
      const double spin_residual = std::abs(omega_xy.dot(u - tau));
      CHECK(spin_residual < prev_spin_residual);
      prev_spin_residual = spin_residual;
      CHECK(satisfies_kkt(qpg_weight(omega_xy, gamma), eye, tau, u, ones3,
                          1e-10));
    }
    // omega = 0 or gamma = 0 gives the unweighted optimum clip(tau).
    const auto [u0, m0] = allocate_qpg(tau, eye, no_mtq, no_b, ones3, no_max,
                                       Eigen::Vector3d::Zero(), 5.0);
    CHECK((u0 - Eigen::Vector3d(1.0, 0.0, 0.0)).cwiseAbs().maxCoeff() <= 1e-10);
    const auto [ug, mg] = allocate_qpg(tau, eye, no_mtq, no_b, ones3, no_max,
                                       omega_xy, 0.0);
    CHECK((ug - Eigen::Vector3d(1.0, 0.0, 0.0)).cwiseAbs().maxCoeff() <= 1e-10);
  }

  // 4. Four wheels (three orthogonal + (1,1,1)/sqrt3), unique optima
  {
    const double a = 1.0 / std::sqrt(3.0);
    Eigen::MatrixXd a_rw(3, 4);
    a_rw << 1.0, 0.0, 0.0, a, 0.0, 1.0, 0.0, a, 0.0, 0.0, 1.0, a;
    const Eigen::VectorXd ones4 = Eigen::VectorXd::Ones(4);
    const Eigen::Vector3d tau_diag(10.0, 10.0, 10.0);
    const Eigen::Vector3d omega_perp(1.0, -1.0, 0.0);
    const auto [u_d, m_d] = allocate_qpg(tau_diag, a_rw, no_mtq, no_b, ones4,
                                         no_max, omega_perp, 2.0);
    CHECK((u_d - ones4).cwiseAbs().maxCoeff() <= 1e-10);
    CHECK(satisfies_kkt(qpg_weight(omega_perp, 2.0), a_rw, tau_diag, u_d, ones4,
                        1e-10));
    const Eigen::Vector3d tau_face(4.0, 4.0, 0.0);
    for (const Eigen::Vector3d &om :
         {Eigen::Vector3d(0.0, 0.0, 1.0), Eigen::Vector3d(1.0, 0.0, 0.0)}) {
      const auto [u_f, m_f] = allocate_qpg(tau_face, a_rw, no_mtq, no_b, ones4,
                                           no_max, om, 1.5);
      Eigen::VectorXd expect(4);
      expect << 1.0, 1.0, -a, 1.0;
      CHECK((u_f - expect).cwiseAbs().maxCoeff() <= 1e-10);
      CHECK(satisfies_kkt(qpg_weight(om, 1.5), a_rw, tau_face, u_f, ones4,
                          1e-10));
    }
  }

  // 5. One magnetorquer along x in B = (0, 0, 2e-5), tau = (1, -1, 0) * 1e-5,
  //    omega along (1, 1, 0): m = 1 / (2 + c), c = 2 gamma + gamma^2.
  {
    Eigen::MatrixXd a_mtq(3, 1);
    a_mtq << 1.0, 0.0, 0.0;
    const Eigen::Vector3d b(0.0, 0.0, 2e-5);
    const Eigen::Vector3d tau(1e-5, -1e-5, 0.0);
    const Eigen::MatrixXd no_rw(3, 0);
    for (const double gamma : {0.0, 1.0}) {
      const auto [u_rw, m] =
          allocate_qpg(tau, no_rw, a_mtq, b, no_max,
                       Eigen::VectorXd::Constant(1, 10.0), omega_xy, gamma);
      const double c = 2.0 * gamma + gamma * gamma;
      CHECK(std::abs(m[0] - 1.0 / (2.0 + c)) <= 1e-12);
    }
    const auto [u_rw_c, m_c] =
        allocate_qpg(tau, no_rw, a_mtq, b, no_max,
                     Eigen::VectorXd::Constant(1, 0.1), omega_xy, 0.0);
    CHECK(std::abs(m_c[0] - 0.1) <= 1e-12);
  }

  // 6. Zero request returns zeros
  {
    const auto [u_rw, u_mtq] = allocate_qpg(
        Eigen::Vector3d::Zero(), eye, eye, Eigen::Vector3d(1e-5, 0.0, 2e-5),
        ones3, ones3, omega_xy, 0.1);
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
    Lcg rng(8122026ULL);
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
      const Eigen::Vector3d omega(rng.next(), rng.next(), rng.next());
      const double gamma = 2.5 + 2.0 * rng.next(); // in [0.5, 4.5)
      const auto [u_rw, u_mtq] =
          allocate_qpg(tau, a_rw, a_mtq, b, rw_max, mtq_max, omega, gamma);
      const Eigen::MatrixXd m = torque_columns(a_rw, a_mtq, b);
      CHECK(satisfies_kkt(qpg_weight(omega, gamma), m, tau,
                          stack(u_rw, u_mtq), stack(rw_max, mtq_max), 1e-9));
    }
  }

  // One controller step: QPG must weight along the body rate, not the rate
  // error. omega = (-1, -1, 0) and goal rate (1, -1, 0) give tau_c = (2, 0, 0);
  // the rate error is parallel to tau_c and would give u_y = 0. Expected
  // u = (1, c/(2 + c), 0) with c = 2 gamma + gamma^2.
  {
    const Eigen::Vector3d omega(-1.0, -1.0, 0.0);
    const Eigen::Vector3d w_goal(1.0, -1.0, 0.0);
    for (const double gamma : {1.0, 3.0, 0.5}) {
      const double c = 2.0 * gamma + gamma * gamma;
      const Eigen::VectorXd u = controller_step_wheel_torque(
          std::make_shared<QPGAllocator>(gamma), omega, w_goal);
      CHECK(std::abs(u[0] - 1.0) <= 1e-10);
      CHECK(std::abs(u[1] - c / (2.0 + c)) <= 1e-10);
      CHECK(std::abs(u[2]) <= 1e-10);
    }
  }

  // The singular projection removes a parallel wheel and a parallel
  // magnetic torque, while leaving a small transverse component usable.
  {
    const Eigen::Vector3d spin(0.01, 0.02, 0.03);
    Eigen::MatrixXd axis(3, 1);
    axis.col(0) = spin.normalized();
    const Eigen::VectorXd limit = Eigen::VectorXd::Constant(1, 0.01);
    const auto wheel = allocate_qpg(Eigen::Vector3d(1e-7, 0, 0), axis, no_mtq,
                                    no_b, limit, no_max, spin, -1.0);
    CHECK(wheel.first[0] == 0.0);
    axis.col(0) = Eigen::Vector3d::UnitX();
    const auto coil = allocate_qpg(
        Eigen::Vector3d(0, 1e-9, -1e-9), no_mtq, axis,
        Eigen::Vector3d(0, 3e-5, -2e-5), no_max, Eigen::VectorXd::Ones(1),
        Eigen::Vector3d(0, 0.02, 0.03), -1.0);
    CHECK(coil.second[0] == 0.0);
    axis(1, 0) = 1e-10;
    const auto small = allocate_qpg(Eigen::Vector3d(0, 4e-13, 0), axis, no_mtq,
                                    no_b, limit, no_max, Eigen::Vector3d::UnitX(), -1.0);
    CHECK(std::abs(small.first[0] - 0.004) < 1e-12);
  }

  return 0;
}
