#include "check.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/lpallocator.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/qpallocator.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <cmath>

using namespace omni::hardware::controllers;

namespace {

Eigen::Vector3d achieved_torque(const Eigen::MatrixXd &a_rw,
                                const Eigen::MatrixXd &a_mtq,
                                const Eigen::Vector3d &b_body,
                                const Eigen::VectorXd &u_rw,
                                const Eigen::VectorXd &u_mtq) {
  Eigen::Vector3d tau = Eigen::Vector3d::Zero();
  if (a_rw.cols() > 0) {
    tau += a_rw * u_rw;
  }
  if (a_mtq.cols() > 0) {
    const Eigen::Vector3d m = a_mtq * u_mtq;
    tau += m.cross(b_body);
  }
  return tau;
}

// 4-RW pyramid spin axes as columns, tilt acos(1/sqrt(3)) so A A^T = (4/3) I.
Eigen::MatrixXd pyramid_axes() {
  const double s = std::sqrt(2.0 / 3.0);
  const double c = 1.0 / std::sqrt(3.0);
  Eigen::MatrixXd a(3, 4);
  a << s, 0.0, -s, 0.0, 0.0, s, 0.0, -s, c, c, c, c;
  return a;
}

// Closed-form min ||u / u_max||^2 s.t. A u = tau (valid when no limit binds).
Eigen::VectorXd least_effort(const Eigen::MatrixXd &a_full,
                             const Eigen::VectorXd &u_max,
                             const Eigen::Vector3d &tau) {
  const Eigen::MatrixXd d2 = u_max.array().square().matrix().asDiagonal();
  const Eigen::Matrix3d m = a_full * d2 * a_full.transpose();
  return d2 * a_full.transpose() * (m.inverse() * tau);
}

// MTQ frame rotated by Rz(0.5) Rx(0.9), so the columns a_j x B are not exact.
Eigen::Matrix3d rotated_mtq_axes() {
  const double cp = std::cos(0.5);
  const double sp = std::sin(0.5);
  const double c = std::cos(0.9);
  const double s = std::sin(0.9);
  Eigen::Matrix3d a;
  a << cp, -sp * c, sp * s, sp, cp * c, -cp * s, 0.0, s, c;
  return a;
}

// Closed-form least-effort dipole (min sum (m_j / m_max_j)^2) for the part of tau
// normal to B: m = D K^T (K K^T + tr(K K^T) bh bh^T)^-1 P tau with K = [a_j x B
// m_max_j]. K K^T has rank 2 and range normal to B; the added term only fills
// the direction along B.
Eigen::Vector3d least_effort_dipole_normal_to_b(const Eigen::Matrix3d &a_mtq,
                                                const Eigen::Vector3d &m_max,
                                                const Eigen::Vector3d &b_body,
                                                const Eigen::Vector3d &tau) {
  const Eigen::Vector3d bh = b_body.normalized();
  Eigen::Matrix3d k;
  for (int j = 0; j < 3; ++j) {
    k.col(j) = a_mtq.col(j).cross(b_body) * m_max[j];
  }
  const Eigen::Matrix3d kkt = k * k.transpose();
  const Eigen::Matrix3d m = kkt + kkt.trace() * bh * bh.transpose();
  const Eigen::Vector3d tau_perp = tau - bh * bh.dot(tau);
  return m_max.cwiseProduct(k.transpose() * (m.inverse() * tau_perp));
}

} // namespace

int main() {
  // 1. Kind and exact 3 RW + 3 MTQ
  {
    CHECK(QPAllocator().kind() == ALLOC_QP);
    CHECK(ALLOC_QP == 3);

    const Eigen::Matrix3d a_rw = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d b_body(2e-5, -1e-5, 3e-5);
    const Eigen::VectorXd rw_max = Eigen::VectorXd::Constant(3, 0.1);
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 1.0);
    const Eigen::Vector3d tau_ref(0.04, -0.02, 0.03);

    const auto [u_rw, u_mtq] =
        allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    const Eigen::Vector3d tau =
        achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq);
    CHECK((tau - tau_ref).cwiseAbs().maxCoeff() <= 1e-10);
    CHECK((u_rw.cwiseAbs().array() <= rw_max.array() + 1e-12).all());
    CHECK((u_mtq.cwiseAbs().array() <= mtq_max.array() + 1e-12).all());
  }

  // 2. Underactuated 1 RW + 3 MTQ exact
  {
    Eigen::MatrixXd a_rw(3, 1);
    a_rw << 0.0, 0.0, 1.0;
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d b_body(0.0, 0.0, 4e-5);
    Eigen::VectorXd rw_max(1);
    rw_max << 0.05;
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 2.0);
    const Eigen::Vector3d tau_ref(3e-5, -4e-5, 0.02);

    const auto [u_rw, u_mtq] =
        allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    const Eigen::Vector3d tau =
        achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq);
    CHECK((tau - tau_ref).cwiseAbs().maxCoeff() <= 1e-10);
  }

  // 3. Minimizes L2 error on saturation
  {
    Eigen::MatrixXd a_rw(3, 1);
    a_rw << 0.0, 0.0, 1.0;
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d b_body(0.0, 0.0, 4e-5);
    Eigen::VectorXd rw_max(1);
    rw_max << 0.01;
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 1.0);
    const Eigen::Vector3d tau_ref(2e-5, 1e-5, 0.05);

    const auto [u_rw_qp, u_mtq_qp] =
        allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    const auto [u_rw_lp, u_mtq_lp] =
        allocate_lp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    const Eigen::Vector3d tau_qp =
        achieved_torque(a_rw, a_mtq, b_body, u_rw_qp, u_mtq_qp);
    const Eigen::Vector3d tau_lp =
        achieved_torque(a_rw, a_mtq, b_body, u_rw_lp, u_mtq_lp);

    // QP matches x, y, and saturates z at 0.01 -> smaller L2 error than LP
    CHECK((tau_qp - Eigen::Vector3d(2e-5, 1e-5, 0.01)).cwiseAbs().maxCoeff() <=
          1e-10);
    CHECK((tau_qp - tau_ref).norm() < (tau_lp - tau_ref).norm());
  }

  // 4. Projects infeasible direction and handles zero
  {
    const Eigen::MatrixXd a_rw(3, 0);
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d b_body(0.0, 0.0, 3e-5);
    const Eigen::VectorXd rw_max(0);
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 1.0);

    const auto [u_rw, u_mtq] = allocate_qp(
        Eigen::Vector3d(1e-5, -5e-6, 1e-5), a_rw, a_mtq, b_body, rw_max,
        mtq_max);
    const Eigen::Vector3d tau =
        achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq);
    CHECK(u_rw.size() == 0);
    CHECK((tau - Eigen::Vector3d(1e-5, -5e-6, 0.0)).cwiseAbs().maxCoeff() <=
          1e-12);

    const Eigen::Matrix3d a_rw_3 = Eigen::Matrix3d::Identity();
    const auto [u_rw2, u_mtq2] = allocate_qp(
        Eigen::Vector3d::Zero(), a_rw_3, a_mtq, b_body,
        Eigen::VectorXd::Constant(3, 0.1), mtq_max);
    CHECK(u_rw2.cwiseAbs().maxCoeff() <= 1e-14);
    CHECK(u_mtq2.cwiseAbs().maxCoeff() <= 1e-14);
  }

  // 5. Redundant 4-RW pyramid: unique least-effort command. With equal limits
  //    that is the pseudo-inverse, (3/4) A^T tau since A A^T = (4/3) I.
  {
    const Eigen::MatrixXd a_rw = pyramid_axes();
    const Eigen::MatrixXd a_mtq(3, 0);
    const Eigen::Vector3d b_body = Eigen::Vector3d::Zero();
    const Eigen::VectorXd mtq_max(0);
    const Eigen::Vector3d tau_ref(0.008, -0.006, 0.010);

    const Eigen::VectorXd rw_max = Eigen::VectorXd::Constant(4, 0.02);
    const auto [u_rw, u_mtq] =
        allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    const Eigen::VectorXd expected = 0.75 * a_rw.transpose() * tau_ref;
    CHECK((u_rw - expected).cwiseAbs().maxCoeff() <= 1e-12);

    // Unequal limits weight the effort: u = D^2 A^T (A D^2 A^T)^-1 tau.
    Eigen::VectorXd rw_max_mixed(4);
    rw_max_mixed << 0.02, 0.02, 0.01, 0.03;
    const auto [u_rw_m, u_mtq_m] =
        allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max_mixed, mtq_max);
    CHECK((u_rw_m - least_effort(a_rw, rw_max_mixed, tau_ref))
              .cwiseAbs()
              .maxCoeff() <= 1e-12);
  }

  // 6. Redundant 4-RW pyramid + 3 MTQ: unique least-effort command.
  {
    const Eigen::MatrixXd a_rw = pyramid_axes();
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d b_body(2.1e-5, -1.3e-5, 3.4e-5);
    const Eigen::VectorXd rw_max = Eigen::VectorXd::Constant(4, 0.02);
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 0.5);
    const Eigen::Vector3d tau_ref(0.008, -0.006, 0.010);

    Eigen::MatrixXd a_full(3, 7);
    a_full.leftCols(4) = a_rw;
    for (int j = 0; j < 3; ++j) {
      const Eigen::Vector3d col = a_mtq.col(j).cross(b_body);
      for (int i = 0; i < 3; ++i) {
        a_full(i, 4 + j) = col[i];
      }
    }
    Eigen::VectorXd u_max(7);
    u_max << rw_max, mtq_max;
    const Eigen::VectorXd expected = least_effort(a_full, u_max, tau_ref);

    const auto [u_rw, u_mtq] =
        allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    CHECK((u_rw - expected.head(4)).cwiseAbs().maxCoeff() <= 1e-12);
    CHECK((u_mtq - expected.tail(3)).cwiseAbs().maxCoeff() <= 1e-12);
  }

  // 7. Redundant pyramid with one limit binding, torque still achievable. The
  //    unconstrained least-effort split wants 0.0218 on wheel 2 (limit 0.02),
  //    so wheel 2 sits at its limit and the other three wheels make up the
  //    rest exactly: A_f u_f = tau - 0.02 a_2.
  {
    const Eigen::MatrixXd a_rw = pyramid_axes();
    const Eigen::MatrixXd a_mtq(3, 0);
    const Eigen::Vector3d b_body = Eigen::Vector3d::Zero();
    const Eigen::VectorXd mtq_max(0);
    Eigen::VectorXd rw_max(4);
    rw_max << 0.02, 0.02, 0.01, 0.03;
    const Eigen::Vector3d tau_ref(0.01, 0.02, 0.02);

    Eigen::Matrix3d a_free;
    a_free << a_rw.col(0), a_rw.col(2), a_rw.col(3);
    const Eigen::Vector3d u_free =
        a_free.inverse() * (tau_ref - a_rw.col(1) * 0.02);
    Eigen::VectorXd expected(4);
    expected << u_free[0], 0.02, u_free[1], u_free[2];

    const auto [u_rw, u_mtq] =
        allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    CHECK((u_rw - expected).cwiseAbs().maxCoeff() <= 1e-12);
  }

  // 8. One z wheel + 3 MTQ, B along z, demand 1000x the wheel limit. The wheel
  //    saturates and the MTQs give the x/y torque exactly, with
  //    m = (-tau_y / B_z, tau_x / B_z, 0). The effort term must not shrink
  //    that torque as the demand grows.
  {
    Eigen::MatrixXd a_rw(3, 1);
    a_rw << 0.0, 0.0, 1.0;
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d b_body(0.0, 0.0, 5e-5);
    const Eigen::VectorXd rw_max = Eigen::VectorXd::Constant(1, 5e-3);
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 0.2);
    const Eigen::Vector3d tau_ref(2e-6, -1e-6, 5.0);

    const auto [u_rw, u_mtq] =
        allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    CHECK(std::abs(u_rw[0] - 5e-3) <= 1e-15);
    const Eigen::Vector3d m_expected(-tau_ref[1] / b_body[2],
                                     tau_ref[0] / b_body[2], 0.0);
    CHECK((u_mtq - m_expected).cwiseAbs().maxCoeff() <= 1e-7);
    const Eigen::Vector3d tau =
        achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq);
    CHECK((tau.head(2) - tau_ref.head(2)).norm() <=
          1e-6 * tau_ref.head(2).norm());
  }

  // 9. MTQ only, demand mostly along B (about 150x what the MTQs can make).
  //    Only the part of tau normal to B is reachable; the least-effort dipole
  //    for it is m = (B x tau) / |B|^2, with nothing along B.
  {
    const Eigen::MatrixXd a_rw(3, 0);
    const Eigen::VectorXd rw_max(0);
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 0.2);
    const Eigen::Vector3d b_body(2.1e-5, -1.3e-5, 3.4e-5);
    const Eigen::Vector3d perp =
        2e-6 * b_body.cross(Eigen::Vector3d::UnitX()).normalized();
    const Eigen::Vector3d tau_ref = perp + 1e-3 * b_body.normalized();

    const auto [u_rw, u_mtq] =
        allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    const Eigen::Vector3d m_expected =
        b_body.cross(tau_ref) / b_body.squaredNorm();
    CHECK((u_mtq - m_expected).cwiseAbs().maxCoeff() <= 1e-10);
  }

  // 10. Rotated MTQ frame and unequal limits, demand along B about 300x what
  //     the MTQs can make, without and with one saturated wheel. The MTQ
  //     columns are normal to B only up to rounding; the command must still
  //     be the least-effort dipole for the torque normal to B.
  {
    const Eigen::Matrix3d a_mtq = rotated_mtq_axes();
    const Eigen::Vector3d mtq_max(0.2, 0.1, 0.05);
    const Eigen::Vector3d b_body(2.1e-5, -1.3e-5, 3.4e-5);
    const Eigen::Vector3d b_hat = b_body.normalized();
    const Eigen::Vector3d tau_ref =
        1e-6 * b_hat.cross(Eigen::Vector3d::UnitX()).normalized() +
        2.5e-3 * b_hat;

    const auto [u_rw0, u_mtq0] =
        allocate_qp(tau_ref, Eigen::MatrixXd(3, 0), a_mtq, b_body,
                    Eigen::VectorXd(0), mtq_max);
    CHECK((u_mtq0 - least_effort_dipole_normal_to_b(a_mtq, mtq_max, b_body,
                                                     tau_ref))
              .cwiseAbs()
              .maxCoeff() <= 1e-10);

    // A 4 uN m wheel mostly along B saturates; the MTQs cancel the rest.
    Eigen::MatrixXd a_rw(3, 1);
    a_rw.col(0) = Eigen::Vector3d(0.3, -0.2, 0.9).normalized();
    const Eigen::VectorXd rw_max = Eigen::VectorXd::Constant(1, 4e-6);
    const auto [u_rw, u_mtq] =
        allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    CHECK(std::abs(u_rw[0] - 4e-6) <= 1e-15);
    const Eigen::Vector3d tau_rest = tau_ref - 4e-6 * a_rw.col(0);
    CHECK((u_mtq - least_effort_dipole_normal_to_b(a_mtq, mtq_max, b_body,
                                                   tau_rest))
              .cwiseAbs()
              .maxCoeff() <= 1e-10);
  }

  // A magnetic dipole cannot supply the z component along the field.
  const auto [wheel, dipole] =
      allocate_qp(Eigen::Vector3d(2e-6, -4e-6, 6e-6), Eigen::MatrixXd(3, 0),
                  Eigen::Matrix3d::Identity(), Eigen::Vector3d(0, 0, 4e-5),
                  Eigen::VectorXd(0), Eigen::Vector3d::Constant(0.2));
  CHECK(wheel.size() == 0);
  CHECK((dipole - Eigen::Vector3d(0.1, 0.05, 0)).norm() < 2e-13);
  return 0;
}
