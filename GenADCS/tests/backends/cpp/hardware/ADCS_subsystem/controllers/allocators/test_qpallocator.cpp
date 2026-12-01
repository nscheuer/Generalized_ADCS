#include "check.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/lpallocator.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/qpallocator.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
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

  return 0;
}
