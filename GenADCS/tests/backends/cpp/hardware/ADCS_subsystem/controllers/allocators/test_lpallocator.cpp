#include "check.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/lpallocator.hpp"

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
    CHECK(LPAllocator().kind() == ALLOC_LP);
    CHECK(ALLOC_LP == 2);

    const Eigen::Matrix3d a_rw = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d b_body(2e-5, -1e-5, 3e-5);
    const Eigen::VectorXd rw_max = Eigen::VectorXd::Constant(3, 0.1);
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 1.0);
    const Eigen::Vector3d tau_ref(0.04, -0.02, 0.03);

    const auto [u_rw, u_mtq] =
        allocate_lp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    const Eigen::Vector3d tau =
        achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq);
    CHECK((tau - tau_ref).cwiseAbs().maxCoeff() <= 1e-10);
    CHECK((u_rw.cwiseAbs().array() <= rw_max.array() + 1e-12).all());
    CHECK((u_mtq.cwiseAbs().array() <= mtq_max.array() + 1e-12).all());
  }

  // 2. Underactuated 1 RW + 3 MTQ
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
        allocate_lp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    const Eigen::Vector3d tau =
        achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq);
    CHECK((tau - tau_ref).cwiseAbs().maxCoeff() <= 1e-11);
    CHECK(std::abs(u_rw[0]) <= rw_max[0] + 1e-12);
    CHECK((u_mtq.cwiseAbs().array() <= mtq_max.array() + 1e-12).all());
  }

  // 3. Preserves direction on saturation
  {
    Eigen::MatrixXd a_rw(3, 1);
    a_rw << 0.0, 0.0, 1.0;
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d b_body(0.0, 0.0, 4e-5);
    Eigen::VectorXd rw_max(1);
    rw_max << 0.01;
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 1.0);
    const Eigen::Vector3d tau_ref(2e-5, 1e-5, 0.05);

    const auto [u_rw, u_mtq] =
        allocate_lp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    const Eigen::Vector3d tau =
        achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq);
    const double t_scale = tau.norm() / tau_ref.norm();
    CHECK(t_scale > 0.0 && t_scale < 1.0);
    CHECK((tau - t_scale * tau_ref).cwiseAbs().maxCoeff() <= 1e-11);
    CHECK(std::abs(tau[2] - 0.01) <= 1e-10);
  }

  // 4. Returns zero when infeasible or zero ref
  {
    const Eigen::MatrixXd a_rw(3, 0);
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d b_body(0.0, 0.0, 3e-5);
    const Eigen::VectorXd rw_max(0);
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 1.0);

    const auto [u_rw, u_mtq] = allocate_lp(
        Eigen::Vector3d(1e-5, 0.0, 1e-5), a_rw, a_mtq, b_body, rw_max, mtq_max);
    CHECK(u_rw.size() == 0);
    CHECK(u_mtq.cwiseAbs().maxCoeff() <= 1e-14);

    const Eigen::Matrix3d a_rw_3 = Eigen::Matrix3d::Identity();
    const auto [u_rw2, u_mtq2] = allocate_lp(
        Eigen::Vector3d::Zero(), a_rw_3, a_mtq, b_body,
        Eigen::VectorXd::Constant(3, 0.1), mtq_max);
    CHECK(u_rw2.cwiseAbs().maxCoeff() <= 1e-14);
    CHECK(u_mtq2.cwiseAbs().maxCoeff() <= 1e-14);
  }

  // 5. Redundant 4-RW pyramid: minimum-effort solution, no wheel at a limit.
  //    Analytic: for tau = [t, 0, 0] the unique minimum of sum |u_k| is
  //    u = [t / (2 sin b), 0, -t / (2 sin b), 0]; for tau = [0, 0, t] every
  //    minimum has sum |u_k| = t / cos b with all u_k >= 0.
  {
    // Magic-angle pyramid: tan(b) = sqrt(2).
    const double sb = std::sqrt(2.0 / 3.0);
    const double cb = std::sqrt(1.0 / 3.0);
    Eigen::MatrixXd a_rw(3, 4);
    a_rw << sb, 0.0, -sb, 0.0, 0.0, sb, 0.0, -sb, cb, cb, cb, cb;
    const Eigen::MatrixXd a_mtq(3, 0);
    const Eigen::Vector3d b_body(2e-5, -1e-5, 3e-5);
    const Eigen::VectorXd rw_max = Eigen::VectorXd::Constant(4, 5e-3);
    const Eigen::VectorXd mtq_max(0);
    const double t = 1e-6;

    const auto [u_x, m_x] = allocate_lp(Eigen::Vector3d(t, 0.0, 0.0), a_rw,
                                        a_mtq, b_body, rw_max, mtq_max);
    Eigen::Vector4d u_x_expected(t / (2.0 * sb), 0.0, -t / (2.0 * sb), 0.0);
    CHECK((u_x - u_x_expected).cwiseAbs().maxCoeff() <= 1e-15);
    CHECK(m_x.size() == 0);

    const auto [u_z, m_z] = allocate_lp(Eigen::Vector3d(0.0, 0.0, t), a_rw,
                                        a_mtq, b_body, rw_max, mtq_max);
    CHECK(std::abs(u_z.cwiseAbs().sum() - t / cb) <= 1e-15);
    CHECK(u_z.minCoeff() >= -1e-18);
    CHECK((a_rw * u_z - Eigen::Vector3d(0.0, 0.0, t)).cwiseAbs().maxCoeff() <=
          1e-18);
  }

  // 6. 3 RW + 3 MTQ, small request: wheels are far cheaper per unit of
  //    normalized effort, so the unique minimum is u_rw = tau, u_mtq = 0.
  {
    const Eigen::Matrix3d a_rw = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d a_mtq = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d b_body(2e-5, -1e-5, 3e-5);
    const Eigen::VectorXd rw_max = Eigen::VectorXd::Constant(3, 5e-3);
    const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 0.2);
    const Eigen::Vector3d tau_ref(1e-6, -2e-7, 3e-7);

    const auto [u_rw, u_mtq] =
        allocate_lp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max);
    CHECK((u_rw - tau_ref).cwiseAbs().maxCoeff() <= 1e-15);
    CHECK(u_mtq.cwiseAbs().maxCoeff() <= 1e-15);
  }

  return 0;
}
