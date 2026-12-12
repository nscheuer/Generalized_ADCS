#include "check.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/allocator.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/l2allocator.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/linftyallocator.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/lpallocator.hpp"
#include "hardware/ADCS_subsystem/controllers/allocator/qpallocator.hpp"

#include <Eigen/Core>
#include <stdexcept>
#include <string>

using namespace omni::hardware::controllers;

namespace {

// True when fn throws std::invalid_argument whose message names `arg`.
template <typename Fn> bool rejects(Fn fn, const std::string &arg) {
  try {
    fn();
  } catch (const std::invalid_argument &err) {
    return std::string(err.what()).find(arg) != std::string::npos;
  }
  return false;
}

} // namespace

int main() {
  // Four wheels. Only the sizes are checked before the first throw, so any
  // 4 x 3 a_pinv and 4 x 4 null_proj will do.
  const Eigen::MatrixXd a_pinv = Eigen::MatrixXd::Ones(4, 3);
  const Eigen::MatrixXd null_proj = Eigen::MatrixXd::Identity(4, 4);
  const Eigen::MatrixXd null_basis = Eigen::MatrixXd::Ones(4, 1);
  const Eigen::VectorXd u_0 = Eigen::VectorXd::Zero(4);
  const Eigen::VectorXd max_torque = Eigen::VectorXd::Constant(4, 1e-3);
  const Eigen::Vector3d tau(1e-4, -2e-4, 3e-4);

  // allocate_l2
  const Eigen::VectorXd mt_short = max_torque.head(1);
  CHECK(rejects(
      [&] { allocate_l2(tau, a_pinv, null_proj, u_0, mt_short); },
      "max_torque"));
  CHECK(rejects(
      [&] { allocate_l2(tau, a_pinv.leftCols(2), null_proj, u_0, max_torque); },
      "a_pinv"));
  CHECK(rejects(
      [&] { allocate_l2(tau, a_pinv, null_proj.topRows(2), u_0, max_torque); },
      "null_proj"));
  CHECK(rejects(
      [&] { allocate_l2(tau, a_pinv, null_proj, u_0.head(2), max_torque); },
      "null_proj"));

  // allocate_linfinity
  CHECK(rejects(
      [&] {
        allocate_linfinity(tau, a_pinv, null_basis, null_proj, u_0, mt_short);
      },
      "max_torque"));
  CHECK(rejects(
      [&] {
        allocate_linfinity(tau, a_pinv, null_basis.topRows(2), null_proj, u_0,
                           max_torque);
      },
      "null_basis"));

  // desaturate_nullspace
  const Eigen::VectorXd u_rw = Eigen::VectorXd::Zero(4);
  CHECK(rejects(
      [&] {
        desaturate_nullspace(u_rw, null_basis, null_proj, u_0, mt_short);
      },
      "max_torque"));
  CHECK(rejects(
      [&] {
        desaturate_nullspace(u_rw, null_basis.topRows(2), null_proj, u_0,
                             max_torque);
      },
      "null_basis"));

  // allocate_lp and allocate_qp share one check.
  const Eigen::MatrixXd a_rw = Eigen::MatrixXd::Identity(3, 3);
  const Eigen::MatrixXd a_mtq = Eigen::MatrixXd::Identity(3, 3);
  const Eigen::Vector3d b_body(1e-5, 2e-5, 3e-5);
  const Eigen::VectorXd rw_max = Eigen::VectorXd::Constant(3, 1e-3);
  const Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 0.2);
  for (const bool lp : {true, false}) {
    const auto call = [&](const Eigen::MatrixXd &arw,
                          const Eigen::MatrixXd &amtq,
                          const Eigen::VectorXd &rmax,
                          const Eigen::VectorXd &mmax) {
      if (lp) {
        allocate_lp(tau, arw, amtq, b_body, rmax, mmax);
      } else {
        allocate_qp(tau, arw, amtq, b_body, rmax, mmax);
      }
    };
    CHECK(rejects([&] { call(a_rw, a_mtq, rw_max.head(1), mtq_max); },
                  "rw_max_torque"));
    CHECK(rejects([&] { call(a_rw, a_mtq, rw_max, Eigen::VectorXd(0)); },
                  "mtq_max_dipole"));
    CHECK(rejects([&] { call(a_rw.topRows(2), a_mtq, rw_max, mtq_max); },
                  "a_rw"));
    CHECK(rejects([&] { call(a_rw, a_mtq.topRows(2), rw_max, mtq_max); },
                  "a_mtq"));
  }

  // Consistent sizes still run. Three orthogonal wheels with a_pinv = I and
  // no null space: the L2 command is tau itself, inside the 1e-3 limits.
  const Eigen::MatrixXd eye3 = Eigen::MatrixXd::Identity(3, 3);
  const Eigen::VectorXd u_l2 = allocate_l2(
      tau, eye3, Eigen::MatrixXd::Zero(3, 3), Eigen::VectorXd::Zero(3),
      Eigen::VectorXd::Constant(3, 1e-3));
  CHECK((u_l2 - tau).cwiseAbs().maxCoeff() < 1e-15);
  // Wheels only, as the controller calls LP/QP when magnetorquers dump
  // momentum.
  const auto lp = allocate_lp(tau, eye3, Eigen::MatrixXd::Zero(3, 0), b_body,
                              Eigen::VectorXd::Constant(3, 1e-3),
                              Eigen::VectorXd(0));
  CHECK((lp.first - tau).cwiseAbs().maxCoeff() < 1e-12);
  CHECK(lp.second.size() == 0);
  return 0;
}
