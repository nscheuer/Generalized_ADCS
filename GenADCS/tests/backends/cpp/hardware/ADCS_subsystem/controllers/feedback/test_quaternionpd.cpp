#include "check.hpp"
#include "hardware/ADCS_subsystem/controllers/feedback/quaternionpd.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace omni::hardware::controllers;

int main() {
  // 1. Gain validation
  QuaternionPD fb(0.5, Eigen::Vector3d(1.0, 1.2, 1.4));
  CHECK(fb.kind() == FB_QUATERNION_PD);
  const auto [kp, kd] = fb.to_matrices();
  CHECK(kp.rows() == 3 && kp.cols() == 3);
  CHECK(kd.rows() == 3 && kd.cols() == 3);

  bool threw_kp = false;
  try {
    QuaternionPD bad_kp(std::numeric_limits<double>::quiet_NaN(), 1.0);
  } catch (const std::invalid_argument &) {
    threw_kp = true;
  }
  CHECK(threw_kp);

  bool threw_kd = false;
  try {
    QuaternionPD bad_kd(0.5, std::numeric_limits<double>::infinity());
  } catch (const std::invalid_argument &) {
    threw_kd = true;
  }
  CHECK(threw_kd);

  Eigen::Matrix3d directed = 1e-9 * Eigen::Matrix3d::Identity();
  directed(0, 1) = 9e-9;
  CHECK(to_gain_matrix(directed, "kd") == directed);
  bool rejected = false;
  try {
    to_gain_matrix(directed, "kd", false);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);

  // 2. Restoring + gyroscopic + feedforward torque
  const double pi = std::acos(-1.0);
  const Eigen::Vector4d q(std::cos(pi / 6.0), std::sin(pi / 6.0), 0.0, 0.0);
  const Eigen::Vector3d w(0.1, -0.2, 0.3);
  const Eigen::Vector4d qd(1.0, 0.0, 0.0, 0.0);
  const Eigen::Vector3d wd(0.05, 0.0, -0.1);
  const Eigen::Vector3d ff(0.01, -0.02, 0.03);
  const Eigen::Vector3d wheel_momenta(0.02, -0.01, 0.04);
  const Eigen::Matrix3d inertia =
      Eigen::Vector3d(0.15, 0.12, 0.08).asDiagonal();
  const Eigen::Matrix3d wheel_axes = Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d kp_mat = 0.5 * Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d kd_mat = Eigen::Vector3d(1.0, 1.2, 1.4).asDiagonal();

  const Eigen::Vector3d tau = quaternion_pd_step(
      q, w, qd, wd, ff, wheel_momenta, inertia, wheel_axes, kp_mat, kd_mat);

  const Eigen::Vector3d q_e(-std::sin(pi / 6.0), 0.0, 0.0);
  const Eigen::Vector3d h_tot =
      inertia * w + wheel_axes.transpose() * wheel_momenta;
  const Eigen::Vector3d expected =
      -(kp_mat * q_e) - (kd_mat * (w - wd)) + w.cross(h_tot) + ff;
  CHECK(tau.isApprox(expected, 1e-12));

  // 3. Shortest-path sign flip
  const Eigen::Vector4d qd_pos(1.0, 0.0, 0.0, 0.0);
  const Eigen::Vector4d qd_neg = -qd_pos;
  const Eigen::Vector3d zero3 = Eigen::Vector3d::Zero();
  const Eigen::Matrix3d kd_iso = 1.4 * Eigen::Matrix3d::Identity();

  const Eigen::Vector3d tau_pos =
      quaternion_pd_step(q, zero3, qd_pos, zero3, zero3, zero3, inertia,
                         wheel_axes, kp_mat, kd_iso);
  const Eigen::Vector3d tau_neg =
      quaternion_pd_step(q, zero3, qd_neg, zero3, zero3, zero3, inertia,
                         wheel_axes, kp_mat, kd_iso);
  CHECK(tau_pos[0] > 0.0);
  CHECK(tau_pos.tail<2>().isApprox(Eigen::Vector2d::Zero(), 1e-12));
  CHECK(tau_pos.isApprox(tau_neg, 1e-12));

  // Quarter turns about x and y do not commute. The relative vector part is
  // (-1, 1, 1)/2 for either representation of the target.
  const double c = std::sqrt(0.5);
  for (const double sign : {-1.0, 1.0}) {
    const auto command = quaternion_pd_step(
        Eigen::Vector4d(c, c, 0, 0), zero3, sign * Eigen::Vector4d(c, 0, c, 0),
        zero3, zero3, zero3, inertia, wheel_axes,
        Eigen::Vector3d(0.8, 0.4, 0.6).asDiagonal(), kd_iso);
    CHECK((command - Eigen::Vector3d(0.4, -0.2, -0.3)).norm() < 2e-14);
  }
  return 0;
}
