#include "check.hpp"
#include "hardware/ADCS_subsystem/controllers/feedback/mrpfeedbacklinearization.hpp"

#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace omni::hardware::controllers;

int main() {
  MRPFeedbackLinearized fb(0.5, Eigen::Vector3d(1.0, 1.2, 1.4));
  const auto [kp, kd] = fb.to_matrices();
  CHECK(kp.rows() == 3 && kp.cols() == 3);
  CHECK(kd.rows() == 3 && kd.cols() == 3);

  bool threw_kp = false;
  try {
    MRPFeedbackLinearized bad_kp(std::numeric_limits<double>::quiet_NaN(), 1.0);
  } catch (const std::invalid_argument &) {
    threw_kp = true;
  }
  CHECK(threw_kp);

  bool threw_kd = false;
  try {
    MRPFeedbackLinearized bad_kd(0.5, std::numeric_limits<double>::infinity());
  } catch (const std::invalid_argument &) {
    threw_kd = true;
  }
  CHECK(threw_kd);

  const double pi = std::acos(-1.0);
  const Eigen::Vector4d q(std::cos(pi / 6.0), std::sin(pi / 6.0), 0.0, 0.0);
  const Eigen::Vector3d w = Eigen::Vector3d::Zero();
  const Eigen::Vector4d qd(1.0, 0.0, 0.0, 0.0);
  const Eigen::Vector3d wd = Eigen::Vector3d::Zero();
  const Eigen::Matrix3d inertia = Eigen::Vector3d(0.15, 0.12, 0.08).asDiagonal();
  const Eigen::Vector3d tau = mrp_feedback_linearized_step(
      q, w, qd, wd, wd, wd, Eigen::Vector3d::Zero(), inertia, inertia,
      Eigen::Matrix3d::Identity(), 0.5 * Eigen::Matrix3d::Identity(),
      1.4 * Eigen::Matrix3d::Identity());
  CHECK(tau[0] > 0.0);
  CHECK(tau.tail<2>().isApprox(Eigen::Vector2d::Zero(), 1e-12));

  // At identity with spherical inertia, J (a_d - Kd (w - w_d)) + feedforward.
  const Eigen::Matrix3d eye = Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d j = 0.15 * eye;
  const auto damped = mrp_feedback_linearized_step(
      qd, Eigen::Vector3d(0.1, -0.2, 0.3), qd, Eigen::Vector3d(-0.1, 0.25, 0),
      Eigen::Vector3d(0.05, -0.03, 0.08), Eigen::Vector3d(0, 0, 0.004), w, j, j,
      eye, eye, Eigen::Vector3d(0.1, 0.2, 0.3).asDiagonal());
  CHECK((damped - Eigen::Vector3d(0.0045, 0.009, 0.0025)).norm() < 2e-14);

  // Going from +170 to -170 degrees should use the nearby shadow set.
  const double half = 85.0 * pi / 180.0;
  const double s = std::tan(half / 2.0);
  const auto shadow = mrp_feedback_linearized_step(
      Eigen::Vector4d(std::cos(half), std::sin(half), 0, 0), w,
      Eigen::Vector4d(std::cos(half), -std::sin(half), 0, 0), w, w, w, w, j, j,
      eye, 0.5 * eye, eye);
  const double expected = -0.3 * (1.0 / s - s) / (1.0 + s * s);
  CHECK((shadow - Eigen::Vector3d(expected, 0, 0)).norm() < 2e-14);
  return 0;
}
