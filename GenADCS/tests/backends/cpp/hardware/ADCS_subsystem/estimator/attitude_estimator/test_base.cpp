#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/base.hpp"
#include <stdexcept>
using namespace omni::hardware::estimator;
int main() {
  Eigen::Vector4d q(2, 0, 0, 0);
  AttitudeEstimator e(q, Eigen::Vector3d::Zero(), Eigen::MatrixXd(Matrix6::Identity()),
                      Eigen::Matrix3d::Identity(), {"kalman_gain"});
  CHECK((e.quaternion - Eigen::Vector4d(1, 0, 0, 0)).norm() < 1e-14);
  auto state = e.prepare();
  state.rate.x() = 7;
  CHECK(e.prepare().rate.x() == 0);
  bool rejected = false;
  try {
    AttitudeEstimator bad(Eigen::Vector4d::Zero(), Eigen::Vector3d::Zero(),
                          Eigen::MatrixXd(Matrix6::Identity()), Eigen::Matrix3d::Identity());
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    AttitudeEstimator bad(q, Eigen::Vector3d::Zero(), -Eigen::MatrixXd(Matrix6::Identity()),
                          Eigen::Matrix3d::Identity());
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    AttitudeEstimator bad(q, Eigen::Vector3d::Zero(), Eigen::MatrixXd(Matrix6::Identity()),
                          Eigen::Matrix3d::Identity(), {"invalid"});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);

  auto valid = [&](const Matrix6 &p, const Eigen::Matrix3d &a) {
    try {
      AttitudeEstimator candidate(q, Eigen::Vector3d::Zero(), p, a);
      return true;
    } catch (const std::invalid_argument &) {
      return false;
    }
  };
  Matrix6 p = Matrix6::Identity();
  p(0, 0) = 1e-24;
  p(0, 1) = p(1, 0) = 1e-12;
  CHECK(valid(p, Eigen::Matrix3d::Zero()));
  p(0, 0) = 0.9e-24;
  CHECK(!valid(p, Eigen::Matrix3d::Zero()));
  p(0, 0) = 0.0;
  CHECK(!valid(p, Eigen::Matrix3d::Zero()));
  CHECK(!valid(Matrix6::Identity(), -5e-13 * Eigen::Matrix3d::Identity()));
}
