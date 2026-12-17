#include "feedback.hpp"

#include <Eigen/Eigenvalues>
#include <stdexcept>

namespace omni::hardware::controllers {

Eigen::Matrix3d to_gain_matrix(double value, const std::string &name) {
  return to_gain_matrix(Eigen::Vector3d(value, value, value), name);
}

Eigen::Matrix3d to_gain_matrix(const Eigen::Vector3d &value, const std::string &name) {
  const Eigen::Matrix3d mat = value.asDiagonal();
  return to_gain_matrix(mat, name);
}

Eigen::Matrix3d to_gain_matrix(const Eigen::Matrix3d &value, const std::string &name) {
  if (!value.allFinite()) {
    throw std::invalid_argument(name + " must be finite");
  }
  return value;
}

Eigen::Matrix3d to_gain_matrix(double value, const std::string &name, bool require_spd) {
  return to_gain_matrix(Eigen::Vector3d(value, value, value), name, require_spd);
}

Eigen::Matrix3d to_gain_matrix(const Eigen::Vector3d &value, const std::string &name,
                               bool require_spd) {
  const Eigen::Matrix3d mat = value.asDiagonal();
  return to_gain_matrix(mat, name, require_spd);
}

Eigen::Matrix3d to_gain_matrix(const Eigen::Matrix3d &value, const std::string &name,
                               bool require_spd) {
  const Eigen::Matrix3d mat = to_gain_matrix(value, name);
  // Normalize only for the explicit definiteness check, leaving the input intact.
  const double scale = mat.cwiseAbs().maxCoeff();
  const Eigen::Matrix3d scaled = mat / (scale > 0.0 ? scale : 1.0);
  if (!scaled.isApprox(scaled.transpose(), 1e-8)) {
    throw std::invalid_argument(name + " must be symmetric");
  }
  const Eigen::Matrix3d sym = 0.5 * (scaled + scaled.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(sym);
  if (solver.info() != Eigen::Success) {
    throw std::invalid_argument(name + " eigendecomposition failed");
  }
  const double min_eig = solver.eigenvalues().minCoeff();
  if (require_spd && min_eig <= 0.0) {
    throw std::invalid_argument(name + " must be positive definite");
  }
  // Allow roundoff in a damping null direction, relative to the gain scale.
  if (!require_spd && min_eig < -1e-12) {
    throw std::invalid_argument(name + " must be positive semidefinite");
  }
  return mat;
}

} // namespace omni::hardware::controllers
