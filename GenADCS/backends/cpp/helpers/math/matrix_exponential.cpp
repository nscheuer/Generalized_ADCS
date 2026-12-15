#include "matrix_exponential.hpp"
#include <array>
#include <cmath>
#include <stdexcept>

namespace omni::math {
namespace {
// Pade(13) numerator coefficients b_0..b_13 (Higham 2005).
constexpr std::array<double, 14> kPade13 = {
    64764752532480000.0, 32382376266240000.0, 7771770303897600.0,
    1187353796428800.0,  129060195264000.0,   10559470521600.0,
    670442572800.0,      33522128640.0,       1323241920.0,
    40840800.0,          960960.0,            16380.0,
    182.0,               1.0};
// Largest 1-norm for which unscaled Pade(13) meets double precision.
constexpr double kTheta13 = 5.371920351148152;
} // namespace

Eigen::MatrixXd matrix_exponential(const Eigen::MatrixXd &matrix) {
  if (matrix.rows() != matrix.cols()) {
    throw std::invalid_argument("matrix must be square");
  }
  if (!matrix.allFinite()) {
    throw std::invalid_argument("matrix must be finite");
  }
  const Eigen::Index n = matrix.rows();
  const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(n, n);
  if (n == 0) {
    return identity;
  }
  const double norm1 = matrix.cwiseAbs().colwise().sum().maxCoeff();
  int squarings = 0;
  if (norm1 > kTheta13) {
    squarings = static_cast<int>(std::ceil(std::log2(norm1 / kTheta13)));
  }
  const auto &b = kPade13;
  const Eigen::MatrixXd a = matrix / std::pow(2.0, squarings);
  const Eigen::MatrixXd a2 = a * a;
  const Eigen::MatrixXd a4 = a2 * a2;
  const Eigen::MatrixXd a6 = a4 * a2;
  const Eigen::MatrixXd u =
      a * (a6 * (b[13] * a6 + b[11] * a4 + b[9] * a2) + b[7] * a6 +
           b[5] * a4 + b[3] * a2 + b[1] * identity);
  const Eigen::MatrixXd v = a6 * (b[12] * a6 + b[10] * a4 + b[8] * a2) +
                            b[6] * a6 + b[4] * a4 + b[2] * a2 +
                            b[0] * identity;
  Eigen::MatrixXd result = (v - u).partialPivLu().solve(v + u);
  for (int i = 0; i < squarings; ++i) {
    result = (result * result).eval();
  }
  return result;
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
van_loan_discretize(const Eigen::MatrixXd &transfer,
                    const Eigen::MatrixXd &continuous_psd, double dt) {
  const Eigen::Index n = transfer.rows();
  if (transfer.cols() != n || continuous_psd.rows() != n ||
      continuous_psd.cols() != n) {
    throw std::invalid_argument(
        "transfer and continuous_psd must be matching square matrices");
  }
  if (!std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("dt must be finite and nonnegative");
  }
  Eigen::MatrixXd block = Eigen::MatrixXd::Zero(2 * n, 2 * n);
  block.topLeftCorner(n, n) = -transfer * dt;
  block.topRightCorner(n, n) = continuous_psd * dt;
  block.bottomRightCorner(n, n) = transfer.transpose() * dt;
  const Eigen::MatrixXd e = matrix_exponential(block);
  Eigen::MatrixXd phi = e.bottomRightCorner(n, n).transpose();
  Eigen::MatrixXd qd = phi * e.topRightCorner(n, n);
  return {phi, 0.5 * (qd + qd.transpose())};
}

Eigen::MatrixXd zero_order_hold_noise(const Eigen::MatrixXd &transfer,
                                      const Eigen::MatrixXd &input,
                                      const Eigen::MatrixXd &input_covariance,
                                      double dt) {
  const Eigen::Index n = transfer.rows(), m = input.cols();
  if (transfer.cols() != n || input.rows() != n ||
      input_covariance.rows() != m || input_covariance.cols() != m) {
    throw std::invalid_argument("input shapes do not match transfer");
  }
  if (!std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("dt must be finite and nonnegative");
  }
  if (m == 0 || input_covariance.isZero(0.0)) {
    return Eigen::MatrixXd::Zero(n, n);
  }
  Eigen::MatrixXd block = Eigen::MatrixXd::Zero(n + m, n + m);
  block.topLeftCorner(n, n) = transfer * dt;
  block.topRightCorner(n, m) = input * dt;
  const Eigen::MatrixXd gamma = matrix_exponential(block).topRightCorner(n, m);
  const Eigen::MatrixXd result = gamma * input_covariance * gamma.transpose();
  return 0.5 * (result + result.transpose());
}
} // namespace omni::math
