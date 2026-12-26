#include "noise.hpp"
#include "../helpers/random/philox.hpp"
#include <cmath>
#include <stdexcept>
namespace omni::noise {
namespace {
Eigen::VectorXd broadcast(const Eigen::VectorXd &value, Eigen::Index size,
                          const char *message) {
  if (value.size() == 1) {
    return Eigen::VectorXd::Constant(size, value[0]);
  }
  if (value.size() != size) {
    throw std::invalid_argument(message);
  }
  return value;
}
} // namespace
Noise::Noise(std::optional<Eigen::MatrixXd> c,
             std::optional<Eigen::VectorXd> mean_value,
             std::optional<Bounds> bounds_value)
    : covariance(std::move(c)) {
  if (!covariance) {
    if (mean_value || bounds_value) {
      throw std::invalid_argument("mean and bounds require a covariance");
    }
    return;
  }
  const auto &m = *covariance;
  if (m.rows() == 0 || m.rows() != m.cols() || !m.allFinite()) {
    throw std::invalid_argument("covariance must be a finite non-empty square matrix");
  }
  if ((m.diagonal().array() <= 0.0).any()) {
    throw std::invalid_argument("covariance must be positive definite");
  }
  // Check symmetry in correlation units, independent of other axes.
  const Eigen::VectorXd sigma = m.diagonal().cwiseSqrt();
  for (Eigen::Index i = 0; i < m.rows(); ++i) {
    for (Eigen::Index j = 0; j < i; ++j) {
      if (std::abs(m(i, j) - m(j, i)) > 1e-12 * (sigma[i] * sigma[j])) {
        throw std::invalid_argument("covariance must be symmetric");
      }
    }
  }
  Eigen::LLT<Eigen::MatrixXd> factor(m);
  if (factor.info() != Eigen::Success) {
    throw std::invalid_argument("covariance must be positive definite");
  }
  cholesky_factor = Eigen::MatrixXd(factor.matrixL());
  const Eigen::Index size = m.rows();
  if (mean_value) {
    Eigen::VectorXd offset = broadcast(
        *mean_value, size,
        "mean must be a scalar or match the covariance dimension");
    if (!offset.allFinite()) {
      throw std::invalid_argument("mean must be finite");
    }
    mean = std::move(offset);
  }
  if (bounds_value) {
    Eigen::VectorXd lower = broadcast(
        bounds_value->first, size,
        "lower bound must be a scalar or match the covariance dimension");
    Eigen::VectorXd upper = broadcast(
        bounds_value->second, size,
        "upper bound must be a scalar or match the covariance dimension");
    if (lower.hasNaN() || upper.hasNaN()) {
      throw std::invalid_argument("bounds must not be NaN");
    }
    if ((lower.array() > upper.array()).any()) {
      throw std::invalid_argument(
          "each lower bound must be <= the upper bound");
    }
    bounds = Bounds(std::move(lower), std::move(upper));
  }
}
Eigen::VectorXd Noise::shape(Eigen::VectorXd sample_value) const {
  if (mean) {
    sample_value += *mean;
  }
  if (bounds) {
    sample_value = sample_value.cwiseMax(bounds->first).cwiseMin(bounds->second);
  }
  return sample_value;
}
Eigen::VectorXd Noise::sample(std::uint64_t seed_value,
                              std::uint64_t tick_value) const {
  if (!cholesky_factor) {
    throw std::logic_error(
        "configure a covariance or use a concrete noise model");
  }
  // Standalone covariance draws use their own stream. Stream 0 belongs
  // to the first sensor in a simulation.
  auto values = omni::helpers::random::standard_normals(
      seed_value, tick_value, 0x40000000U, static_cast<std::uint32_t>(cholesky_factor->rows()));
  return *cholesky_factor * Eigen::Map<Eigen::VectorXd>(values.data(), values.size());
}
Eigen::VectorXd Noise::apply(const Eigen::VectorXd &value, double) {
  if (!cholesky_factor) {
    throw std::logic_error(
        "configure a covariance or use a concrete noise model");
  }
  if (value.size() != cholesky_factor->rows()) {
    throw std::invalid_argument("value length must match noise covariance");
  }
  return value + shape(sample(seed, tick++));
}
} // namespace omni::noise
