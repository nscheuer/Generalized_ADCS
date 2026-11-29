#pragma once
#include <Eigen/Dense>
#include <cstdint>
#include <optional>
namespace omni::noise {
/// @brief Gaussian covariance noise model with Cholesky factorization.
class Noise {
public:
  /// @brief Construct a Noise model from an optional covariance matrix.
  /// @param covariance Square positive-definite covariance matrix, or std::nullopt.
  explicit Noise(std::optional<Eigen::MatrixXd> covariance = std::nullopt);
  /// @brief Apply additive correlated Gaussian noise to a vector.
  /// @param value Nominal input vector.
  /// @param dt Time step in seconds.
  /// @return Noisy vector.
  Eigen::VectorXd apply(const Eigen::VectorXd &value, double dt);
  /// @brief Draw a correlated zero-mean Gaussian noise sample.
  /// @param seed Random seed.
  /// @param tick Simulation tick counter.
  /// @return Correlated zero-mean Gaussian noise vector.
  Eigen::VectorXd sample(std::uint64_t seed, std::uint64_t tick) const;
  /// @brief Configured covariance matrix, if any.
  std::optional<Eigen::MatrixXd> covariance;
  /// @brief Lower-triangular Cholesky factor of the covariance matrix, if configured.
  std::optional<Eigen::MatrixXd> cholesky_factor;
  /// @brief Random seed for deterministic sampling.
  std::uint64_t seed = 0;
  /// @brief Internal simulation tick counter.
  std::uint64_t tick = 0;
};
} // namespace omni::noise
