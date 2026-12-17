#pragma once
#include <Eigen/Dense>
#include <cstdint>
#include <optional>
#include <utility>
namespace omni::noise {
/// @brief Gaussian covariance noise model with Cholesky factorization.
///
/// apply() adds n = clip(mean + L z, lower, upper) with z ~ N(0, I). The
/// mean and bounds are optional (zero mean, no clipping) and clip the noise
/// sample, not the output.
class Noise {
public:
  /// @brief Lower and upper per-axis limits on the noise sample.
  using Bounds = std::pair<Eigen::VectorXd, Eigen::VectorXd>;
  /// @brief Construct a Noise model from an optional covariance matrix.
  /// @param covariance Square positive-definite covariance matrix, or std::nullopt.
  /// @param mean Constant noise offset (size 1 broadcasts), or std::nullopt.
  /// @param bounds (lower, upper) limits on the sample (size 1 broadcasts;
  /// +/-inf allowed), or std::nullopt.
  explicit Noise(std::optional<Eigen::MatrixXd> covariance = std::nullopt,
                 std::optional<Eigen::VectorXd> mean = std::nullopt,
                 std::optional<Bounds> bounds = std::nullopt);
  /// @brief Set the seed and restart standalone sampling at tick zero.
  void set_seed(std::uint64_t value) {
    seed = value;
    tick = 0;
  }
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
  /// @brief Apply the mean offset and bounds to a zero-mean sample.
  /// @param sample Zero-mean correlated sample L z.
  /// @return clip(mean + sample, lower, upper).
  Eigen::VectorXd shape(Eigen::VectorXd sample) const;
  /// @brief Configured covariance matrix, if any.
  std::optional<Eigen::MatrixXd> covariance;
  /// @brief Lower-triangular Cholesky factor of the covariance matrix, if configured.
  std::optional<Eigen::MatrixXd> cholesky_factor;
  /// @brief Constant noise offset, if configured.
  std::optional<Eigen::VectorXd> mean;
  /// @brief Per-axis (lower, upper) limits on the noise sample, if configured.
  std::optional<Bounds> bounds;
  /// @brief Random seed for deterministic sampling.
  std::uint64_t seed = 0;
  /// @brief Internal simulation tick counter.
  std::uint64_t tick = 0;
};
} // namespace omni::noise
