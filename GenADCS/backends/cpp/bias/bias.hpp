#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace omni::bias {

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;

/// Philox stream of the bias random walk; measurement noise uses other
/// streams.
inline constexpr std::uint32_t BIAS_STREAM = 0x80000000U;

/// Advance a drifting, bounded random-walk bias by @p dt_seconds:
/// clamp(b + drift_rate * dt + standard_deviation * sqrt(dt) * draw).
Vector advance_bias(const Vector &current, const Vector &drift_rate,
                    const Vector &standard_deviation, const Vector &lower,
                    const Vector &upper, double dt_seconds,
                    const Vector &standard_normal_draw);

/// Sensor bias model: initial value, linear drift, bounded random walk and
/// scale-factor error. A sensor that owns the model reads (1 + f) h + b.
class Bias {
public:
  /// Construct a bias model, expanding scalar vectors to match the largest input.
  /// @param bias Initial bias vector.
  /// @param std_bias Random-walk diffusion rate per sqrt(s).
  /// @param lower Elementwise lower clamp bounds.
  /// @param upper Elementwise upper clamp bounds.
  explicit Bias(Vector bias = {0.0}, Vector std_bias = {0.0},
                Vector lower = {-std::numeric_limits<double>::infinity()},
                Vector upper = {std::numeric_limits<double>::infinity()});

  const Vector &bias() const noexcept { return bias_; }
  const Vector &std_bias() const noexcept { return std_bias_; }
  const Vector &estimated_std_bias() const noexcept {
    return estimated_std_bias_;
  }
  const Vector &lower_bounds() const noexcept { return lower_; }
  const Vector &upper_bounds() const noexcept { return upper_; }
  /// Linear drift rate per second.
  const Vector &drift_rate() const noexcept { return drift_rate_; }
  /// Fractional scale-factor (gain) error f.
  const Vector &scale_factor_error() const noexcept {
    return scale_factor_error_;
  }
  std::uint64_t random_tick() const noexcept { return random_tick_; }
  double last_bias_time() const noexcept { return last_bias_time_; }
  void set_bias(Vector value);
  void set_std_bias(Vector value);
  void set_estimated_std_bias(Vector value);
  void set_bounds(Vector lower, Vector upper);
  void set_drift_rate(Vector value);
  void set_scale_factor_error(Vector value);
  void set_last_bias_time(double value) noexcept { last_bias_time_ = value; }

  /// Return true when the bias, diffusion rate, drift rate or scale-factor
  /// error is non-zero.
  explicit operator bool() const noexcept;
  /// Return true when the bias changes with time (drift or random walk).
  bool varies() const noexcept;
  /// Return an independent copy of this bias model.
  Bias copy() const;
  /// Broadcast a scalar bias model to @p length elements.
  Bias broadcast_to(std::size_t length, const char *owner = "sensor") const;
  /// Compute the discrete-time process noise covariance matrix Q = PSD * dt.
  Matrix process_covariance(double dt = 1.0) const;
  /// Compute the diagonal continuous-time process noise PSD matrix.
  Matrix process_psd() const;
  /// Advance the bounded random walk using an external standard-normal draw.
  /// @param j2000 Current epoch in Julian centuries past J2000.0.
  /// @param elapsed_seconds Elapsed time since the previous update in seconds.
  /// @param standard_normal_draw Standard-normal variates matching the bias length.
  void update(double j2000, double elapsed_seconds,
              const Vector &standard_normal_draw);
  /// Advance by @p elapsed_seconds of drift and random walk, then clamp.
  /// Nothing happens for elapsed times <= 0.
  void advance(double elapsed_seconds, const Vector &standard_normal_draw);
  /// Advance with a Philox draw keyed by (seed, internal tick, stream).
  void advance(double elapsed_seconds, std::uint64_t seed = 0,
               std::uint32_t stream = BIAS_STREAM);
  /// Return the current bias vector.
  Vector get_bias() const { return bias_; }
  /// Apply the model to @p value:
  /// (1 + scale_factor_error) * value + bias.
  Vector apply(const Vector &value) const;

private:
  Vector bias_, std_bias_, estimated_std_bias_, lower_, upper_, drift_rate_,
      scale_factor_error_;
  double last_bias_time_ = std::numeric_limits<double>::quiet_NaN();
  std::uint64_t random_tick_ = 0;
};

} // namespace omni::bias
