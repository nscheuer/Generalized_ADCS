#include "bias.hpp"
#include "../helpers/random/philox.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace omni::bias {
namespace {
Vector expand(Vector value, std::size_t size) {
  if (value.size() == size) {
    return value;
  }
  if (value.size() == 1) {
    return Vector(size, value.front());
  }
  throw std::invalid_argument(
      "bias values must be scalar or have matching lengths");
}
} // namespace

Vector advance_bias(const Vector &current, const Vector &drift_rate,
                    const Vector &standard_deviation, const Vector &lower,
                    const Vector &upper, double dt_seconds,
                    const Vector &draw) {
  if (!std::isfinite(dt_seconds) || dt_seconds < 0.0) {
    throw std::invalid_argument("elapsed time must be finite and non-negative");
  }
  const auto size = current.size();
  if (drift_rate.size() != size || standard_deviation.size() != size ||
      lower.size() != size || upper.size() != size || draw.size() != size) {
    throw std::invalid_argument("random draw length must match bias length");
  }
  const double scale = std::sqrt(dt_seconds);
  Vector result(size);
  for (std::size_t i = 0; i < size; ++i) {
    const double candidate = current[i] + drift_rate[i] * dt_seconds +
                             standard_deviation[i] * scale * draw[i];
    result[i] = std::min(std::max(candidate, lower[i]), upper[i]);
  }
  return result;
}

Bias::Bias(Vector bias, Vector std_bias, Vector lower, Vector upper) {
  if (bias.empty() || std_bias.empty() || lower.empty() || upper.empty()) {
    throw std::invalid_argument("bias values and bounds cannot be empty");
  }
  const auto size =
      std::max({bias.size(), std_bias.size(), lower.size(), upper.size()});
  bias_ = expand(std::move(bias), size);
  std_bias_ = expand(std::move(std_bias), size);
  lower_ = expand(std::move(lower), size);
  upper_ = expand(std::move(upper), size);
  estimated_std_bias_.assign(size, 0.0);
  drift_rate_.assign(size, 0.0);
  scale_factor_error_.assign(size, 0.0);
  set_bounds(lower_, upper_);
}

void Bias::set_bias(Vector value) {
  bias_ = expand(std::move(value), bias_.size());
}
void Bias::set_std_bias(Vector value) {
  std_bias_ = expand(std::move(value), bias_.size());
}
void Bias::set_estimated_std_bias(Vector value) {
  estimated_std_bias_ = expand(std::move(value), bias_.size());
}
void Bias::set_drift_rate(Vector value) {
  for (double rate : value) {
    if (!std::isfinite(rate)) {
      throw std::invalid_argument("drift_rate must be finite");
    }
  }
  drift_rate_ = expand(std::move(value), bias_.size());
}
void Bias::set_scale_factor_error(Vector value) {
  for (double fraction : value) {
    if (!std::isfinite(fraction) || !(fraction > -1.0)) {
      throw std::invalid_argument(
          "scale_factor_error must be finite and greater than -1");
    }
  }
  scale_factor_error_ = expand(std::move(value), bias_.size());
}
void Bias::set_bounds(Vector lower, Vector upper) {
  lower = expand(std::move(lower), bias_.size());
  upper = expand(std::move(upper), bias_.size());
  for (std::size_t i = 0; i < bias_.size(); ++i) {
    if (lower[i] > upper[i]) {
      throw std::invalid_argument("lower bound must not exceed upper bound");
    }
  }
  lower_ = std::move(lower);
  upper_ = std::move(upper);
}

Bias::operator bool() const noexcept {
  for (std::size_t i = 0; i < bias_.size(); ++i) {
    if (bias_[i] != 0.0 || std_bias_[i] != 0.0 || drift_rate_[i] != 0.0 ||
        scale_factor_error_[i] != 0.0) {
      return true;
    }
  }
  return false;
}

bool Bias::varies() const noexcept {
  for (std::size_t i = 0; i < bias_.size(); ++i) {
    if (std_bias_[i] != 0.0 || drift_rate_[i] != 0.0) {
      return true;
    }
  }
  return false;
}

Bias Bias::copy() const {
  Bias result = *this;
  return result;
}

Bias Bias::broadcast_to(std::size_t length, const char *owner) const {
  if (bias_.size() == length) {
    return copy();
  }
  if (bias_.size() != 1) {
    throw std::invalid_argument(std::string(owner) + " bias model has " +
                                std::to_string(bias_.size()) +
                                " entries for a " + std::to_string(length) +
                                "-output sensor");
  }
  Bias result(Vector(length, bias_[0]), Vector(length, std_bias_[0]),
              Vector(length, lower_[0]), Vector(length, upper_[0]));
  result.set_drift_rate({drift_rate_[0]});
  result.set_scale_factor_error({scale_factor_error_[0]});
  return result;
}

Matrix Bias::process_psd() const {
  Matrix result(bias_.size(), Vector(bias_.size(), 0.0));
  for (std::size_t i = 0; i < bias_.size(); ++i) {
    result[i][i] = std_bias_[i] * std_bias_[i];
  }
  return result;
}

Matrix Bias::process_covariance(double dt) const {
  if (!std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("dt must be finite and non-negative");
  }
  auto result = process_psd();
  for (auto &row : result) {
    for (auto &value : row) {
      value *= dt;
    }
  }
  return result;
}

void Bias::update(double j2000, double elapsed_seconds, const Vector &draw) {
  if (!std::isfinite(j2000)) {
    throw std::invalid_argument("time must be finite");
  }
  if (!std::isfinite(elapsed_seconds) || elapsed_seconds < 0.0) {
    throw std::invalid_argument("elapsed time must be finite and non-negative");
  }
  if (draw.size() != bias_.size()) {
    throw std::invalid_argument("random draw length must match bias length");
  }
  if (std::isfinite(last_bias_time_) && j2000 <= last_bias_time_) {
    return;
  }
  if (!std::isfinite(last_bias_time_)) {
    last_bias_time_ = j2000;
    return;
  }
  advance(elapsed_seconds, draw);
  last_bias_time_ = j2000;
  ++random_tick_;
}

void Bias::advance(double elapsed_seconds, const Vector &draw) {
  if (!(elapsed_seconds > 0.0)) {
    return;
  }
  bias_ = advance_bias(bias_, drift_rate_, std_bias_, lower_, upper_,
                       elapsed_seconds, draw);
}

void Bias::advance(double elapsed_seconds, std::uint64_t seed,
                   std::uint32_t stream) {
  if (!(elapsed_seconds > 0.0)) {
    return;
  }
  advance(elapsed_seconds,
          omni::helpers::random::standard_normals(
              seed, random_tick_++, stream,
              static_cast<std::uint32_t>(bias_.size())));
}

Vector Bias::apply(const Vector &value) const {
  if (value.size() != bias_.size()) {
    throw std::invalid_argument("value and bias must have matching shapes");
  }
  Vector result(value.size());
  for (std::size_t i = 0; i < value.size(); ++i) {
    result[i] = scale_factor_error_[i] != 0.0
                    ? value[i] + (bias_[i] + scale_factor_error_[i] * value[i])
                    : value[i] + bias_[i];
  }
  return result;
}
} // namespace omni::bias
