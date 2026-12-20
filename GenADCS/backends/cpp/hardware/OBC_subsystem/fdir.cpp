#include "fdir.hpp"

#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace omni::hardware::obc {

AngularRateMonitor::AngularRateMonitor(double max_rate, std::string name,
                                       std::optional<std::string> target_mode)
    : max_rate_(max_rate), name_(std::move(name)),
      target_mode_(std::move(target_mode)) {
  if (!std::isfinite(max_rate_) || max_rate_ <= 0.0) {
    throw std::invalid_argument("max_rate must be finite and positive rad/s");
  }
  if (name_.empty()) {
    throw std::invalid_argument("monitor name must be nonempty");
  }
}

WheelSaturationMonitor::WheelSaturationMonitor(
    double max_fraction, std::string name,
    std::optional<std::string> target_mode)
    : max_fraction_(max_fraction), name_(std::move(name)),
      target_mode_(std::move(target_mode)) {
  if (!std::isfinite(max_fraction_) || max_fraction_ <= 0.0) {
    throw std::invalid_argument("max_fraction must be finite and positive");
  }
  if (name_.empty()) {
    throw std::invalid_argument("monitor name must be nonempty");
  }
}

ACEMonitor::ACEMonitor(double max_ace, std::string name,
                       std::optional<std::string> target_mode, double duration,
                       std::optional<std::vector<std::string>> modes)
    : max_ace_(max_ace), name_(std::move(name)),
      target_mode_(std::move(target_mode)), duration_(duration),
      modes_(std::move(modes)) {
  if (!std::isfinite(max_ace_) || max_ace_ <= 0.0) {
    throw std::invalid_argument("max_ace must be finite and positive rad");
  }
  if (name_.empty()) {
    throw std::invalid_argument("monitor name must be nonempty");
  }
  if (!std::isfinite(duration_) || duration_ < 0.0) {
    throw std::invalid_argument("duration must be finite and nonnegative seconds");
  }
  if (modes_.has_value()) {
    if (modes_->empty()) {
      throw std::invalid_argument("modes must be a nonempty list of mode names");
    }
    for (const auto &m : *modes_) {
      if (m.empty()) {
        throw std::invalid_argument("modes must be a nonempty list of mode names");
      }
    }
  }
}

CovarianceMonitor::CovarianceMonitor(double max_trace, std::string name,
                                     std::optional<std::string> target_mode)
    : max_trace_(max_trace), name_(std::move(name)),
      target_mode_(std::move(target_mode)) {
  if (!std::isfinite(max_trace_) || max_trace_ <= 0.0) {
    throw std::invalid_argument("max_trace must be finite and positive");
  }
  if (name_.empty()) {
    throw std::invalid_argument("monitor name must be nonempty");
  }
}

FDIR::FDIR(std::vector<std::shared_ptr<FDIRMonitor>> monitors, std::string safe_mode,
           bool inhibit_adcs_timeline)
    : monitors_(std::move(monitors)), safe_mode_(std::move(safe_mode)),
      inhibit_adcs_timeline_(inhibit_adcs_timeline) {
  if (safe_mode_.empty()) {
    throw std::invalid_argument("safe_mode must be a nonempty mode name");
  }
  std::set<std::string> seen;
  for (const auto &mon : monitors_) {
    if (!mon) {
      throw std::invalid_argument("FDIR monitor must not be null");
    }
    if (!seen.insert(mon->name()).second) {
      throw std::invalid_argument("duplicate FDIR monitor name: " +
                                  mon->name());
    }
  }
}

} // namespace omni::hardware::obc
