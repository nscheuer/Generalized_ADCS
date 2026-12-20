#ifndef ADCS_OMNI_HARDWARE_OBC_SUBSYSTEM_FDIR_HPP
#define ADCS_OMNI_HARDWARE_OBC_SUBSYSTEM_FDIR_HPP

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace omni::hardware::obc {

/// Base class for compiled FDIR monitors.
class FDIRMonitor {
public:
  virtual ~FDIRMonitor() = default;
  /// Return the monitor's unique name.
  virtual const std::string &name() const = 0;
};

/// Trigger an FDIR fault when body angular rate magnitude exceeds max_rate (rad/s).
class AngularRateMonitor final : public FDIRMonitor {
public:
  /// Construct an AngularRateMonitor with a maximum rate threshold in rad/s.
  explicit AngularRateMonitor(double max_rate, std::string name = "angular_rate",
                              std::optional<std::string> target_mode = std::nullopt);

  double max_rate() const { return max_rate_; }
  const std::string &name() const override { return name_; }
  const std::optional<std::string> &target_mode() const { return target_mode_; }

private:
  double max_rate_;
  std::string name_;
  std::optional<std::string> target_mode_;
};

/// Trigger an FDIR fault when max reaction-wheel saturation exceeds max_fraction.
class WheelSaturationMonitor final : public FDIRMonitor {
public:
  explicit WheelSaturationMonitor(
      double max_fraction, std::string name = "wheel_saturation",
      std::optional<std::string> target_mode = std::nullopt);

  double max_fraction() const { return max_fraction_; }
  const std::string &name() const override { return name_; }
  const std::optional<std::string> &target_mode() const { return target_mode_; }

private:
  double max_fraction_;
  std::string name_;
  std::optional<std::string> target_mode_;
};

/// Trigger an FDIR fault when Attitude Control Error exceeds max_ace (rad).
///
/// ``duration`` debounces the fault: the error must stay above ``max_ace``
/// continuously for at least ``duration`` seconds before the monitor trips, so a
/// normal slew does not command safe mode. ``modes`` restricts the monitor to the
/// listed OBC modes; empty means every mode.
class ACEMonitor final : public FDIRMonitor {
public:
  explicit ACEMonitor(
      double max_ace, std::string name = "ace",
      std::optional<std::string> target_mode = std::nullopt, double duration = 0.0,
      std::optional<std::vector<std::string>> modes = std::nullopt);

  double max_ace() const { return max_ace_; }
  const std::string &name() const override { return name_; }
  const std::optional<std::string> &target_mode() const { return target_mode_; }
  double duration() const { return duration_; }
  const std::optional<std::vector<std::string>> &modes() const { return modes_; }

private:
  double max_ace_;
  std::string name_;
  std::optional<std::string> target_mode_;
  double duration_;
  std::optional<std::vector<std::string>> modes_;
};

/// Trigger an FDIR fault when estimator covariance trace(P) exceeds max_trace.
class CovarianceMonitor final : public FDIRMonitor {
public:
  explicit CovarianceMonitor(
      double max_trace, std::string name = "covariance",
      std::optional<std::string> target_mode = std::nullopt);

  double max_trace() const { return max_trace_; }
  const std::string &name() const override { return name_; }
  const std::optional<std::string> &target_mode() const { return target_mode_; }

private:
  double max_trace_;
  std::string name_;
  std::optional<std::string> target_mode_;
};

class FDIR {
public:
  explicit FDIR(std::vector<std::shared_ptr<FDIRMonitor>> monitors = {},
                std::string safe_mode = "safe_mode", bool inhibit_adcs_timeline = false);

  const std::vector<std::shared_ptr<FDIRMonitor>> &monitors() const {
    return monitors_;
  }
  const std::string &safe_mode() const { return safe_mode_; }
  bool inhibit_adcs_timeline() const { return inhibit_adcs_timeline_; }

private:
  std::vector<std::shared_ptr<FDIRMonitor>> monitors_;
  std::string safe_mode_;
  bool inhibit_adcs_timeline_;
};

} // namespace omni::hardware::obc

#endif
