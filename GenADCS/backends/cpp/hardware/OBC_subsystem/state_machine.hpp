#ifndef ADCS_OMNI_HARDWARE_OBC_SUBSYSTEM_STATE_MACHINE_HPP
#define ADCS_OMNI_HARDWARE_OBC_SUBSYSTEM_STATE_MACHINE_HPP

#include "hardware/ADCS_subsystem/goals/goal.hpp"

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace omni::hardware::obc {

using ADCSBinding = std::variant<
    std::string,
    std::shared_ptr<omni::hardware::goals::Goal>,
    std::pair<std::string, std::shared_ptr<omni::hardware::goals::Goal>>>;

using HardwareMaskSpec = std::map<std::string, bool>;

class Trigger {
public:
  virtual ~Trigger() = default;
};

class Telecommand final : public Trigger {
public:
  explicit Telecommand(
      std::string command,
      std::shared_ptr<omni::hardware::goals::Goal> goal = nullptr,
      std::optional<HardwareMaskSpec> sensors = std::nullopt,
      std::optional<HardwareMaskSpec> actuators = std::nullopt);

  const std::string &command() const { return command_; }
  const std::shared_ptr<omni::hardware::goals::Goal> &goal() const {
    return goal_;
  }
  const std::optional<HardwareMaskSpec> &sensors() const { return sensors_; }
  const std::optional<HardwareMaskSpec> &actuators() const {
    return actuators_;
  }

private:
  std::string command_;
  std::shared_ptr<omni::hardware::goals::Goal> goal_;
  std::optional<HardwareMaskSpec> sensors_;
  std::optional<HardwareMaskSpec> actuators_;
};

/// Latitude and longitude are in degrees. alt_km is height above the WGS84 ellipsoid in km.
class InFOV final : public Trigger {
public:
  InFOV(double lat, double lon, double alt_km = 0.0,
        double max_off_nadir_deg = 45.0, bool negate = false,
        std::shared_ptr<omni::hardware::goals::Goal> goal = nullptr);

  InFOV inverted() const;

  double lat() const { return lat_; }
  double lon() const { return lon_; }
  double alt_km() const { return alt_km_; }
  double max_off_nadir_deg() const { return max_off_nadir_deg_; }
  bool negate() const { return negate_; }
  const std::shared_ptr<omni::hardware::goals::Goal> &goal() const {
    return goal_;
  }

private:
  double lat_;
  double lon_;
  double alt_km_;
  double max_off_nadir_deg_;
  bool negate_;
  std::shared_ptr<omni::hardware::goals::Goal> goal_;
};

class Completion final : public Trigger {};

class After final : public Trigger {
public:
  explicit After(double duration);
  double duration() const { return duration_; }

private:
  double duration_;
};

class FDIRTriggered final : public Trigger {
public:
  explicit FDIRTriggered(std::optional<std::string> monitor = std::nullopt)
      : monitor_(std::move(monitor)) {}
  const std::optional<std::string> &monitor() const { return monitor_; }

private:
  std::optional<std::string> monitor_;
};

class And final : public Trigger {
public:
  explicit And(std::vector<std::shared_ptr<Trigger>> triggers);
  const std::vector<std::shared_ptr<Trigger>> &triggers() const {
    return triggers_;
  }

private:
  std::vector<std::shared_ptr<Trigger>> triggers_;
};

class Or final : public Trigger {
public:
  explicit Or(std::vector<std::shared_ptr<Trigger>> triggers);
  const std::vector<std::shared_ptr<Trigger>> &triggers() const {
    return triggers_;
  }

private:
  std::vector<std::shared_ptr<Trigger>> triggers_;
};

class Not final : public Trigger {
public:
  explicit Not(std::shared_ptr<Trigger> trigger);
  const std::shared_ptr<Trigger> &trigger() const { return trigger_; }

private:
  std::shared_ptr<Trigger> trigger_;
};

class Unavailable final : public Trigger {
public:
  explicit Unavailable(std::shared_ptr<Trigger> trigger);
  const std::shared_ptr<Trigger> &trigger() const { return trigger_; }

private:
  std::shared_ptr<Trigger> trigger_;
};

class ThresholdTrigger : public Trigger {
public:
  explicit ThresholdTrigger(double threshold, const char *name);
  double threshold() const { return threshold_; }

private:
  double threshold_;
};

class RateBelow final : public ThresholdTrigger {
public:
  explicit RateBelow(double threshold) : ThresholdTrigger(threshold, "RateBelow") {}
};

class RateAbove final : public ThresholdTrigger {
public:
  explicit RateAbove(double threshold) : ThresholdTrigger(threshold, "RateAbove") {}
};

class ACEBelow final : public ThresholdTrigger {
public:
  explicit ACEBelow(double threshold) : ThresholdTrigger(threshold, "ACEBelow") {}
};

class ACEAbove final : public ThresholdTrigger {
public:
  explicit ACEAbove(double threshold) : ThresholdTrigger(threshold, "ACEAbove") {}
};

class WheelAbove final : public ThresholdTrigger {
public:
  explicit WheelAbove(double threshold) : ThresholdTrigger(threshold, "WheelAbove") {}
};

class WheelBelow final : public ThresholdTrigger {
public:
  explicit WheelBelow(double threshold) : ThresholdTrigger(threshold, "WheelBelow") {}
};

class CovarianceAbove final : public ThresholdTrigger {
public:
  explicit CovarianceAbove(double threshold)
      : ThresholdTrigger(threshold, "CovarianceAbove") {}
};

class CovarianceBelow final : public ThresholdTrigger {
public:
  explicit CovarianceBelow(double threshold)
      : ThresholdTrigger(threshold, "CovarianceBelow") {}
};

class InEclipse final : public Trigger {
public:
  explicit InEclipse(bool negate = false) : negate_(negate) {}
  bool negate() const { return negate_; }
  InEclipse inverted() const { return InEclipse(!negate_); }

private:
  bool negate_;
};

class HoldFor final : public Trigger {
public:
  HoldFor(std::shared_ptr<Trigger> trigger, double duration);
  const std::shared_ptr<Trigger> &trigger() const { return trigger_; }
  double duration() const { return duration_; }

private:
  std::shared_ptr<Trigger> trigger_;
  double duration_;
};

class MissionTimeAfter final : public Trigger {
public:
  explicit MissionTimeAfter(double time_s);
  double time_s() const { return time_s_; }

private:
  double time_s_;
};

/// Latitude and longitude are in degrees. alt_km is height above the WGS84 ellipsoid in km.
class GroundStationElevationAbove final : public Trigger {
public:
  GroundStationElevationAbove(double lat, double lon, double alt_km = 0.0,
                              double min_el_deg = 5.0, bool negate = false);

  GroundStationElevationAbove inverted() const;

  double lat() const { return lat_; }
  double lon() const { return lon_; }
  double alt_km() const { return alt_km_; }
  double min_el_deg() const { return min_el_deg_; }
  bool negate() const { return negate_; }

private:
  double lat_;
  double lon_;
  double alt_km_;
  double min_el_deg_;
  bool negate_;
};

class SunAngleBelow final : public Trigger {
public:
  SunAngleBelow(std::array<double, 3> boresight, double max_deg);
  const std::array<double, 3> &boresight() const { return boresight_; }
  double max_deg() const { return max_deg_; }

private:
  std::array<double, 3> boresight_;
  double max_deg_;
};

class SunAngleAbove final : public Trigger {
public:
  SunAngleAbove(std::array<double, 3> boresight, double min_deg);
  const std::array<double, 3> &boresight() const { return boresight_; }
  double min_deg() const { return min_deg_; }

private:
  std::array<double, 3> boresight_;
  double min_deg_;
};

class AltitudeBelow final : public ThresholdTrigger {
public:
  explicit AltitudeBelow(double alt_m)
      : ThresholdTrigger(alt_m, "AltitudeBelow") {}
  double alt_m() const { return threshold(); }
};

class AltitudeAbove final : public ThresholdTrigger {
public:
  explicit AltitudeAbove(double alt_m)
      : ThresholdTrigger(alt_m, "AltitudeAbove") {}
  double alt_m() const { return threshold(); }
};

class WheelSaturationBelow final : public ThresholdTrigger {
public:
  explicit WheelSaturationBelow(double fraction)
      : ThresholdTrigger(fraction, "WheelSaturationBelow") {}
  double fraction() const { return threshold(); }
};

class WheelSaturationAbove final : public ThresholdTrigger {
public:
  explicit WheelSaturationAbove(double fraction)
      : ThresholdTrigger(fraction, "WheelSaturationAbove") {}
  double fraction() const { return threshold(); }
};

class RateErrorBelow final : public ThresholdTrigger {
public:
  explicit RateErrorBelow(double threshold)
      : ThresholdTrigger(threshold, "RateErrorBelow") {}
};

class RateErrorAbove final : public ThresholdTrigger {
public:
  explicit RateErrorAbove(double threshold)
      : ThresholdTrigger(threshold, "RateErrorAbove") {}
};

class EstimatorValid final : public Trigger {
public:
  explicit EstimatorValid(bool negate = false) : negate_(negate) {}
  bool negate() const { return negate_; }
  EstimatorValid inverted() const { return EstimatorValid(!negate_); }

private:
  bool negate_;
};

class EstimatorFailed final : public Trigger {
public:
  explicit EstimatorFailed(bool negate = false) : negate_(negate) {}
  bool negate() const { return negate_; }
  EstimatorFailed inverted() const { return EstimatorFailed(!negate_); }

private:
  bool negate_;
};

struct ModeBindings {
  std::optional<ADCSBinding> adcs;
  std::optional<HardwareMaskSpec> sensors;
  std::optional<HardwareMaskSpec> actuators;
};

struct Mode {
  Mode(std::string name, std::vector<Mode> submodes = {},
       std::optional<std::string> initial_submode = std::nullopt,
       std::optional<double> duration = std::nullopt,
       std::optional<std::string> auto_target = std::nullopt,
       ModeBindings bindings = {});

  std::string name;
  std::vector<Mode> submodes;
  std::optional<std::string> initial_submode;
  std::optional<double> duration;
  std::optional<std::string> auto_target;
  ModeBindings bindings;
};

struct Transition {
  Transition(std::string source, std::string target,
             std::shared_ptr<Trigger> trigger, int priority = 0);

  std::string source;
  std::string target;
  std::shared_ptr<Trigger> trigger;
  int priority;
};

using TimelineEntry =
    std::tuple<double, std::string, std::shared_ptr<omni::hardware::goals::Goal>>;

struct StateMachine {
  StateMachine(std::string initial, std::vector<Mode> modes,
               std::vector<Transition> transitions = {},
               std::vector<TimelineEntry> timeline = {});

  std::string initial;
  std::vector<Mode> modes;
  std::vector<Transition> transitions;
  std::vector<TimelineEntry> timeline;
};

} // namespace omni::hardware::obc

#endif
