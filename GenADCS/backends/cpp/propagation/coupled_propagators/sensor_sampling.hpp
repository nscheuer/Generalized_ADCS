#pragma once
#include "../../hardware/ADCS_subsystem/adcs_subsystem.hpp"
#include "_coupled_dynamics.hpp"
#include <array>
#include <map>
#include <string>
namespace omni::propagation {
using SampleRows = std::map<std::string, Eigen::MatrixXd>;
// Prepared once; sensor state and random streams persist between ticks.
class SensorSampler {
public:
  SensorSampler(Runtime &runtime, std::vector<omni::hardware::Sensor> devices,
                double epoch, std::uint64_t seed);
  SampleRows allocate(Eigen::Index rows) const;
  void sample(const Vector &state, double time, std::uint64_t tick,
              SampleRows &output, Eigen::Index row);
  void set_enabled(const std::vector<bool> &enabled);
  void set_ignore_thruster_force(bool ignore) { ignore_thruster_force = ignore; }

private:
  bool ignore_thruster_force = false;
  Runtime &r;
  std::vector<omni::hardware::Sensor> sensors;
  double epoch;
  std::uint64_t seed;
  std::array<int, omni::hardware::layout::sensor_names.size()> counts{};
  std::vector<int> offsets;
  bool need_sun;
  bool need_moon = false;
  bool sampled = false;
  double previous_time = 0.0;
};
SampleRows sample_sensors(const Vector &times, const Eigen::MatrixXd &states,
                          double epoch, double interval, Runtime &r,
                          std::vector<omni::hardware::Sensor> sensors,
                          std::uint64_t seed);
}
