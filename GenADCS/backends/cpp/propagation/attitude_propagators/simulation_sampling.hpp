#pragma once
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_batched_ukf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_determination.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_ekf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_srukf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_ukf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_mekf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_srukf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_ukf.hpp"
#include "../coupled_propagators/sensor_sampling.hpp"

namespace omni::propagation {
// A fine Sun or Earth sensor reading is expected when the estimate puts the
// target inside the field of view by this many predicted standard deviations.
inline constexpr double EXPECTED_READING_MARGIN_SIGMA = 3.0;
// Owned by one simulation. No Python objects or callbacks enter this runtime.
/// Per-simulation sensor sampler and attitude estimator runner.
class SimulationSampler {
public:
  SimulationSampler(
      Runtime &runtime, std::vector<omni::hardware::Sensor> sensors,
      const omni::hardware::estimator::AttitudeEstimator *estimator,
      double epoch, std::uint64_t seed, std::set<std::string> fields);
  void allocate(Eigen::Index rows);
  void sample(const Vector &state, double time, std::uint64_t tick);
  void record(Eigen::Index row);
  void set_sensor_enabled(const std::vector<bool> &enabled);
  const Eigen::VectorXd &readings() const { return readings_; }
  bool has_estimator() const { return estimator_ != nullptr; }
  const omni::hardware::estimator::State &estimate() const { return estimate_; }
  void switch_estimator(const omni::hardware::estimator::AttitudeEstimator *estimator,
                        bool reset = false);
  // Throws std::invalid_argument when ``estimator`` cannot run on this
  // sampler's sensors (AttitudeQUEST weights need one entry per sensor).
  void validate_estimator(
      const omni::hardware::estimator::AttitudeEstimator *estimator) const;
  SampleRows output;

private:
  Runtime &runtime_;
  double epoch_;
  SensorSampler sensors_;
  const omni::hardware::estimator::AttitudeEstimator *estimator_;
  bool ekf_ = false;
  const omni::hardware::estimator::AttitudeSequentialUKF *ukf_ = nullptr;
  const omni::hardware::estimator::AttitudeBatchedUKF *batched_ukf_ = nullptr;
  const omni::hardware::estimator::AttitudeSequentialSRUKF *srukf_ = nullptr;
  const omni::hardware::estimator::AugmentedAttitudeMEKF *aug_mekf_ = nullptr;
  const omni::hardware::estimator::AugmentedAttitudeUKF *aug_ukf_ = nullptr;
  const omni::hardware::estimator::AugmentedAttitudeSRUKF *aug_srukf_ = nullptr;
  const omni::hardware::estimator::AttitudeQUEST *quest_ = nullptr;
  const omni::hardware::estimator::AttitudeTRIAD *triad_ = nullptr;
  omni::hardware::estimator::State estimate_;
  omni::hardware::estimator::AugmentedConfig aug_config_;
  omni::hardware::estimator::AugmentedState aug_estimate_;
  double previous_time_ = 0.0;
  std::vector<omni::hardware::estimator::Sensor> devices_;
  struct Reading {
    std::string field;
    int offset;
    int width;
  };
  std::vector<Reading> reading_layout_;
  Eigen::VectorXd readings_;
  SampleRows scratch_;
  std::size_t sensor_count_ = 0;
  // Whether an estimator state has been loaded; it survives switches to
  // modes without an estimator.
  bool loaded_ = false;
  // Consecutive ticks on which each fine Sun or Earth sensor gave no reading
  // although the estimate, after that tick's update, expected one; empty when
  // not recorded. The estimate itself is not changed.
  std::vector<double> expected_missing_;
  void count_missing_expected_readings(const Eigen::Vector3d &pos,
                                       const Eigen::Vector3d &sun);
};
} // namespace omni::propagation
