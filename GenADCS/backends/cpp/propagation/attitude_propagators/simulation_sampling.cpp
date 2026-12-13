#include "simulation_sampling.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/direction_correction.hpp"
#include "../../hardware/ADCS_subsystem/sensors/kernels.hpp"
#include "../../helpers/math/time/conversions.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace omni::propagation {
namespace est = omni::hardware::estimator;
SimulationSampler::SimulationSampler(
    Runtime &runtime, std::vector<omni::hardware::Sensor> sensors,
    const est::AttitudeEstimator *estimator, double epoch, std::uint64_t seed,
    std::set<std::string> fields)
    : runtime_(runtime), epoch_(epoch), sensors_(runtime, sensors, epoch, seed),
      estimator_(estimator), scratch_(sensors_.allocate(1)),
      sensor_count_(sensors.size()) {
  if (estimator_) {
    switch_estimator(estimator_, true);
    fields.insert(estimator_->record.begin(), estimator_->record.end());
  }
  std::map<std::string, int> offsets;
  int total = 0;
  for (std::size_t sensor_idx = 0; sensor_idx < sensors.size(); ++sensor_idx) {
    const auto &sensor = sensors[sensor_idx];
    std::visit(
        [&](const auto &device) {
          using T = std::decay_t<decltype(device)>;
          est::Sensor entry;
          std::string field;
          int width = 0;
          if constexpr (std::is_same_v<T, omni::hardware::sensors::Gyroscope>) {
            entry.code = 0;
            field = "gyroscope_reading";
            width = 3;
          } else if constexpr (std::is_same_v<
                                   T, omni::hardware::sensors::Magnetometer>) {
            entry.code = 1;
            field = "magnetometer_reading";
            width = 3;
            entry.saturation = device.saturation_value;
          } else if constexpr (std::is_same_v<T, omni::hardware::sensors::
                                                     AutonomousStarTracker>) {
            entry.code = 2;
            field = "autonomous_star_tracker_reading";
            width = 4;
          } else if constexpr (std::is_same_v<
                                   T,
                                   omni::hardware::sensors::CoarseSunSensor>) {
            entry.code = 3;
            field = "coarse_sun_sensor_reading";
            width = 1;
            for (int i = 0; i < 3; ++i)
              entry.normal[i] = device.normal[i];
            entry.sensitivity = device.sensitivity;
            entry.saturation = device.saturation_value;
            entry.noise_std = device.noise_std;
          } else if constexpr (std::is_same_v<
                                   T, omni::hardware::sensors::FineSunSensor>) {
            entry.code = 4;
            field = "fine_sun_sensor_reading";
            width = 2;
            entry.fov = {device.fov_half_angles[0], device.fov_half_angles[1]};
          } else if constexpr (std::is_same_v<
                                   T,
                                   omni::hardware::sensors::FineEarthSensor>) {
            entry.code = 5;
            field = "fine_earth_sensor_reading";
            width = 2;
            entry.fov = {device.fov_half_angles[0], device.fov_half_angles[1]};
          }
          if constexpr (std::is_same_v<T, omni::hardware::sensors::GNSS> ||
                        std::is_same_v<T,
                                       omni::hardware::sensors::Accelerometer>)
            return;
          else {
            entry.offset = total;
            entry.sensor_index = static_cast<int>(sensor_idx);
            entry.enabled = device.enabled;
            entry.estimate_bias = device.estimate_bias;
            for (int i = 0; i < 4; ++i) {
              entry.orientation[i] = device.orientation[i];
              entry.misalignment[i] = device.misalignment[i];
            }
            if constexpr (!std::is_same_v<
                              T, omni::hardware::sensors::CoarseSunSensor>) {
              for (int i = 0; i < (entry.code == 2 ? 3 : width); ++i) {
                if (entry.code != 2)
                  entry.bias[i] = device.bias[i];
                for (int j = 0; j < (entry.code == 2 ? 3 : width); ++j)
                  entry.noise_cholesky(i, j) = device.noise_cholesky[i][j];
              }
            } else {
              entry.bias[0] = device.bias;
            }
            devices_.push_back(entry);
            reading_layout_.push_back({field, offsets[field], width});
            offsets[field] += width;
            total += width;
          }
        },
        sensor);
  }
  readings_.resize(total);
  const bool has_est_fields =
      fields.count("estimated_attitude") || fields.count("estimated_rate") ||
      fields.count("estimated_covariance") ||
      fields.count("estimated_attitude_covariance") ||
      fields.count("estimated_rate_covariance");
  if (estimator_ || has_est_fields) {
    const bool is_augmented =
        (aug_mekf_ != nullptr || aug_ukf_ != nullptr || aug_srukf_ != nullptr);
    if (is_augmented) {
      aug_config_ =
          aug_mekf_
              ? aug_mekf_->build_augmented_config(devices_, runtime_.inertia)
          : aug_ukf_
              ? aug_ukf_->build_augmented_config(devices_, runtime_.inertia)
              : aug_srukf_->build_augmented_config(devices_, runtime_.inertia);
      aug_estimate_ = {estimate_.quaternion, estimate_.rate,
                       aug_config_.aug_state, estimate_.covariance};
      if (aug_config_.aug_meta[3] == 1 && runtime_.magnetic_kind != 0 &&
          !runtime_.igrf && !runtime_.chaos && !runtime_.wmm) {
        if (runtime_.magnetic_kind == 1) {
          runtime_.igrf = std::make_unique<omni::environment::IGRF14>();
        } else if (runtime_.magnetic_kind == 2) {
          runtime_.chaos = std::make_unique<omni::environment::CHAOS8>(
              runtime_.magnetic_include_static);
        } else if (runtime_.magnetic_kind == 3) {
          runtime_.wmm = std::make_unique<omni::environment::WMM>();
        }
      }
    }
    std::set<std::string> est_fields;
    for (const auto &f : fields) {
      if (f != "obc_mode" && f != "adcs_mode" && f != "adcs_goal" &&
          f != "goal_attitude" && f != "goal_rate" &&
          f != "feedforward_torque" && f != "feedforward_attitude" &&
          f != "feedforward_rate" && f != "reference_torque" &&
          f != "commanded_wheel_torque" && f != "commanded_magnetic_dipole" &&
          f != "expected_reading_missing") {
        est_fields.insert(f);
      }
    }
    auto diagnostics =
        is_augmented
            ? est::AugmentedAttitudeMEKF::allocate_samples(
                  1, est_fields, aug_config_.aug_meta[0],
                  aug_estimate_.covariance.size())
        : ekf_ ? est::AttitudeEKF::allocate_samples(1, est_fields)
        : ukf_ ? est::AttitudeSequentialUKF::allocate_samples(1, est_fields)
        : batched_ukf_
            ? est::AttitudeBatchedUKF::allocate_samples(1, est_fields)
        : srukf_
            ? est::AttitudeSequentialSRUKF::allocate_samples(1, est_fields)
            : est::AttitudeMEKF::allocate_samples(1, est_fields);
    scratch_.insert(diagnostics.begin(), diagnostics.end());
    if (fields.count("expected_reading_missing")) {
      for (const auto &device : devices_) {
        if (device.code == 4 || device.code == 5)
          expected_missing_.push_back(0.0);
      }
      scratch_["expected_reading_missing"] = Eigen::MatrixXd::Constant(
          1, static_cast<Eigen::Index>(expected_missing_.size()),
          std::numeric_limits<double>::quiet_NaN());
    }
  }
}
void SimulationSampler::count_missing_expected_readings(
    const Eigen::Vector3d &pos, const Eigen::Vector3d &sun) {
  namespace kernels = omni::hardware::sensors::kernels;
  const Eigen::Vector4d &q = estimate_.quaternion;
  Eigen::Matrix3d covariance;
  if (ekf_) {
    // The EKF carries a quaternion covariance; map it to the rotation error.
    const Eigen::Vector3d v = q.tail<3>();
    Eigen::Matrix3d cross;
    cross << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
    Eigen::Matrix<double, 3, 4> jacobian;
    jacobian.col(0) = -2.0 * v;
    jacobian.rightCols<3>() =
        2.0 * (q[0] * Eigen::Matrix3d::Identity() + cross);
    covariance = jacobian * estimate_.covariance.topLeftCorner<4, 4>() *
                 jacobian.transpose();
  } else {
    covariance = estimate_.covariance.topLeftCorner<3, 3>();
  }
  kernels::M attitude_covariance;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      attitude_covariance[i][j] = covariance(i, j);
  bool sunlit = false;
  bool sun_checked = false;
  Eigen::MatrixXd &row = scratch_.at("expected_reading_missing");
  Eigen::Index column = 0;
  for (const auto &device : devices_) {
    if (device.code != 4 && device.code != 5)
      continue;
    if (device.code == 4 && !sun_checked) {
      sun_checked = true;
      sunlit = runtime_.ephemeris &&
               std::get<0>(omni::environment::eclipse_state(
                   pos, sun + pos, runtime_.radius, 696340000.)) > 0;
    }
    const Eigen::Vector3d direction = device.code == 4 ? sun : -pos;
    const bool expected = kernels::fine_direction_expected(
        {direction[0], direction[1], direction[2]}, {q[0], q[1], q[2], q[3]},
        {device.orientation[0], device.orientation[1], device.orientation[2],
         device.orientation[3]},
        {device.misalignment[0], device.misalignment[1],
         device.misalignment[2], device.misalignment[3]},
        {device.fov[0], device.fov[1]}, attitude_covariance,
        EXPECTED_READING_MARGIN_SIGMA, device.enabled,
        device.code == 5 || sunlit);
    const bool arrived = readings_.segment<2>(device.offset).allFinite();
    double &count = expected_missing_[static_cast<std::size_t>(column)];
    count = expected && !arrived ? count + 1.0 : 0.0;
    row(0, column) = count;
    ++column;
  }
}
void SimulationSampler::allocate(Eigen::Index rows) {
  for (const auto &[name, values] : scratch_)
    output[name] = Eigen::MatrixXd::Constant(
        rows, values.cols(), std::numeric_limits<double>::quiet_NaN());
}
void SimulationSampler::sample(const Vector &state, double time,
                               std::uint64_t tick) {
  for (auto &[name, values] : scratch_)
    values.setConstant(std::numeric_limits<double>::quiet_NaN());
  sensors_.sample(state, time, tick, scratch_, 0);
  Eigen::Index offset = 0;
  for (const auto &reading : reading_layout_) {
    readings_.segment(offset, reading.width) =
        scratch_.at(reading.field)
            .row(0)
            .segment(reading.offset, reading.width)
            .transpose();
    offset += reading.width;
  }
  if (!estimator_) {
    // A mode without an estimator still advances the clock, so the next
    // estimator predicts over one sensor interval, as in Python.
    previous_time_ = time;
    return;
  }
  const Eigen::Vector3d pos = state.segment<3>(7);
  const double jd = epoch_ + time / 86400.0;
  Eigen::Vector3d field = Eigen::Vector3d::Constant(
                      std::numeric_limits<double>::quiet_NaN()),
                  sun = Eigen::Vector3d::Zero();
  if (runtime_.igrf)
    field = runtime_.igrf->field_inertial_tesla(pos, jd);
  else if (runtime_.chaos)
    field = runtime_.chaos->field_inertial_tesla(pos, jd);
  else if (runtime_.wmm)
    field = runtime_.wmm->field_inertial_tesla(pos, jd);
  if (runtime_.ephemeris)
    sun = 1000.0 * runtime_.ephemeris->position(
                       0, omni::time::utc_jd_to_tdb_jd(jd)) -
          pos;
  // The no-reading update of the sequential UKF and SRUKF uses a silent fine
  // Sun sensor only while the Sun is not eclipsed: the condition under which
  // SensorSampler samples the Sun sensors.
  const bool no_reading_update =
      (ukf_ && ukf_->fine_sensor_no_reading_update) ||
      (srukf_ && srukf_->fine_sensor_no_reading_update);
  bool sun_lit = false;
  if (no_reading_update && runtime_.ephemeris)
    sun_lit = std::get<0>(omni::environment::eclipse_state(
                  pos, sun + pos, runtime_.radius, 696340000.)) > 0;
  for (auto &device : devices_) {
    if (device.code == 1)
      device.reference = field;
    else if (device.code == 3 || device.code == 4)
      device.reference = sun;
    else if (device.code == 5)
      device.reference = -pos;
  }
  try {
    if (aug_mekf_ || aug_ukf_ || aug_srukf_) {
      Eigen::Vector3d applied_torque = Eigen::Vector3d::Zero();
      Eigen::Vector3d wheel_momentum = Eigen::Vector3d::Zero();
      for (Eigen::Index w_i = 0; w_i < runtime_.wheel_commands.size(); ++w_i) {
        applied_torque += runtime_.wheel_axes.row(w_i).transpose() *
                          runtime_.wheel_commands[w_i];
        if (13 + w_i < state.size()) {
          wheel_momentum +=
              runtime_.wheel_axes.row(w_i).transpose() * state[13 + w_i];
        }
      }
      if (runtime_.dipole_commands.size() > 0 && field.allFinite()) {
        Eigen::Vector3d mtq_dipole = Eigen::Vector3d::Zero();
        for (Eigen::Index m_i = 0; m_i < runtime_.dipole_commands.size();
             ++m_i) {
          mtq_dipole += runtime_.mtq_axes.row(m_i).transpose() *
                        runtime_.dipole_commands[m_i];
        }
        const Eigen::Quaterniond q_est(
            estimate_.quaternion[0], estimate_.quaternion[1],
            estimate_.quaternion[2], estimate_.quaternion[3]);
        applied_torque +=
            mtq_dipole.cross(q_est.normalized().toRotationMatrix() * field);
      }
      if (aug_mekf_) {
        est::AugmentedAttitudeMEKF::update_sample(
            aug_estimate_, estimator_->acceleration_psd, aug_config_,
            applied_torque, wheel_momentum, field, time - previous_time_, state,
            readings_, devices_, scratch_, 0);
      } else if (aug_ukf_) {
        est::AugmentedAttitudeUKF::update_sample(
            aug_estimate_, estimator_->acceleration_psd, aug_config_,
            applied_torque, wheel_momentum, field, time - previous_time_, state,
            readings_, devices_, scratch_, 0, aug_ukf_->alpha, aug_ukf_->beta,
            aug_ukf_->kappa);
      } else {
        est::AugmentedAttitudeSRUKF::update_sample(
            aug_estimate_, estimator_->acceleration_psd, aug_config_,
            applied_torque, wheel_momentum, field, time - previous_time_, state,
            readings_, devices_, scratch_, 0, aug_srukf_->alpha,
            aug_srukf_->beta, aug_srukf_->kappa);
      }
      estimate_.quaternion = aug_estimate_.quaternion;
      estimate_.rate = aug_estimate_.rate;
      estimate_.covariance = aug_estimate_.covariance;
    } else if (ekf_)
      est::AttitudeEKF::update_sample(estimate_, estimator_->acceleration_psd,
                                      time - previous_time_, state, readings_,
                                      devices_, scratch_, 0);
    else if (ukf_)
      est::AttitudeSequentialUKF::update_sample(
          estimate_, estimator_->acceleration_psd, time - previous_time_, state,
          readings_, devices_, scratch_, 0, ukf_->alpha, ukf_->beta,
          ukf_->kappa, ukf_->fine_sensor_underweighting, no_reading_update,
          sun_lit);
    else if (batched_ukf_)
      est::AttitudeBatchedUKF::update_sample(
          estimate_, estimator_->acceleration_psd, time - previous_time_, state,
          readings_, devices_, scratch_, 0, batched_ukf_->alpha,
          batched_ukf_->beta, batched_ukf_->kappa);
    else if (srukf_)
      est::AttitudeSequentialSRUKF::update_sample(
          estimate_, estimator_->acceleration_psd, time - previous_time_, state,
          readings_, devices_, scratch_, 0, srukf_->alpha, srukf_->beta,
          srukf_->kappa, srukf_->fine_sensor_underweighting, no_reading_update,
          sun_lit);
    else if (quest_ || triad_) {
      // One weight per ADCS sensor (validated in switch_estimator); empty
      // weights count as 1.0 for every sensor.
      const Eigen::VectorXd det_weights =
          (quest_ && quest_->weights.has_value()) ? *quest_->weights
                                                  : Eigen::VectorXd();
      est::step_determination(quest_ ? 9 : 10, estimate_.quaternion,
                              estimate_.rate, estimate_.covariance, readings_,
                              devices_, field, sun, -pos, det_weights);
      if (auto it = scratch_.find("estimated_attitude"); it != scratch_.end())
        it->second.row(0) = estimate_.quaternion.transpose();
      if (auto it = scratch_.find("estimated_rate"); it != scratch_.end())
        it->second.row(0) = estimate_.rate.transpose();
      if (auto it = scratch_.find("estimated_covariance"); it != scratch_.end())
        it->second.row(0) = Eigen::Map<const Eigen::RowVectorXd>(
            estimate_.covariance.data(), estimate_.covariance.size());
      if (auto it = scratch_.find("estimated_attitude_covariance");
          it != scratch_.end()) {
        const Eigen::Matrix3d p_att = estimate_.covariance.topLeftCorner<3, 3>();
        it->second.row(0) = Eigen::Map<const Eigen::RowVectorXd>(p_att.data(), 9);
      }
      if (auto it = scratch_.find("estimated_rate_covariance");
          it != scratch_.end()) {
        const Eigen::Matrix3d p_rate = estimate_.covariance.block<3, 3>(3, 3);
        it->second.row(0) =
            Eigen::Map<const Eigen::RowVectorXd>(p_rate.data(), 9);
      }
    } else
      est::AttitudeMEKF::update_sample(estimate_, estimator_->acceleration_psd,
                                       time - previous_time_, state, readings_,
                                       devices_, scratch_, 0);
  } catch (const std::invalid_argument &e) {
    std::cerr << "WARNING: estimator update skipped (" << e.what() << ")\n";
  }
  if (!expected_missing_.empty())
    count_missing_expected_readings(pos, sun);
  previous_time_ = time;
}
void SimulationSampler::record(Eigen::Index row) {
  for (const auto &[name, values] : scratch_)
    output.at(name).row(row) = values.row(0);
}
void SimulationSampler::validate_estimator(
    const est::AttitudeEstimator *candidate) const {
  const auto *quest = dynamic_cast<const est::AttitudeQUEST *>(candidate);
  if (quest && quest->weights.has_value() &&
      static_cast<std::size_t>(quest->weights->size()) != sensor_count_) {
    throw std::invalid_argument(
        "AttitudeQUEST weights in a simulation need one weight per ADCS "
        "sensor (" +
        std::to_string(sensor_count_) + "), got " +
        std::to_string(quest->weights->size()));
  }
}

void SimulationSampler::switch_estimator(const est::AttitudeEstimator *new_estimator,
                                         bool reset) {
  // The first estimator loaded takes its own initial state; later switches
  // keep the live attitude and rate (held through modes without an
  // estimator) unless reset, matching the Python runtime table.
  const bool first_load = !loaded_;
  estimator_ = new_estimator;
  if (!estimator_) {
    ekf_ = false;
    ukf_ = nullptr;
    batched_ukf_ = nullptr;
    srukf_ = nullptr;
    aug_mekf_ = nullptr;
    aug_ukf_ = nullptr;
    aug_srukf_ = nullptr;
    quest_ = nullptr;
    triad_ = nullptr;
    return;
  }
  validate_estimator(estimator_);
  ekf_ = dynamic_cast<const est::AttitudeEKF *>(estimator_) != nullptr;
  ukf_ = dynamic_cast<const est::AttitudeSequentialUKF *>(estimator_);
  batched_ukf_ = dynamic_cast<const est::AttitudeBatchedUKF *>(estimator_);
  srukf_ = dynamic_cast<const est::AttitudeSequentialSRUKF *>(estimator_);
  aug_mekf_ = dynamic_cast<const est::AugmentedAttitudeMEKF *>(estimator_);
  aug_ukf_ = dynamic_cast<const est::AugmentedAttitudeUKF *>(estimator_);
  aug_srukf_ = dynamic_cast<const est::AugmentedAttitudeSRUKF *>(estimator_);
  quest_ = dynamic_cast<const est::AttitudeQUEST *>(estimator_);
  triad_ = dynamic_cast<const est::AttitudeTRIAD *>(estimator_);
  if (!ekf_ && !ukf_ && !batched_ukf_ && !srukf_ && !aug_mekf_ && !aug_ukf_ &&
      !aug_srukf_ && !quest_ && !triad_ &&
      !dynamic_cast<const est::AttitudeMEKF *>(estimator_)) {
    throw std::invalid_argument("unsupported native attitude estimator");
  }
  est::State next_state = estimator_->prepare();
  if (first_load || reset) {
    estimate_ = std::move(next_state);
  } else {
    if (estimate_.covariance.rows() != next_state.covariance.rows() ||
        estimate_.covariance.cols() != next_state.covariance.cols()) {
      throw std::invalid_argument(
          "estimators switched at runtime must all share one covariance size");
    }
    estimate_.covariance = std::move(next_state.covariance);
  }
  loaded_ = true;
}

void SimulationSampler::set_sensor_enabled(const std::vector<bool> &enabled) {
  sensors_.set_enabled(enabled);
  for (auto &device : devices_) {
    if (device.sensor_index >= 0 &&
        static_cast<std::size_t>(device.sensor_index) < enabled.size()) {
      device.enabled = enabled[device.sensor_index];
    }
  }
}
} // namespace omni::propagation
