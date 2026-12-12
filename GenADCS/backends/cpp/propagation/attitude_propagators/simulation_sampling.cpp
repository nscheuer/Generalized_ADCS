#include "simulation_sampling.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/direction_correction.hpp"
#include "../../hardware/ADCS_subsystem/sensors/kernels.hpp"
#include "../../helpers/math/time/conversions.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace omni::propagation {
namespace est = omni::hardware::estimator;
SimulationSampler::SimulationSampler(
    Runtime &runtime, std::vector<omni::hardware::Sensor> sensors,
    const est::AttitudeEstimator *estimator, double epoch, std::uint64_t seed,
    std::set<std::string> fields, const est::orbit::OrbitEstimator *orbit_estimator,
    bool use_estimated_orbit)
    : runtime_(runtime), epoch_(epoch), sensors_(runtime, sensors, epoch, seed),
      estimator_(estimator), scratch_(sensors_.allocate(1)),
      orbit_estimator_(orbit_estimator),
      use_estimated_orbit_(use_estimated_orbit) {
  if (estimator_) {
  ekf_ = dynamic_cast<const est::AttitudeEKF *>(estimator_) != nullptr;
  ukf_ = dynamic_cast<const est::AttitudeSequentialUKF *>(estimator_);
  batched_ukf_ = dynamic_cast<const est::AttitudeBatchedUKF *>(estimator_);
  srukf_ = dynamic_cast<const est::AttitudeSequentialSRUKF *>(estimator_);
  aug_mekf_ = dynamic_cast<const est::AugmentedAttitudeMEKF *>(estimator_);
  aug_ukf_ = dynamic_cast<const est::AugmentedAttitudeUKF *>(estimator_);
  aug_srukf_ = dynamic_cast<const est::AugmentedAttitudeSRUKF *>(estimator_);
  if (!ekf_ && !ukf_ && !batched_ukf_ && !srukf_ && !aug_mekf_ && !aug_ukf_ &&
      !aug_srukf_ && !dynamic_cast<const est::AttitudeMEKF *>(estimator_))
    throw std::invalid_argument("unsupported native attitude estimator");
  estimate_ = estimator_->prepare();
  fields.insert(estimator_->record.begin(), estimator_->record.end());
  }
  std::map<std::string, int> offsets;
  int total = 0;
  int gnss_offset = 0;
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
          if constexpr (std::is_same_v<T, omni::hardware::sensors::GNSS>) {
            GNSSDevice gnss{static_cast<int>(sensor_idx), gnss_offset,
                            device.enabled, est::orbit::Matrix6::Zero()};
            est::orbit::Matrix6 chol;
            for (int i = 0; i < 6; ++i)
              for (int j = 0; j < 6; ++j)
                chol(i, j) = device.noise_cholesky[i][j];
            gnss.noise = chol * chol.transpose();
            gnss_devices_.push_back(gnss);
            gnss_offset += 6;
            return;
          } else if constexpr (std::is_same_v<
                                   T, omni::hardware::sensors::Accelerometer>)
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
  static const std::set<std::string> orbit_fields = {
      "estimated_position", "estimated_velocity", "estimated_orbit_covariance"};
  if (orbit_estimator_) {
    if (gnss_devices_.empty())
      throw std::invalid_argument(
          "an orbit estimator requires at least one GNSS sensor");
    orbit_estimate_ = orbit_estimator_->prepare();
    fields.insert(orbit_estimator_->record.begin(),
                  orbit_estimator_->record.end());
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    if (fields.count("estimated_position"))
      scratch_["estimated_position"] = Eigen::MatrixXd::Constant(1, 3, nan_v);
    if (fields.count("estimated_velocity"))
      scratch_["estimated_velocity"] = Eigen::MatrixXd::Constant(1, 3, nan_v);
    if (fields.count("estimated_orbit_covariance"))
      scratch_["estimated_orbit_covariance"] =
          Eigen::MatrixXd::Constant(1, 36, nan_v);
  }
  if (estimator_) {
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
          f != "expected_reading_missing" && !orbit_fields.count(f)) {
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
  if (orbit_estimator_)
    update_orbit(time);
  if (!estimator_)
    return;
  const Eigen::Vector3d pos = orbit_reference(state).head<3>();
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
    else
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
void SimulationSampler::update_orbit(double time) {
  std::vector<est::orbit::OrbitMeasurement> measurements;
  measurements.reserve(gnss_devices_.size());
  const auto gnss_field = scratch_.find("gnss_reading");
  for (const auto &device : gnss_devices_) {
    est::orbit::OrbitMeasurement m{
        est::orbit::Vector6::Constant(std::numeric_limits<double>::quiet_NaN()),
        device.noise};
    if (device.enabled && gnss_field != scratch_.end())
      m.value = gnss_field->second.row(0)
                    .segment(device.offset, 6)
                    .transpose();
    measurements.push_back(m);
  }
  const double dt = orbit_estimate_.predicted ? time - orbit_previous_time_ : 0.0;
  est::orbit::orbit_update(orbit_estimator_->kind(), orbit_estimate_,
                           orbit_estimator_->process_noise,
                           orbit_estimator_->gravity_degree,
                           orbit_estimator_->ecef_axes(), dt, measurements,
                           epoch_ + time / 86400.0);
  orbit_previous_time_ = time;
  if (!orbit_estimate_.valid)
    return;
  if (auto it = scratch_.find("estimated_position"); it != scratch_.end())
    it->second.row(0) = orbit_estimate_.position.transpose();
  if (auto it = scratch_.find("estimated_velocity"); it != scratch_.end())
    it->second.row(0) = orbit_estimate_.velocity.transpose();
  if (auto it = scratch_.find("estimated_orbit_covariance"); it != scratch_.end())
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j)
        it->second(0, 6 * i + j) = orbit_estimate_.covariance(i, j);
}
Eigen::Matrix<double, 6, 1>
SimulationSampler::orbit_reference(const Vector &state) const {
  if (orbit_estimator_ && use_estimated_orbit_ && orbit_estimate_.valid)
    return orbit_estimate_.state();
  return state.segment<6>(7);
}
Vector SimulationSampler::goal_state(const Vector &state) const {
  Vector out = state;
  out.segment<6>(7) = orbit_reference(state);
  return out;
}
void SimulationSampler::record(Eigen::Index row) {
  for (const auto &[name, values] : scratch_)
    output.at(name).row(row) = values.row(0);
}
void SimulationSampler::set_sensor_enabled(const std::vector<bool> &enabled) {
  sensors_.set_enabled(enabled);
  for (auto &device : devices_) {
    if (device.sensor_index >= 0 &&
        static_cast<std::size_t>(device.sensor_index) < enabled.size()) {
      device.enabled = enabled[device.sensor_index];
    }
  }
  for (auto &device : gnss_devices_) {
    if (static_cast<std::size_t>(device.sensor_index) < enabled.size())
      device.enabled = enabled[device.sensor_index];
  }
}
} // namespace omni::propagation
