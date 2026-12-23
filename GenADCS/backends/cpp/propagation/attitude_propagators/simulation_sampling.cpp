#include "../../hardware/ADCS_subsystem/state_layout.hpp"

#include "../../environment/atmosphere/atmospheric_model.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/direction_correction.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/handoff.hpp"
#include "../../hardware/ADCS_subsystem/sensors/kernels.hpp"
#include "../../helpers/math/time/conversions.hpp"
#include "simulation_sampling.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace omni::propagation {
namespace layout = omni::hardware::layout;
namespace est = omni::hardware::estimator;
void OnboardInputs::missing(double time, const char *subsystem, const std::string &mode,
                            const std::string &reason) const {
  std::ostringstream msg;
  msg << "satellite sat_" << std::setw(3) << std::setfill('0') << member << ", t=" << time << " s, "
      << subsystem << " mode " << mode << ": " << reason;
  throw std::invalid_argument(msg.str());
}
namespace {
/// The estimator's view of one sensor: its kind, mounting, misalignment,
/// known bias, noise and limits, with the recorded field and reading width.
/// False for a sensor the attitude estimators do not read (GNSS and
/// accelerometer). The offset and sensor index are the caller's.
bool estimator_sensor(const omni::hardware::Sensor &sensor, est::Sensor &entry, std::string &field,
                      int &width) {
  entry.code = static_cast<int>(sensor.index());
  width = omni::hardware::layout::sensor_widths[sensor.index()];
  return std::visit(
      [&](const auto &device) {
        using T = std::decay_t<decltype(device)>;
        if constexpr (std::is_same_v<T, omni::hardware::sensors::Gyroscope>) {
          field = "gyroscope_reading";
          entry.saturation = device.saturation_value;
        } else if constexpr (std::is_same_v<T, omni::hardware::sensors::Magnetometer>) {
          field = "magnetometer_reading";
          entry.saturation = device.saturation_value;
        } else if constexpr (std::is_same_v<T, omni::hardware::sensors::AutonomousStarTracker>) {
          field = "autonomous_star_tracker_reading";
        } else if constexpr (std::is_same_v<T, omni::hardware::sensors::CoarseSunSensor>) {
          field = "coarse_sun_sensor_reading";
          for (int i = 0; i < 3; ++i)
            entry.normal[i] = device.normal[i];
          entry.fov[0] = device.fov_half_angle;
          entry.sensitivity = device.sensitivity;
          entry.saturation = device.saturation_value;
          entry.noise_std = device.noise_std;
        } else if constexpr (std::is_same_v<T, omni::hardware::sensors::FineSunSensor>) {
          field = "fine_sun_sensor_reading";
          entry.fov = {device.fov_half_angles[0], device.fov_half_angles[1]};
        } else if constexpr (std::is_same_v<T, omni::hardware::sensors::FineEarthSensor>) {
          field = "fine_earth_sensor_reading";
          entry.fov = {device.fov_half_angles[0], device.fov_half_angles[1]};
        } else {
          static_assert(std::is_same_v<T, omni::hardware::sensors::GNSS> ||
                            std::is_same_v<T, omni::hardware::sensors::Accelerometer>,
                        "unknown sensor kind: say whether the attitude estimators read it");
        }
        if constexpr (std::is_same_v<T, omni::hardware::sensors::GNSS> ||
                      std::is_same_v<T, omni::hardware::sensors::Accelerometer>)
          return false;
        else {
          entry.enabled = device.enabled;
          entry.estimate_bias = device.estimate_bias;
          for (int i = 0; i < 4; ++i) {
            entry.orientation[i] = device.orientation[i];
            entry.misalignment[i] = device.misalignment[i];
          }
          if constexpr (!std::is_same_v<T, omni::hardware::sensors::CoarseSunSensor>) {
            for (int i = 0; i < hardware::sensor_residual_width(entry.code); ++i) {
              if (entry.code != hardware::SENSOR_AUTONOMOUS_STAR_TRACKER)
                entry.bias[i] = device.bias[i];
              for (int j = 0; j < hardware::sensor_residual_width(entry.code); ++j)
                entry.noise_cholesky(i, j) = device.noise_cholesky[i][j];
            }
          } else {
            entry.bias[0] = device.bias;
          }
          entry.prepare_calibration();
          return true;
        }
      },
      sensor);
}
} // namespace
Eigen::Matrix3d ModelSatellite::bus_inertia() const {
  Eigen::Matrix3d bus = inertia;
  for (Eigen::Index i = 0; i < wheel_inertias.size(); ++i) {
    const Eigen::Vector3d axis = wheel_axes.row(i).transpose();
    bus -= wheel_inertias[i] * (axis * axis.transpose());
  }
  return bus;
}
const ModelSatellite *SimulationSampler::model_of(const est::AttitudeEstimator *candidate) const {
  const auto found = models_.find(candidate);
  return found == models_.end() ? nullptr : &found->second;
}
const std::vector<est::Sensor> &
SimulationSampler::devices_of(const est::AttitudeEstimator *candidate) const {
  const auto found = model_devices_.find(candidate);
  return found == model_devices_.end() ? plant_devices_ : found->second;
}
const Eigen::Matrix3d &
SimulationSampler::inertia_of(const est::AttitudeEstimator *candidate) const {
  const ModelSatellite *model = model_of(candidate);
  return model ? model->inertia : runtime_.inertia;
}
void SimulationSampler::load_devices(const est::AttitudeEstimator *candidate) {
  // The enable flags are the plant's: they survive a change of model.
  std::vector<est::Sensor> next = devices_of(candidate);
  for (std::size_t i = 0; i < next.size() && i < devices_.size(); ++i)
    next[i].enabled = devices_[i].enabled;
  if (candidate) {
    for (auto &sensor : next) {
      sensor.saturation_policy = candidate->saturation.code;
      sensor.saturation_inflation = candidate->saturation.inflation.value_or(1.0);
    }
  }
  devices_ = std::move(next);
}
SimulationSampler::SimulationSampler(Runtime &runtime, std::vector<omni::hardware::Sensor> sensors,
                                     const est::AttitudeEstimator *estimator, double epoch,
                                     std::uint64_t seed, std::set<std::string> fields,
                                     std::vector<const est::AttitudeEstimator *> mode_estimators,
                                     const est::orbit::OrbitEstimator *orbit_estimator,
                                     bool use_estimated_orbit, const EstimatorModels *models,
                                     const GNSSNoiseFactors *gnss_model, double sensor_period)
    : runtime_(runtime), epoch_(epoch), sensors_(runtime, sensors, epoch, seed),
      wheel_sensors_(runtime.wheel_speed_sensors), seed_(seed), sensor_period_(sensor_period),
      estimator_(nullptr), scratch_(sensors_.allocate(1)), sensor_count_(sensors.size()),
      orbit_estimator_(orbit_estimator),
      use_estimated_orbit_(runtime.onboard_inputs ? !runtime.onboard_inputs->ideal_orbit
                                                  : use_estimated_orbit) {
  if (estimator) {
    fields.insert(estimator->record.begin(), estimator->record.end());
  }
  if (!wheel_sensors_.empty()) {
    const auto count = static_cast<Eigen::Index>(wheel_sensors_.size());
    if (!runtime_.onboard_inputs || count != runtime_.wheel_inertias.size() ||
        count != runtime_.requested_wheel().size() || !runtime_.wheel_inertias.allFinite() ||
        (runtime_.wheel_inertias.array() <= 0.0).any())
      throw std::invalid_argument(
          "measured wheel momentum requires matching rotors and onboard inputs");
    for (const auto &sensor : wheel_sensors_)
      sensor.validate();
    wheel_speeds_ = Vector::Constant(count, std::numeric_limits<double>::quiet_NaN());
    previous_speeds_ = wheel_speeds_;
  }
  skipped_.assign(sensors.size(), 0.0);
  std::map<std::string, int> offsets;
  int total = 0;
  int gnss_offset = 0;
  for (std::size_t sensor_idx = 0; sensor_idx < sensors.size(); ++sensor_idx) {
    const auto &sensor = sensors[sensor_idx];
    if (const auto *device = std::get_if<omni::hardware::sensors::GNSS>(&sensor)) {
      GNSSDevice gnss{static_cast<int>(sensor_idx), gnss_offset, device->enabled,
                      est::orbit::Matrix6::Zero()};
      // The plant supplies readings and enable flags. The orbit filter
      // uses the onboard noise model even without an attitude estimator.
      const auto &factor = gnss_model && !gnss_model->empty() ? gnss_model->at(gnss_devices_.size())
                                                              : device->noise_cholesky;
      est::orbit::Matrix6 chol;
      for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
          chol(i, j) = factor[i][j];
      gnss.noise = chol * chol.transpose();
      gnss_devices_.push_back(gnss);
      gnss_offset += 6;
      continue;
    }
    est::Sensor entry;
    std::string field;
    int width = 0;
    if (!estimator_sensor(sensor, entry, field, width))
      continue;
    entry.offset = total;
    entry.sensor_index = static_cast<int>(sensor_idx);
    plant_devices_.push_back(entry);
    reading_layout_.push_back({field, offsets[field], width});
    offsets[field] += width;
    total += width;
  }
  devices_ = plant_devices_;
  // Each model lists the plant's devices; its entries keep the plant's
  // offsets, sensor indices and enable flags (hardware masks switch the
  // plant's device and the model follows it).
  if (models)
    models_ = *models;
  for (const auto &[owner, model] : models_) {
    if (model.sensors.size() != sensors.size())
      throw std::invalid_argument("model satellite must list the same sensors as the satellite");
    if (model.wheel_axes.rows() != runtime.requested_wheel().size() ||
        model.wheel_inertias.size() != runtime.requested_wheel().size() ||
        model.mtq_axes.rows() != runtime.requested_dipole().size())
      throw std::invalid_argument("model satellite must list the same actuators as the satellite");
    std::vector<est::Sensor> modeled;
    for (std::size_t sensor_idx = 0; sensor_idx < sensors.size(); ++sensor_idx) {
      if (model.sensors[sensor_idx].index() != sensors[sensor_idx].index())
        throw std::invalid_argument("model satellite must list the same sensors as the satellite");
      est::Sensor entry;
      std::string field;
      int width = 0;
      if (!estimator_sensor(model.sensors[sensor_idx], entry, field, width))
        continue;
      const est::Sensor &plant = plant_devices_[modeled.size()];
      entry.offset = plant.offset;
      entry.sensor_index = plant.sensor_index;
      entry.enabled = plant.enabled;
      modeled.push_back(entry);
    }
    model_devices_[owner] = std::move(modeled);
  }
  readings_.resize(total);
  static const std::set<std::string> orbit_fields = {"estimated_position", "estimated_velocity",
                                                     "estimated_orbit_covariance"};
  if (orbit_estimator_) {
    if (gnss_devices_.empty())
      throw std::invalid_argument("an orbit estimator requires at least one GNSS sensor");
    orbit_estimate_ = orbit_estimator_->prepare();
    fields.insert(orbit_estimator_->record.begin(), orbit_estimator_->record.end());
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    if (fields.count("estimated_position"))
      scratch_["estimated_position"] = Eigen::MatrixXd::Constant(1, 3, nan_v);
    if (fields.count("estimated_velocity"))
      scratch_["estimated_velocity"] = Eigen::MatrixXd::Constant(1, 3, nan_v);
    if (fields.count("estimated_orbit_covariance"))
      scratch_["estimated_orbit_covariance"] = Eigen::MatrixXd::Constant(1, 36, nan_v);
  }
  const std::set<std::string> augmented_names{"estimated_sensor_biases", "estimated_inertia",
                                              "estimated_residual_dipole",
                                              "estimated_external_torque"};
  const SampleRows sensor_fields = sensors_.allocate(1);
  for (const auto &f : fields) {
    if (f != "obc_mode" && f != "adcs_mode" && f != "adcs_goal" && f != "goal_attitude" &&
        f != "goal_rate" && f != "feedforward_torque" && f != "feedforward_attitude" &&
        f != "feedforward_rate" && f != "reference_torque" && f != "commanded_wheel_torque" &&
        f != "commanded_magnetic_dipole" && f != "thruster_enabled" &&
        f != "expected_reading_missing" && f != "skipped_measurements" && !sensor_fields.count(f) &&
        !orbit_fields.count(f)) {
      est_fields_.insert(f);
    }
  }
  // Every estimator the run may switch to: the recorded covariance fits the
  // largest, and augmented filters must share one augmented layout (their
  // states share recorded columns).
  std::vector<const est::AttitudeEstimator *> all;
  if (estimator)
    all.push_back(estimator);
  for (const auto *m : mode_estimators)
    if (m)
      all.push_back(m);
  Eigen::Index p_max = 0;
  std::optional<est::AugmentedConfig> shared;
  for (const auto *e : all) {
    p_max = std::max(p_max, e->covariance.rows());
    std::optional<est::AugmentedConfig> config;
    // Each estimator names its bias blocks from its own model's sensors.
    if (const auto *mekf = dynamic_cast<const est::AugmentedAttitudeMEKF *>(e))
      config = mekf->build_augmented_config(devices_of(e), inertia_of(e));
    else if (const auto *ukf = dynamic_cast<const est::AugmentedAttitudeUKF *>(e))
      config = ukf->build_augmented_config(devices_of(e), inertia_of(e));
    else if (const auto *srukf = dynamic_cast<const est::AugmentedAttitudeSRUKF *>(e))
      config = srukf->build_augmented_config(devices_of(e), inertia_of(e));
    if (!config)
      continue;
    const auto &layout = config->aug_meta;
    if (!wheel_sensors_.empty() && e->options.propagation == est::Propagation::dynamics &&
        (layout.estimate_inertia || layout.estimate_residual_dipole ||
         layout.estimate_external_torque))
      throw std::invalid_argument("measured wheel speed cannot supply an exact wheel impulse");
    if (shared && (shared->aug_meta != config->aug_meta ||
                   shared->sensor_bias_map != config->sensor_bias_map)) {
      throw std::invalid_argument(
          "augmented estimators switched at runtime must share one augmented "
          "layout (the same estimated blocks and sensor biases)");
    }
    shared = config;
  }
  any_augmented_ = shared.has_value();
  if (any_augmented_ && wheel_sensors_.empty())
    previous_wheel_momenta_.setZero(runtime_.requested_wheel().size());
  if (!all.empty() || !est_fields_.empty()) {
    // Widths: those of a six-state filter, then the widest covariance and
    // the shared augmented blocks.
    std::set<std::string> plain_fields;
    for (const auto &f : est_fields_)
      if (!any_augmented_ || !augmented_names.count(f))
        plain_fields.insert(f);
    for (const auto &[name, values] : est::AttitudeMEKF::allocate_samples(1, plain_fields))
      output_widths_[name] = values.cols();
    if (est_fields_.count("estimated_covariance"))
      output_widths_["estimated_covariance"] =
          std::max<Eigen::Index>(p_max, 6) * std::max<Eigen::Index>(p_max, 6);
    if (shared) {
      const auto &meta = shared->aug_meta;
      const std::map<std::string, Eigen::Index> widths{{"estimated_sensor_biases", meta.n_bias},
                                                       {"estimated_inertia", 6},
                                                       {"estimated_residual_dipole", 3},
                                                       {"estimated_external_torque", 3}};
      for (const auto &[name, width] : widths)
        if (est_fields_.count(name))
          output_widths_[name] = width;
    }
    for (const auto &[name, width] : output_widths_)
      scratch_[name] =
          Eigen::MatrixXd::Constant(1, width, std::numeric_limits<double>::quiet_NaN());
    // Every filter the run may use needs its disturbance-torque models
    // (ephemeris, magnetic field): fail here, not at a later switch.
    for (const auto *e : all)
      ensure_process_environment(e);
    if (fields.count("expected_reading_missing")) {
      for (const auto &device : devices_) {
        if (device.code == hardware::SENSOR_FINE_SUN_SENSOR ||
            device.code == hardware::SENSOR_FINE_EARTH_SENSOR)
          expected_missing_.push_back(0.0);
      }
      scratch_["expected_reading_missing"] =
          Eigen::MatrixXd::Constant(1, static_cast<Eigen::Index>(expected_missing_.size()),
                                    std::numeric_limits<double>::quiet_NaN());
    }
    if (fields.count("skipped_measurements"))
      scratch_["skipped_measurements"] = Eigen::MatrixXd::Constant(
          1, static_cast<Eigen::Index>(skipped_.size()), std::numeric_limits<double>::quiet_NaN());
  }
  if (estimator)
    switch_estimator(estimator, true);
}
namespace {
bool has_process_options(const est::AttitudeEstimator *e) {
  return e != nullptr &&
         (dynamic_cast<const est::AttitudeMEKF *>(e) || dynamic_cast<const est::AttitudeEKF *>(e) ||
          dynamic_cast<const est::AttitudeSequentialUKF *>(e) ||
          dynamic_cast<const est::AttitudeBatchedUKF *>(e) ||
          dynamic_cast<const est::AttitudeSequentialSRUKF *>(e) ||
          dynamic_cast<const est::AugmentedAttitudeMEKF *>(e) ||
          dynamic_cast<const est::AugmentedAttitudeUKF *>(e) ||
          dynamic_cast<const est::AugmentedAttitudeSRUKF *>(e));
}
} // namespace
void SimulationSampler::ensure_process_environment(const est::AttitudeEstimator *candidate) {
  if (!has_process_options(candidate) ||
      candidate->options.propagation != est::Propagation::dynamics)
    return;
  if (std::any_of(wheel_sensors_.begin(), wheel_sensors_.end(),
                  [](const auto &sensor) { return !sensor.enabled; }))
    throw std::invalid_argument("dynamics prediction requires every wheel speed sensor");
  const unsigned flags = candidate->options.flags();
  if (flags & est::kThruster)
    tracks_thrusters_ = true;
  if ((flags & est::kSrp) && !runtime_.ephemeris) {
    runtime_.ephemeris = std::make_unique<omni::environment::DE421>();
  }
  if (flags & est::kResidualDipole) {
    ensure_magnetic_model();
    if (!runtime_.igrf && !runtime_.chaos && !runtime_.wmm) {
      throw std::invalid_argument("the residual_dipole disturbance torque "
                                  "requires a magnetic field model");
    }
  }
}
void SimulationSampler::load_process_model(const est::AttitudeEstimator *candidate) {
  // Each estimator carries its own process model: its propagation mode,
  // inertia, disturbance torques and control noise. A fresh model remembers
  // no inputs, so the first prediction after a load uses the current inputs
  // at both ends of the step.
  process_.reset();
  if (!has_process_options(candidate) ||
      candidate->options.propagation != est::Propagation::dynamics)
    return;
  ensure_process_environment(candidate);
  const est::PropagationOptions &options = candidate->options;
  const Eigen::Index n_actuators = runtime_.wheel_axes.rows() + runtime_.mtq_axes.rows();
  // The estimator's own model satellite supplies the inertia and the
  // actuator geometry; without one they are the plant's.
  const ModelSatellite *hardware = model_of(candidate);
  auto rotors = hardware ? hardware->wheel_inertias : runtime_.wheel_inertias;
  if (uses_wheel_impulse()) {
    if (!wheel_sensors_.empty())
      throw std::invalid_argument("measured wheel speed cannot supply an exact wheel impulse");
    rotors.setZero();
  }
  process_.emplace(
      options.flags(), options.inertia.value_or(inertia_of(candidate)),
      hardware ? hardware->wheel_axes : runtime_.wheel_axes, std::move(rotors),
      hardware ? hardware->mtq_axes : runtime_.mtq_axes,
      options.control_noise.value_or(Eigen::VectorXd::Zero(n_actuators)),
      hardware ? hardware->normals : runtime_.normals, hardware ? hardware->arms : runtime_.arms,
      hardware ? hardware->areas : runtime_.areas,
      hardware ? hardware->drag_coefficients : runtime_.drag_coefficients,
      hardware ? hardware->optical_coefficients : runtime_.optical_coefficients,
      hardware && hardware->residual_dipole ? *hardware->residual_dipole : runtime_.dipole,
      runtime_.mu);
}
void SimulationSampler::ensure_magnetic_model() {
  if (runtime_.magnetic_kind == hardware::MAGNETIC_NONE || runtime_.igrf || runtime_.chaos ||
      runtime_.wmm)
    return;
  if (runtime_.magnetic_kind == hardware::MAGNETIC_IGRF14) {
    runtime_.igrf = std::make_unique<omni::environment::IGRF14>();
  } else if (runtime_.magnetic_kind == hardware::MAGNETIC_CHAOS8) {
    runtime_.chaos = std::make_unique<omni::environment::CHAOS8>(runtime_.magnetic_include_static);
  } else if (runtime_.magnetic_kind == hardware::MAGNETIC_WMM) {
    runtime_.wmm = std::make_unique<omni::environment::WMM>();
  } else {
    throw std::invalid_argument("unknown magnetic field kind");
  }
}
const est::detail::BatchedUKFDiagnostics &SimulationSampler::diagnostics() {
  auto &view = diagnostics_.view;
  if (!view)
    view.emplace(scratch_);
  return *view;
}
void SimulationSampler::allocate_estimator_fields() {
  diagnostics_.view.reset();
  // The active estimator writes its own widths; record() pads them to the
  // recorded widths with NaN.
  for (const auto &[name, width] : output_widths_)
    scratch_.erase(name);
  const bool is_augmented = aug_mekf_ || aug_ukf_ || aug_srukf_;
  std::set<std::string> fields;
  for (const auto &[name, width] : output_widths_) {
    if (is_augmented || !any_augmented_ ||
        !(name == "estimated_sensor_biases" || name == "estimated_inertia" ||
          name == "estimated_residual_dipole" || name == "estimated_external_torque"))
      fields.insert(name);
  }
  auto diagnostics =
      is_augmented ? est::AugmentedAttitudeMEKF::allocate_samples(
                         1, fields, aug_config_.aug_meta.n_bias, aug_estimate_.covariance.size())
      : ekf_         ? est::AttitudeEKF::allocate_samples(1, fields)
      : ukf_         ? est::AttitudeSequentialUKF::allocate_samples(1, fields)
      : batched_ukf_ ? est::AttitudeBatchedUKF::allocate_samples(1, fields)
      : srukf_       ? est::AttitudeSequentialSRUKF::allocate_samples(1, fields)
                     : est::AttitudeMEKF::allocate_samples(1, fields);
  scratch_.insert(diagnostics.begin(), diagnostics.end());
}
void SimulationSampler::count_missing_expected_readings(const Eigen::Vector3d &pos,
                                                        const Eigen::Vector3d &sun) {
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
    jacobian.rightCols<3>() = 2.0 * (q[0] * Eigen::Matrix3d::Identity() + cross);
    covariance = jacobian * estimate_.covariance.topLeftCorner<4, 4>() * jacobian.transpose();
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
    if (device.code != hardware::SENSOR_FINE_SUN_SENSOR &&
        device.code != hardware::SENSOR_FINE_EARTH_SENSOR)
      continue;
    if (device.code == hardware::SENSOR_FINE_SUN_SENSOR && !sun_checked) {
      sun_checked = true;
      sunlit = runtime_.ephemeris &&
               std::get<0>(omni::environment::eclipse_state(pos, sun + pos, runtime_.radius,
                                                            omni::environment::kSunRadiusM)) > 0;
    }
    const Eigen::Vector3d direction = device.code == hardware::SENSOR_FINE_SUN_SENSOR ? sun : -pos;
    const bool expected = kernels::fine_direction_expected(
        {direction[0], direction[1], direction[2]}, {q[0], q[1], q[2], q[3]},
        {device.orientation[0], device.orientation[1], device.orientation[2],
         device.orientation[3]},
        {device.misalignment[0], device.misalignment[1], device.misalignment[2],
         device.misalignment[3]},
        {device.fov[0], device.fov[1]}, attitude_covariance, EXPECTED_READING_MARGIN_SIGMA,
        device.enabled, device.code == hardware::SENSOR_FINE_EARTH_SENSOR || sunlit);
    const bool arrived = readings_.segment<2>(device.offset).allFinite();
    double &count = expected_missing_[static_cast<std::size_t>(column)];
    count = expected && !arrived ? count + 1.0 : 0.0;
    row(0, column) = count;
    ++column;
  }
}

namespace {
template <typename Hardware>
Eigen::Vector3d thruster_torque(const Hardware &runtime, const std::vector<bool> &enabled) {
  Eigen::Vector3d torque = Eigen::Vector3d::Zero();
  for (Eigen::Index i = 0; i < runtime.thruster_thrust.size(); ++i) {
    const auto index = static_cast<std::size_t>(i);
    if ((index < enabled.size() && !enabled[index]) || runtime.thruster_thrust[i] <= 0.0)
      continue;
    const Eigen::Vector3d force =
        runtime.thruster_axes.row(i).transpose() * runtime.thruster_thrust[i];
    torque += Eigen::Vector3d(runtime.thruster_arms.row(i).transpose()).cross(force);
  }
  return torque;
}

Vector held_commands(const Runtime &runtime) {
  Vector commands(runtime.requested_wheel().size() + runtime.requested_dipole().size());
  commands.head(runtime.requested_wheel().size()) = runtime.requested_wheel();
  commands.tail(runtime.requested_dipole().size()) = runtime.requested_dipole();
  return commands;
}

/// Environment of the filters' process model at one tick, in the
/// layout documented in process_model.hpp.
est::ProcessEnvironment estimator_environment(const Runtime &runtime,
                                              const est::orbit::Vector6 &orbit, double jd,
                                              unsigned flags) {
  const Eigen::Vector3d pos = orbit.head<3>(), vel = orbit.tail<3>();
  est::ProcessEnvironment env = est::ProcessEnvironment::Zero();
  env.segment<3>(0) = pos;
  env.segment<3>(3) = vel;
  if (flags & est::kDrag) {
    env.segment<3>(3) = vel - omni::environment::co_rotating_atmosphere_velocity(pos, jd);
    if (runtime.smad) {
      env[12] = runtime.smad->density(pos, jd);
    } else if (runtime.atmosphere_kind == hardware::ATMOSPHERE_NRLMSISE00 ||
               runtime.atmosphere_kind == hardware::ATMOSPHERE_NONE) {
      // With no atmosphere configured the runtime supplies 150/150/4.
      std::array<double, 7> history;
      history.fill(-1.);
      const auto indices = runtime.space_weather.at(jd);
      env[12] = omni::environment::nrlmsise_density(pos, jd, indices.f107, indices.f107a,
                                                    indices.ap, true, history);
    } else {
      throw std::invalid_argument("drag requires NRLMSISE00 or SMADAtmosphere");
    }
  }
  if (flags & est::kSrp) {
    const Eigen::Vector3d sun =
        1000.0 * runtime.ephemeris->position(0, omni::time::utc_jd_to_tdb_jd(jd));
    env.segment<3>(9) = sun;
    env[13] = std::get<0>(
        omni::environment::eclipse_state(pos, sun, runtime.radius, omni::environment::kSunRadiusM));
  }
  env.segment<3>(6).setConstant(std::numeric_limits<double>::quiet_NaN());
  if (runtime.mtq_axes.rows() > 0 || (flags & est::kResidualDipole)) {
    if (runtime.igrf) {
      env.segment<3>(6) = runtime.igrf->field_inertial_tesla(pos, jd);
    } else if (runtime.chaos) {
      env.segment<3>(6) = runtime.chaos->field_inertial_tesla(pos, jd);
    } else if (runtime.wmm) {
      env.segment<3>(6) = runtime.wmm->field_inertial_tesla(pos, jd);
    }
  }
  return env;
}
} // namespace

void SimulationSampler::remember_actuator_switch(const Vector &state, double time,
                                                 const std::vector<bool> &wheels,
                                                 const std::vector<bool> &rods,
                                                 const std::vector<bool> &thrusters) {
  // Re-enabling a motor does not restore its old command. A mask only
  // changes the held input when it cuts a nonzero request.
  const auto cuts = [](const Vector &commands, const std::vector<bool> &enabled) {
    for (std::size_t i = 0; i < enabled.size(); ++i)
      if (!enabled[i] && commands[static_cast<Eigen::Index>(i)] != 0.0)
        return true;
    return false;
  };
  const bool command_cut =
      cuts(runtime_.requested_wheel(), wheels) || cuts(runtime_.requested_dipole(), rods);
  // The filter selected at the next tick supplies the thrust and lever
  // arms. Different masks can give equal plant torques but differ on board.
  if (command_cut || (tracks_thrusters_ && runtime_.thruster_enabled != thrusters))
    actuator_boundaries_.push_back(
        {time, goal_state(state), held_commands(runtime_), runtime_.thruster_enabled, command_cut});
}

bool SimulationSampler::uses_wheel_impulse() const {
  const auto &layout = aug_config_.aug_meta;
  return (aug_mekf_ || aug_ukf_ || aug_srukf_) &&
         (layout.estimate_inertia || layout.estimate_residual_dipole ||
          layout.estimate_external_torque);
}

void SimulationSampler::predict_augmented_interval(double dt, const est::ProcessInputs &inputs) {
  // Prediction is separate so a thruster change can split the interval
  // without applying the end-of-tick measurements twice.
  if (dt == 0.0)
    return;
  auto &s = aug_estimate_;
  const auto &cfg = aug_config_;
  const auto &psd = estimator_->acceleration_psd;
  est::AugmentedProcess process(*process_, inputs, cfg.aug_meta);
  const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
  if (aug_mekf_) {
    s = est::AugmentedAttitudeMEKF::predict_augmented(
        s.quaternion, s.rate, s.aug_state, s.covariance, psd, cfg.aug_psd, cfg.aug_meta,
        cfg.nominal_inertia, zero, zero, zero, dt, &process);
  } else if (aug_ukf_) {
    s = est::AugmentedAttitudeUKF::predict_augmented_ukf(
        s.quaternion, s.rate, s.aug_state, s.covariance, psd, cfg.aug_psd, cfg.aug_meta,
        cfg.nominal_inertia, zero, zero, zero, dt, aug_ukf_->alpha, aug_ukf_->beta, aug_ukf_->kappa,
        &process);
  } else {
    s = est::AugmentedAttitudeSRUKF::predict_with_factor(
        s.quaternion, s.rate, s.aug_state, s.covariance, psd, cfg.aug_psd, cfg.aug_meta,
        cfg.nominal_inertia, zero, zero, zero, dt, aug_srukf_->alpha, aug_srukf_->beta,
        aug_srukf_->kappa, &process, &augmented_factor_);
  }
}

void SimulationSampler::predict_interval(double dt, const est::ProcessInputs &inputs) {
  const auto &psd = estimator_->acceleration_psd;
  if (aug_mekf_ || aug_ukf_ || aug_srukf_)
    predict_augmented_interval(dt, inputs);
  else if (ekf_)
    estimate_ = est::AttitudeEKF::predict_dynamics(estimate_, psd, dt, *process_, inputs);
  else if (ukf_)
    estimate_ = est::AttitudeSequentialUKF::predict_dynamics(estimate_, psd, dt, *process_, inputs,
                                                             ukf_->alpha, ukf_->beta, ukf_->kappa);
  else if (batched_ukf_)
    estimate_ = est::AttitudeBatchedUKF::predict_dynamics(estimate_, psd, dt, *process_, inputs,
                                                          batched_ukf_->alpha, batched_ukf_->beta,
                                                          batched_ukf_->kappa);
  else if (srukf_)
    estimate_ = est::AttitudeSequentialSRUKF::predict_dynamics(
        estimate_, psd, dt, *process_, inputs, srukf_->alpha, srukf_->beta, srukf_->kappa);
  else
    estimate_ = est::AttitudeMEKF::predict_dynamics(estimate_, psd, dt, *process_, inputs);
}
void SimulationSampler::allocate(Eigen::Index rows) {
  for (const auto &[name, values] : scratch_) {
    const auto width = output_widths_.find(name);
    output[name] = Eigen::MatrixXd::Constant(
        rows, width != output_widths_.end() ? width->second : values.cols(),
        std::numeric_limits<double>::quiet_NaN());
  }
  for (const auto &[name, width] : output_widths_)
    if (!output.count(name))
      output[name] =
          Eigen::MatrixXd::Constant(rows, width, std::numeric_limits<double>::quiet_NaN());
}
bool SimulationSampler::prediction_inhibited(double time) {
  const bool missing = missing_attitude_orbit(time);
  if ((!missing && !prediction_gap_) || time <= previous_time_)
    return missing;

  // Compare the commands held up to this tick, even for a coincident cutoff.
  const bool thrusters = process_ && (process_->flags & est::kThruster);
  const auto first = std::find_if(actuator_boundaries_.begin(), actuator_boundaries_.end(),
                                  [thrusters](const auto &b) { return b.applies(thrusters); });
  const bool changed = first != actuator_boundaries_.end();
  const auto &mask = changed ? first->enabled : runtime_.thruster_enabled;
  if (!prediction_gap_)
    prediction_gap_ =
        PredictionGap{previous_time_, changed ? first->commands : held_commands(runtime_), mask,
                      previous_wheel_momenta_};
  auto &gap = *prediction_gap_;
  if (process_) {
    const auto n = runtime_.requested_wheel().size();
    const bool different = changed ? first->commands != gap.commands
                                   : (gap.commands.head(n) != runtime_.requested_wheel() ||
                                      gap.commands.tail(runtime_.requested_dipole().size()) !=
                                          runtime_.requested_dipole());
    if ((missing && changed && first->time < time) || different ||
        (thrusters && mask != gap.thrusters))
      gap.history_lost = true;
  }
  const bool determination = quest_ || triad_ || request_;
  if (gap.history_lost && !determination && !attitude_started_ && !estimator_failed() &&
      runtime_.onboard_inputs && !missing_orbit()) {
    // First fix after changing commands. The filter still holds its prior.
    // Apply this tick's measurements at dt=0 without replaying earlier inputs.
    actuator_boundaries_.clear();
    prediction_gap_.reset();
    previous_time_ = time;
    return false;
  }
  // A fresh absolute determination can replace an unrecoverable prior.
  return missing || (gap.history_lost && !determination);
}

bool SimulationSampler::missing_attitude_orbit(double time) const {
  if (!runtime_.onboard_inputs || runtime_.onboard_inputs->ideal_orbit)
    return false;
  const bool uses_environment =
      process_ && ((process_->flags & ~est::kThruster) != 0 || runtime_.mtq_axes.rows() > 0);
  // A fix acquired now cannot supply the environment for earlier actuator intervals.
  if (uses_environment)
    for (const auto &boundary : actuator_boundaries_)
      if (boundary.applies(process_->flags & est::kThruster) && boundary.time < time &&
          !boundary.state.segment<6>(layout::POSITION).allFinite())
        return true;
  if (!missing_orbit())
    return false;
  const bool magnetic_prediction = !process_ && (aug_mekf_ || aug_ukf_ || aug_srukf_) &&
                                   (aug_config_.aug_meta.estimate_residual_dipole == 1 ||
                                    !runtime_.requested_dipole().isZero(0.0));
  if (uses_environment || magnetic_prediction)
    return true;
  return std::any_of(devices_.begin(), devices_.end(), [](const auto &device) {
    return device.enabled &&
           (device.code == layout::MAGNETOMETER || device.code == layout::COARSE_SUN_SENSOR ||
            device.code == layout::FINE_SUN_SENSOR || device.code == layout::FINE_EARTH_SENSOR);
  });
}

void SimulationSampler::sample_wheels(const Vector &state, double time, std::uint64_t tick) {
  if (state.size() != 13 + wheel_speeds_.size())
    throw std::invalid_argument("missing wheel momenta for speed sensors");

  const double dt = sensor_period_ > 0.0 ? sensor_period_ : time - previous_time_;
  previous_speeds_ = wheel_speeds_;
  for (Eigen::Index i = 0; i < wheel_speeds_.size(); ++i) {
    auto &sensor = wheel_sensors_[static_cast<std::size_t>(i)];
    const double speed = state[13 + i] / runtime_.wheel_inertias[i];
    wheel_speeds_[i] = sensor.sample(speed, dt, seed_, tick, static_cast<std::uint32_t>(i));
  }
}

void SimulationSampler::sample(const Vector &state, double time, std::uint64_t tick, int mode) {
  if (previous_wheel_momenta_.size() > 0 &&
      state.size() < layout::BASE_SIZE + previous_wheel_momenta_.size())
    throw std::invalid_argument("missing wheel momenta in estimator state");
  for (auto &[name, values] : scratch_)
    values.setConstant(std::numeric_limits<double>::quiet_NaN());
  if (!wheel_sensors_.empty())
    sample_wheels(state, time, tick);
  sensors_.sample(state, time, tick, scratch_, 0);
  Eigen::Index offset = 0;
  for (const auto &reading : reading_layout_) {
    readings_.segment(offset, reading.width) =
        scratch_.at(reading.field).row(0).segment(reading.offset, reading.width).transpose();
    offset += reading.width;
  }
  if (orbit_estimator_)
    update_orbit(time);
  // Only a running impulse-based prediction needs the previous sample.
  // During recovery, keep the latest value for the replacement filter.
  bool blocked = health_ == Health::Blocked;
  if (estimator_ && !blocked && prediction_inhibited(time)) {
    const bool waiting = orbit_estimator_ && missing_orbit() && !attitude_started_;
    if (!runtime_.onboard_inputs->inhibit && !waiting)
      runtime_.onboard_inputs->missing(time, "ADCS", std::to_string(mode),
                                       "attitude estimator needs orbit");
    if (!estimator_failed())
      health_ = Health::Acquiring;
    // Missing references block the attitude solve, not the independent gyro.
    gyro_valid_ = !estimator_failed() && (quest_ || triad_ || request_) &&
                  est::determination_rate(readings_, devices_, estimate_.rate);
    if (gyro_valid_) {
      if (auto it = scratch_.find("estimated_rate"); it != scratch_.end())
        it->second.row(0) = estimate_.rate.transpose();
    }
    blocked = true;
  }
  if ((blocked || !uses_wheel_impulse()) && previous_wheel_momenta_.size() > 0)
    previous_wheel_momenta_ = state.segment(layout::BASE_SIZE, previous_wheel_momenta_.size());
  if (estimator_ && !blocked) {
    const bool skipped_before = any_skipped();
    try {
      if (prediction_gap_) {
        previous_time_ = prediction_gap_->start;
        if (uses_wheel_impulse())
          previous_wheel_momenta_ = prediction_gap_->wheel_momenta;
      }
      attitude_started_ = true;
      update_attitude(state, time);
      if (request_ && prediction_gap_)
        prediction_gap_->start = time; // REQUEST consumed the interval even if still acquiring.
      if (auto it = scratch_.find("skipped_measurements"); it != scratch_.end())
        it->second.row(0) = Eigen::Map<const Eigen::RowVectorXd>(
            skipped_.data(), static_cast<Eigen::Index>(skipped_.size()));
    } catch (const est::EstimatorFailure &failure) {
      if (!recover_)
        throw est::EstimatorFailure("C++ satellite " + std::to_string(satellite_index_) + " " +
                                    estimator_name() +
                                    " estimator failure at t=" + std::to_string(time) +
                                    " s (tick " + std::to_string(tick) + "): " + failure.what());
      health_ = Health::Blocked;
      blocked_estimator_ = estimator_;
      // Discard any partially written estimate, keeping this tick's actual
      // sensor readings and the independent orbit solution.
      for (const auto &name : est_fields_)
        if (auto it = scratch_.find(name); it != scratch_.end())
          it->second.setConstant(std::numeric_limits<double>::quiet_NaN());
      if (previous_wheel_momenta_.size() > 0)
        previous_wheel_momenta_ = state.segment(layout::BASE_SIZE, previous_wheel_momenta_.size());
    }
    if (!skipped_before)
      report_first_skip(time);
  }
  // Sensor time advances independently of the last usable attitude estimate.
  if (health_ == Health::Valid || health_ == Health::Blocked)
    prediction_gap_.reset();
  actuator_boundaries_.clear();
  previous_time_ = time;
  if (!estimator_ || !estimator_valid())
    std::fill(expected_missing_.begin(), expected_missing_.end(), 0.0);
}

bool SimulationSampler::any_skipped() const {
  return std::any_of(skipped_.begin(), skipped_.end(), [](double count) { return count > 0.0; });
}

// Say once per run that an update was skipped; the counts hold the rest.
// The runtime's hook raises the Python warning; a native-only run just counts.
void SimulationSampler::report_first_skip(double time) const {
  if (!runtime_.report_first_skip)
    return;
  for (std::size_t i = 0; i < skipped_.size(); ++i) {
    if (skipped_[i] > 0.0) {
      runtime_.report_first_skip(i, time);
      return;
    }
  }
}

const char *SimulationSampler::estimator_name() const {
  if (quest_)
    return "AttitudeQUEST";
  if (triad_)
    return "AttitudeTRIAD";
  if (request_)
    return "AttitudeREQUEST";
  if (ekf_)
    return "AttitudeEKF";
  if (ukf_)
    return "AttitudeSequentialUKF";
  if (batched_ukf_)
    return "AttitudeBatchedUKF";
  if (srukf_)
    return "AttitudeSequentialSRUKF";
  if (aug_mekf_)
    return "AugmentedAttitudeMEKF";
  if (aug_ukf_)
    return "AugmentedAttitudeUKF";
  if (aug_srukf_)
    return "AugmentedAttitudeSRUKF";
  return "AttitudeMEKF";
}

void SimulationSampler::check_solution() {
  if (!estimate_.quaternion.allFinite() || estimate_.quaternion.isZero(0.0))
    throw est::EstimatorFailure("invalid quaternion");
  if (!estimate_.rate.allFinite())
    throw est::EstimatorFailure("non-finite angular rate");
  if ((aug_mekf_ || aug_ukf_ || aug_srukf_) && !aug_estimate_.aug_state.allFinite())
    throw est::EstimatorFailure("non-finite augmented state");

  // Determinations supply only the attitude block. Nine NaNs indicate
  // insufficient geometry, so a new reading can still restore the solution.
  const bool determination = quest_ || triad_ || request_;
  const Eigen::Index size = determination ? 3 : estimate_.covariance.rows();
  const auto covariance = estimate_.covariance.topLeftCorner(size, size);
  if (determination && covariance.array().isNaN().all()) {
    if (health_ != Health::Acquiring)
      health_ = Health::Lost;
    return;
  }
  if (!covariance.allFinite())
    throw est::EstimatorFailure("non-finite covariance");
  if ((covariance.diagonal().array() < -1e-12).any())
    throw est::EstimatorFailure("negative variance");
  health_ = Health::Valid;
}

void SimulationSampler::update_attitude(const Vector &state, double time) {
  for (auto &device : devices_)
    device.skipped = &skipped_[static_cast<std::size_t>(device.sensor_index)];
  const bool augmented = aug_mekf_ || aug_ukf_ || aug_srukf_;
  const auto orbit = orbit_reference(state);
  const Eigen::Vector3d pos = orbit.head<3>();
  const double jd = epoch_ + time / 86400.0;
  Eigen::Vector3d field = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN()),
                  sun = Eigen::Vector3d::Zero();
  if (pos.allFinite() && runtime_.igrf)
    field = runtime_.igrf->field_inertial_tesla(pos, jd);
  else if (pos.allFinite() && runtime_.chaos)
    field = runtime_.chaos->field_inertial_tesla(pos, jd);
  else if (pos.allFinite() && runtime_.wmm)
    field = runtime_.wmm->field_inertial_tesla(pos, jd);
  if (pos.allFinite() && runtime_.ephemeris)
    sun = 1000.0 * runtime_.ephemeris->position(0, omni::time::utc_jd_to_tdb_jd(jd)) - pos;
  // The no-reading update of the sequential UKF and SRUKF uses a silent fine
  // Sun sensor only while the Sun is not eclipsed: the condition under which
  // SensorSampler samples the Sun sensors.
  const bool no_reading_update = (ukf_ && ukf_->fine_sensor_no_reading_update) ||
                                 (srukf_ && srukf_->fine_sensor_no_reading_update);
  bool sun_lit = false;
  if (no_reading_update && pos.allFinite() && runtime_.ephemeris)
    sun_lit = std::get<0>(omni::environment::eclipse_state(pos, sun + pos, runtime_.radius,
                                                           omni::environment::kSunRadiusM)) > 0;
  for (auto &device : devices_) {
    if (device.code == hardware::SENSOR_MAGNETOMETER)
      device.reference = field;
    else if (device.code == hardware::SENSOR_COARSE_SUN_SENSOR ||
             device.code == hardware::SENSOR_FINE_SUN_SENSOR)
      device.reference = sun;
    else if (device.code == hardware::SENSOR_FINE_EARTH_SENSOR)
      device.reference = -pos;
  }
  std::optional<est::ProcessInputs> inputs;
  if (process_) {
    const bool use_thrusters = (process_->flags & est::kThruster) != 0;
    const ModelSatellite *hardware = model_of(estimator_);
    const auto advance = [&](const Vector &y, double end_time, Vector commands,
                             const std::vector<bool> &enabled) {
      const auto n_w = runtime_.requested_wheel().size();
      Vector momentum = Vector::Zero(n_w);
      if (!wheel_sensors_.empty()) {
        // Intermediate changes are not sample times. Keep the earlier
        // reading there; the prediction then carries its own momentum on.
        // Use the selected estimator's own rotor model.
        const auto &speeds = end_time == time ? wheel_speeds_ : previous_speeds_;
        momentum = process_->wheel_inertias.cwiseProduct(speeds);
      } else {
        for (Eigen::Index i = 0; i < n_w && layout::BASE_SIZE + i < y.size(); ++i)
          momentum[i] = y[layout::BASE_SIZE + i];
      }
      // Earlier thruster boundaries carry the orbit available then. A change
      // on this tick uses the new fix with the previous commands.
      const est::orbit::Vector6 nav =
          end_time == time ? orbit : y.segment<6>(layout::POSITION).eval();
      auto env = estimator_environment(runtime_, nav, epoch_ + end_time / 86400.0, process_->flags);
      if (use_thrusters)
        env.segment<3>(14) =
            hardware ? thruster_torque(*hardware, enabled) : thruster_torque(runtime_, enabled);
      if (!uses_wheel_impulse() || n_w == 0)
        return process_->advance(env, std::move(commands), std::move(momentum));

      // The observed change already includes rotor acceleration and any
      // saturation. With rotor inertias zeroed in load_process_model, this
      // equivalent command applies the impulse once and advances momentum
      // linearly between the two samples at every RK4 stage.
      if (end_time > previous_time_)
        commands.head(n_w) = (previous_wheel_momenta_ - momentum) / (end_time - previous_time_);
      else
        commands.head(n_w).setZero();
      auto part = process_->advance(env, std::move(commands), momentum);
      // A newly switched model has no memory of the previous sample.
      part.momentum = previous_wheel_momenta_;
      previous_wheel_momenta_ = std::move(momentum);
      return part;
    };
    // Predict only at changes inside this interval. The regular update below
    // handles the final segment and the only measurement at this tick.
    for (auto &boundary : actuator_boundaries_) {
      if (!boundary.applies(use_thrusters))
        continue;
      auto part =
          advance(boundary.state, boundary.time, std::move(boundary.commands), boundary.enabled);
      if (boundary.time == time) {
        inputs.emplace(std::move(part));
        break;
      }
      const double span = boundary.time - previous_time_;
      const Eigen::Vector3d rate = augmented ? aug_estimate_.rate : estimate_.rate;
      predict_interval(span, part);
      if (!wheel_sensors_.empty())
        process_->carry_momentum(part, span,
                                 (augmented ? aug_estimate_.rate : estimate_.rate) - rate);
      previous_time_ = boundary.time;
    }
    if (!inputs)
      inputs.emplace(advance(state, time, held_commands(runtime_), runtime_.thruster_enabled));
  }
  const est::ProcessModel *model = process_ ? &*process_ : nullptr;
  const est::ProcessInputs *process_inputs = inputs ? &*inputs : nullptr;
  if (augmented) {
    if (inputs)
      predict_augmented_interval(time - previous_time_, *inputs);
    // In constant-rate mode update_sample also handles the prediction.
    const double dt = inputs ? 0.0 : time - previous_time_;
    const Eigen::Vector3d applied_torque = Eigen::Vector3d::Zero();
    const Eigen::Vector3d wheel_momentum = Eigen::Vector3d::Zero();
    if (aug_mekf_) {
      est::AugmentedAttitudeMEKF::update_sample(aug_estimate_, estimator_->acceleration_psd,
                                                aug_config_, applied_torque, wheel_momentum, field,
                                                dt, state, readings_, devices_, scratch_, 0);
    } else if (aug_ukf_) {
      est::AugmentedAttitudeUKF::update_sample(
          aug_estimate_, estimator_->acceleration_psd, aug_config_, applied_torque, wheel_momentum,
          field, dt, state, readings_, devices_, scratch_, 0, aug_ukf_->alpha, aug_ukf_->beta,
          aug_ukf_->kappa, aug_ukf_->fine_sensor_underweighting);
    } else {
      est::AugmentedAttitudeSRUKF::update_with_factor(
          aug_estimate_, estimator_->acceleration_psd, aug_config_, applied_torque, wheel_momentum,
          field, dt, state, readings_, devices_, scratch_, 0, aug_srukf_->alpha, aug_srukf_->beta,
          aug_srukf_->kappa, aug_srukf_->fine_sensor_underweighting, &augmented_factor_);
    }
    estimate_.quaternion = aug_estimate_.quaternion;
    estimate_.rate = aug_estimate_.rate;
    estimate_.covariance = aug_estimate_.covariance;
  } else if (ekf_)
    est::AttitudeEKF::update_sample(estimate_, estimator_->acceleration_psd, time - previous_time_,
                                    state, readings_, devices_, scratch_, 0, model, process_inputs);
  else if (ukf_)
    est::AttitudeSequentialUKF::update_sample(
        estimate_, estimator_->acceleration_psd, time - previous_time_, state, readings_, devices_,
        diagnostics(), 0, ukf_->alpha, ukf_->beta, ukf_->kappa, ukf_->fine_sensor_underweighting,
        no_reading_update, sun_lit, model, process_inputs);
  else if (batched_ukf_)
    diagnostics().update_sample(estimate_, estimator_->acceleration_psd, time - previous_time_,
                                state, readings_, devices_, 0, batched_ukf_->alpha,
                                batched_ukf_->beta, batched_ukf_->kappa, model, process_inputs);
  else if (srukf_)
    est::AttitudeSequentialSRUKF::update_sample(
        estimate_, estimator_->acceleration_psd, time - previous_time_, state, readings_, devices_,
        diagnostics(), 0, srukf_->alpha, srukf_->beta, srukf_->kappa,
        srukf_->fine_sensor_underweighting, no_reading_update, sun_lit, model, process_inputs);
  else if (quest_ || triad_ || request_) {
    // The gyro can supply a rate even when attitude is unobservable.
    Eigen::Vector3d observed_rate;
    gyro_valid_ = est::determination_rate(readings_, devices_, observed_rate);
    // One weight per ADCS sensor (validated in switch_estimator); empty
    // weights count as 1.0 for every sensor.
    const Eigen::VectorXd det_weights = (quest_ && quest_->weights.has_value()) ? *quest_->weights
                                        : (request_ && request_->weights.has_value())
                                            ? *request_->weights
                                            : Eigen::VectorXd();
    if (request_)
      est::step_request(estimate_.quaternion, estimate_.rate, estimate_.covariance, request_memory_,
                        request_->rho, time - previous_time_, readings_, devices_, field, sun, -pos,
                        det_weights);
    else
      est::step_determination(quest_ ? 9 : 10, estimate_.quaternion, estimate_.rate,
                              estimate_.covariance, readings_, devices_, field, sun, -pos,
                              det_weights);
    if (auto it = scratch_.find("estimated_attitude"); it != scratch_.end())
      it->second.row(0) = estimate_.quaternion.transpose();
    if (auto it = scratch_.find("estimated_rate"); it != scratch_.end()) {
      if (gyro_valid_)
        it->second.row(0) = estimate_.rate.transpose();
      else
        it->second.row(0).setConstant(std::numeric_limits<double>::quiet_NaN());
    }
    if (auto it = scratch_.find("estimated_covariance"); it != scratch_.end())
      it->second.row(0) = Eigen::Map<const Eigen::RowVectorXd>(estimate_.covariance.data(),
                                                               estimate_.covariance.size());
    if (auto it = scratch_.find("estimated_attitude_covariance"); it != scratch_.end()) {
      const Eigen::Matrix3d p_att = estimate_.covariance.topLeftCorner<3, 3>();
      it->second.row(0) = Eigen::Map<const Eigen::RowVectorXd>(p_att.data(), 9);
    }
    if (auto it = scratch_.find("estimated_rate_covariance"); it != scratch_.end()) {
      const Eigen::Matrix3d p_rate = estimate_.covariance.block<3, 3>(3, 3);
      it->second.row(0) = Eigen::Map<const Eigen::RowVectorXd>(p_rate.data(), 9);
    }
  } else
    est::AttitudeMEKF::update_sample(estimate_, estimator_->acceleration_psd, time - previous_time_,
                                     state, readings_, devices_, scratch_, 0, model,
                                     process_inputs);
  check_solution();
  if (pos.allFinite() && !expected_missing_.empty() && estimator_valid())
    count_missing_expected_readings(pos, sun);
}

void SimulationSampler::update_orbit(double time) {
  std::vector<est::orbit::OrbitMeasurement> measurements;
  measurements.reserve(gnss_devices_.size());
  const auto gnss_field = scratch_.find("gnss_reading");
  for (const auto &device : gnss_devices_) {
    est::orbit::OrbitMeasurement m{
        est::orbit::Vector6::Constant(std::numeric_limits<double>::quiet_NaN()), device.noise};
    if (device.enabled && gnss_field != scratch_.end())
      m.value = gnss_field->second.row(0).segment(device.offset, 6).transpose();
    measurements.push_back(m);
  }
  const double dt = orbit_estimate_.predicted ? time - orbit_previous_time_ : 0.0;
  est::orbit::orbit_update(orbit_estimator_->kind(), orbit_estimate_,
                           orbit_estimator_->process_noise, orbit_estimator_->gravity_degree,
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
Eigen::Matrix<double, 6, 1> SimulationSampler::orbit_reference(const Vector &state) const {
  if (orbit_estimator_ && use_estimated_orbit_ && orbit_estimate_.valid)
    return orbit_estimate_.state();
  if (missing_orbit())
    return est::orbit::Vector6::Constant(std::numeric_limits<double>::quiet_NaN());
  return state.segment<6>(layout::POSITION);
}
void SimulationSampler::require_controller_orbit(int mode) const {
  if (orbit_estimator_ && use_estimated_orbit_ && !orbit_estimate_.valid) {
    std::ostringstream error;
    error << "Controller goal requires an orbit estimate before the first GNSS fix"
          << " (satellite " << satellite_index_ << ", ADCS mode " << mode
          << ", t=" << orbit_previous_time_ << " s). Enable GNSS or supply an OrbitEKF prior.";
    throw std::invalid_argument(error.str());
  }
}

Vector SimulationSampler::goal_state(const Vector &state) const {
  Vector out = state;
  out.segment<6>(layout::POSITION) = orbit_reference(state);
  return out;
}
void SimulationSampler::record(Eigen::Index row) {
  // A narrower active estimator (a smaller covariance) fills the first
  // columns; the rest stay NaN.
  for (const auto &[name, values] : scratch_) {
    auto &out = output.at(name);
    out.row(row).head(values.cols()) = values.row(0);
    if (out.cols() > values.cols())
      out.row(row)
          .tail(out.cols() - values.cols())
          .setConstant(std::numeric_limits<double>::quiet_NaN());
  }
}
void SimulationSampler::validate_estimator(const est::AttitudeEstimator *candidate) const {
  const auto *quest = dynamic_cast<const est::AttitudeQUEST *>(candidate);
  const auto *request = dynamic_cast<const est::AttitudeREQUEST *>(candidate);
  const std::optional<Eigen::VectorXd> *held = quest     ? &quest->weights
                                               : request ? &request->weights
                                                         : nullptr;
  if (held && held->has_value() && static_cast<std::size_t>((*held)->size()) != sensor_count_) {
    throw std::invalid_argument(std::string(quest ? "AttitudeQUEST" : "AttitudeREQUEST") +
                                " weights in a simulation need one weight per ADCS sensor (" +
                                std::to_string(sensor_count_) + "), got " +
                                std::to_string((*held)->size()));
  }
}

void SimulationSampler::switch_estimator(const est::AttitudeEstimator *new_estimator, bool reset) {
  // The first estimator loaded takes its own prior. Later switches carry
  // the live estimate; the attitude and rate are held through modes without
  // an estimator.
  const bool first_load = !loaded_;
  const bool source_none = (estimator_ == nullptr);
  const bool source_determination = quest_ != nullptr || triad_ != nullptr || request_ != nullptr;
  // The live estimate of the previous estimator, in the carrier format.
  const bool source_augmented = aug_mekf_ || aug_ukf_ || aug_srukf_;
  const bool source_full = ekf_;
  const est::AugmentedConfig source_config = aug_config_;
  est::AugmentedState source{estimate_.quaternion, estimate_.rate,
                             source_augmented ? aug_estimate_.aug_state : Eigen::VectorXd(),
                             estimate_.covariance};
  const bool failed = estimator_failed();
  if (!new_estimator && prediction_gap_)
    loaded_ = false; // No valid held mean to carry through a disabled mode.
  if (first_load || reset || failed || !new_estimator)
    prediction_gap_.reset();
  const bool carry_rate = (!source_determination && !source_none) || gyro_valid_;
  estimator_ = new_estimator;
  // Across a disabled mode keep the held rate's availability for the next switch.
  gyro_valid_ = !estimator_ && carry_rate;
  if (!estimator_) {
    if (!failed)
      health_ = Health::Valid;
    process_.reset();
    ekf_ = false;
    ukf_ = nullptr;
    batched_ukf_ = nullptr;
    srukf_ = nullptr;
    aug_mekf_ = nullptr;
    aug_ukf_ = nullptr;
    aug_srukf_ = nullptr;
    quest_ = nullptr;
    triad_ = nullptr;
    request_ = nullptr;
    return;
  }
  // A disabled interval neither resets nor replaces a failed filter.
  if (!reset && estimator_ == blocked_estimator_)
    return;
  blocked_estimator_ = nullptr;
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
  request_ = dynamic_cast<const est::AttitudeREQUEST *>(estimator_);
  // A REQUEST memory starts empty whenever an estimator is loaded.
  request_memory_.setZero();
  if (!ekf_ && !ukf_ && !batched_ukf_ && !srukf_ && !aug_mekf_ && !aug_ukf_ && !aug_srukf_ &&
      !quest_ && !triad_ && !request_ && !dynamic_cast<const est::AttitudeMEKF *>(estimator_)) {
    throw std::invalid_argument("unsupported native attitude estimator");
  }
  load_devices(estimator_);
  const bool augmented = aug_mekf_ || aug_ukf_ || aug_srukf_;
  const est::State prior = estimator_->prepare();
  est::AugmentedState target{prior.quaternion, prior.rate, Eigen::VectorXd(), prior.covariance};
  if (augmented) {
    const Eigen::Matrix3d &inertia = inertia_of(estimator_);
    aug_config_ = aug_mekf_  ? aug_mekf_->build_augmented_config(devices_, inertia)
                  : aug_ukf_ ? aug_ukf_->build_augmented_config(devices_, inertia)
                             : aug_srukf_->build_augmented_config(devices_, inertia);
    target.aug_state = aug_config_.aug_state;
  }
  load_process_model(estimator_);
  if (augmented && process_) {
    if (aug_config_.aug_meta.estimate_residual_dipole == 1) {
      ensure_magnetic_model();
      process_->flags |= est::kResidualDipole;
    }
  }
  // A disabled mode cannot acknowledge a fault. Load a replacement
  // from its prior and keep the latch until the first validated update.
  health_ = failed                           ? Health::Lost
            : (quest_ || triad_ || request_) ? Health::Acquiring
                                             : Health::Valid;
  if (!first_load && !reset && !failed) {
    if (!carry_rate)
      source.rate = target.rate;
    if (source_none || quest_ || triad_ || request_) {
      // After a mode without an estimator the held attitude and rate carry
      // and the covariance is the prior. A determination (QUEST, TRIAD or
      // REQUEST) takes the attitude and rate only: it writes its own
      // attitude covariance every tick.
      est::set_held_mean(target, ekf_, source.quaternion, source.rate);
    } else {
      // A determination knows no rate covariance (its rate block is a
      // placeholder), so that block keeps the new estimator's prior.
      if (source_determination && source.covariance.rows() >= 6) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        source.covariance.middleRows(3, 3).setConstant(nan);
        source.covariance.middleCols(3, 3).setConstant(nan);
      }
      // The live estimate carries over through named blocks.
      est::carry_estimate(source, source_full, source_augmented ? &source_config : nullptr, target,
                          ekf_, augmented ? &aug_config_ : nullptr);
    }
  }
  loaded_ = true;
  estimate_ = {target.quaternion, target.rate, target.covariance};
  augmented_factor_.resize(0, 0);
  aug_estimate_ = target;
  if (!output_widths_.empty())
    allocate_estimator_fields();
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
