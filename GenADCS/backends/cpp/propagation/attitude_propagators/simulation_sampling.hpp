#pragma once
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/batched_ukf_diagnostics.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_determination.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_ekf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_srukf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_ukf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_mekf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_srukf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_ukf.hpp"
#include "../../hardware/ADCS_subsystem/estimator/orbit_estimator/base.hpp"
#include "../coupled_propagators/sensor_sampling.hpp"
#include <map>
#include <optional>

namespace omni::propagation {
// A fine Sun or Earth sensor reading is expected when the estimate puts the
// target inside the field of view by this many predicted standard deviations.
inline constexpr double EXPECTED_READING_MARGIN_SIGMA = 3.0;
/// Hardware the flight software assumes when it differs from the plant (a
/// "model satellite"). It lists the same devices as the plant, in the same
/// order; only their parameters and the inertia may differ.
struct ModelSatellite {
  /// One per plant sensor: mounting, misalignment, bias, noise and limits.
  std::vector<omni::hardware::Sensor> sensors;
  /// Total inertia, rotors included (kg m^2).
  Eigen::Matrix3d inertia = Eigen::Matrix3d::Identity();
  /// Wheel spin axes (one row each), rotor inertias, torque and momentum limits.
  Eigen::MatrixXd wheel_axes;
  Eigen::VectorXd wheel_inertias, wheel_max_torque, wheel_max_momentum;
  /// Magnetorquer axes (one row each) and dipole limits.
  Eigen::MatrixXd mtq_axes;
  Eigen::VectorXd mtq_max_dipole;
  /// Panel geometry and optical and drag coefficients used in prediction.
  Eigen::MatrixXd normals, arms, optical_coefficients;
  Eigen::VectorXd areas, drag_coefficients;
  std::optional<Eigen::Vector3d> residual_dipole;
  Eigen::MatrixXd thruster_axes, thruster_arms;
  Eigen::VectorXd thruster_thrust;
  /// Inertia without the wheel rotors' spin-axis inertia.
  Eigen::Matrix3d bus_inertia() const;
};
/// The model satellite each estimator of a run assumes, by estimator object.
/// Every estimator owns its model; one without an entry assumes the plant.
using EstimatorModels =
    std::map<const omni::hardware::estimator::AttitudeEstimator *,
             ModelSatellite>;

// One assumed noise factor per GNSS receiver in plant order.
using GNSSNoiseFactors = std::vector<omni::hardware::sensors::GNSS::M6>;

// Owned by one simulation. No Python objects or callbacks enter this runtime.
/// Per-simulation sensor sampler and attitude estimator runner.
class SimulationSampler {
public:
  // `mode_estimators` are the other estimators the run may switch to (the
  // ADCS modes'); the recorded columns fit all of them. `models` (optional)
  // gives estimators their own model satellite: its sensor models, nominal
  // inertia and actuator axes. The plant sensors always sample the truth.
  SimulationSampler(
      Runtime &runtime, std::vector<omni::hardware::Sensor> sensors,
      const omni::hardware::estimator::AttitudeEstimator *estimator, double epoch,
      std::uint64_t seed, std::set<std::string> fields,
      std::vector<const omni::hardware::estimator::AttitudeEstimator *> mode_estimators = {},
      const omni::hardware::estimator::orbit::OrbitEstimator *orbit_estimator = nullptr,
      bool use_estimated_orbit = true, const EstimatorModels *models = nullptr,
      const GNSSNoiseFactors *gnss_model = nullptr, double sensor_period = 0.0);
  void allocate(Eigen::Index rows);
  void sample(const Vector &state, double time, std::uint64_t tick, int mode = 0);
  void record(Eigen::Index row);
  void set_sensor_enabled(const std::vector<bool> &enabled);
  void set_ignore_thruster_force(bool ignore) { sensors_.set_ignore_thruster_force(ignore); }
  // Close a held-torque interval before an actuator mask takes effect.
  void remember_actuator_switch(const Vector &state, double time, const std::vector<bool> &wheels,
                                const std::vector<bool> &rods, const std::vector<bool> &thrusters);
  const Eigen::VectorXd &readings() const { return readings_; }
  /// Latest signed encoder readings (rad/s), unavailable before the first sample.
  const Vector &wheel_speeds() const { return wheel_speeds_; }
  void set_estimator_recovery(bool enabled) { recover_ = enabled; }
  void set_satellite_index(std::size_t index) { satellite_index_ = index; }
  bool rate_available() const {
    return !estimator_failed() &&
           ((quest_ || triad_ || request_) ? gyro_valid_ : estimator_valid());
  }
  bool estimator_valid() const { return health_ == Health::Valid; }
  bool estimator_blocked() const { return health_ == Health::Blocked; }
  bool estimator_failed() const { return health_ == Health::Lost || health_ == Health::Blocked; }
  bool has_estimator() const { return estimator_ != nullptr; }
  const omni::hardware::estimator::State &estimate() const { return estimate_; }
  /// A requested estimate has no implicit fallback before the first fix.
  bool missing_orbit() const {
    return runtime_.onboard_inputs && !runtime_.onboard_inputs->ideal_orbit &&
           (!orbit_estimator_ || !orbit_estimate_.valid);
  }
  Eigen::Matrix<double, 6, 1> orbit_reference(const Vector &state) const;
  /// Call after sampling, only for a controller that needs an orbit.
  void require_controller_orbit(int mode) const;
  /// `state` with [7:13] replaced by orbit_reference(state).
  Vector goal_state(const Vector &state) const;
  bool has_orbit_estimator() const { return orbit_estimator_ != nullptr; }
  const omni::hardware::estimator::orbit::OrbitEstimate &orbit_estimate() const {
    return orbit_estimate_;
  }
  // Make `estimator` the live one. It starts from its prior; unless `reset`
  // is set or no estimator ran before, the live estimate is carried into it
  // through named blocks (estimator::carry_estimate).
  void switch_estimator(const omni::hardware::estimator::AttitudeEstimator *estimator,
                        bool reset = false);
  // Throws std::invalid_argument when ``estimator`` cannot run on this
  // sampler's sensors (AttitudeQUEST weights need one entry per sensor).
  void validate_estimator(
      const omni::hardware::estimator::AttitudeEstimator *estimator) const;
  SampleRows output;

private:
  // A determination can retry after losing a solution. A numerically
  // corrupted filter must wait for a fresh prior before it can run again.
  enum class Health { Valid, Acquiring, Lost, Blocked };
  Health health_ = Health::Valid;
  bool gyro_valid_ = false;
  bool recover_ = false;
  std::size_t satellite_index_ = 0;
  bool missing_attitude_orbit(double time) const;
  bool prediction_inhibited(double time);
  void update_attitude(const Vector &state, double time);
  void check_solution();
  const char *estimator_name() const;

  Runtime &runtime_;
  double epoch_;
  SensorSampler sensors_;
  std::vector<omni::hardware::sensors::WheelSpeedSensor> wheel_sensors_;
  std::uint64_t seed_;
  double sensor_period_;
  Vector wheel_speeds_, previous_speeds_;
  void sample_wheels(const Vector &state, double time, std::uint64_t tick);
  const omni::hardware::estimator::AttitudeEstimator *estimator_;
  // Identity survives modes with no estimator and aliases of the failed filter.
  const omni::hardware::estimator::AttitudeEstimator *blocked_estimator_ = nullptr;
  bool ekf_ = false;
  const omni::hardware::estimator::AttitudeSequentialUKF *ukf_ = nullptr;
  const omni::hardware::estimator::AttitudeBatchedUKF *batched_ukf_ = nullptr;
  const omni::hardware::estimator::AttitudeSequentialSRUKF *srukf_ = nullptr;
  const omni::hardware::estimator::AugmentedAttitudeMEKF *aug_mekf_ = nullptr;
  const omni::hardware::estimator::AugmentedAttitudeUKF *aug_ukf_ = nullptr;
  const omni::hardware::estimator::AugmentedAttitudeSRUKF *aug_srukf_ = nullptr;
  const omni::hardware::estimator::AttitudeQUEST *quest_ = nullptr;
  const omni::hardware::estimator::AttitudeTRIAD *triad_ = nullptr;
  const omni::hardware::estimator::AttitudeREQUEST *request_ = nullptr;
  // REQUEST memory of the live estimator; empty whenever one is loaded.
  Eigen::VectorXd request_memory_ = Eigen::VectorXd::Zero(
      omni::hardware::estimator::REQUEST_MEMORY_SIZE);
  omni::hardware::estimator::State estimate_;
  /// Dynamics model of the live filter, built from that estimator's own
  /// options when it is loaded; empty keeps constant-rate prediction.
  std::optional<omni::hardware::estimator::ProcessModel> process_;
  struct ActuatorBoundary {
    double time;
    Vector state;
    Vector commands;
    std::vector<bool> enabled;
    bool command_cut;
    bool applies(bool use_thrusters) const { return command_cut || use_thrusters; }
  };
  // Only changes since the last estimator tick. The filter selected at the
  // next tick decides whether to replay these prediction intervals.
  bool tracks_thrusters_ = false;
  std::vector<ActuatorBoundary> actuator_boundaries_;
  // A navigation gap can be replayed as one continuous hold. Never
  // reconstruct an interior change of inputs from a later fix.
  struct PredictionGap {
    double start;
    Vector commands;
    std::vector<bool> thrusters;
    Vector wheel_momenta;
    bool history_lost = false;
  };
  std::optional<PredictionGap> prediction_gap_;
  bool attitude_started_ = false; // Run-wide, including across mode switches.
  bool uses_wheel_impulse() const;
  void predict_augmented_interval(
      double dt, const omni::hardware::estimator::ProcessInputs &inputs);
  void predict_interval(double dt,
                        const omni::hardware::estimator::ProcessInputs &inputs);
  void ensure_process_environment(
      const omni::hardware::estimator::AttitudeEstimator *candidate);
  void load_process_model(
      const omni::hardware::estimator::AttitudeEstimator *candidate);
  omni::hardware::estimator::AugmentedConfig aug_config_;
  omni::hardware::estimator::AugmentedState aug_estimate_;
  // Owned by this sampler only. Never transfer a factor to a new prior.
  Eigen::MatrixXd augmented_factor_;
  double previous_time_ = 0.0;
  // Relative momentum per wheel at the last sensor tick, before projection.
  Eigen::VectorXd previous_wheel_momenta_;
  // Measurement models of the live estimator: its own model satellite's
  // sensors, or the plant's. Enable flags always follow the plant.
  std::vector<omni::hardware::estimator::Sensor> devices_;
  // The plant's sensors as an estimator without a model sees them, and each
  // model's (same order, offsets and sensor indices).
  std::vector<omni::hardware::estimator::Sensor> plant_devices_;
  std::map<const omni::hardware::estimator::AttitudeEstimator *,
           std::vector<omni::hardware::estimator::Sensor>>
      model_devices_;
  EstimatorModels models_;
  // Sensor models, nominal inertia and actuator axes `candidate` assumes.
  const ModelSatellite *model_of(
      const omni::hardware::estimator::AttitudeEstimator *candidate) const;
  const std::vector<omni::hardware::estimator::Sensor> &devices_of(
      const omni::hardware::estimator::AttitudeEstimator *candidate) const;
  const Eigen::Matrix3d &inertia_of(
      const omni::hardware::estimator::AttitudeEstimator *candidate) const;
  // Load `candidate`'s measurement models, keeping the live enable flags.
  void load_devices(
      const omni::hardware::estimator::AttitudeEstimator *candidate);
  struct Reading {
    std::string field;
    int offset;
    int width;
  };
  std::vector<Reading> reading_layout_;
  Eigen::VectorXd readings_;
  SampleRows scratch_;
  // A copied sampler has its own scratch matrices. Bind to those on first use.
  struct DiagnosticsCache {
    std::optional<omni::hardware::estimator::detail::BatchedUKFDiagnostics> view;
    DiagnosticsCache() = default;
    DiagnosticsCache([[maybe_unused]] const DiagnosticsCache &other) noexcept {}
    DiagnosticsCache(DiagnosticsCache &&other) noexcept {
      other.view.reset();
    }
    // Assignment by value also clears the source view on a move.
    DiagnosticsCache &operator=([[maybe_unused]] DiagnosticsCache other) noexcept {
      view.reset();
      return *this;
    }
  } diagnostics_;
  // The fields of scratch_ for the UKF and SRUKF filters.
  const omni::hardware::estimator::detail::BatchedUKFDiagnostics &diagnostics();
  std::size_t sensor_count_ = 0;
  // Whether an estimator state has been loaded; it survives switches to
  // modes without an estimator.
  bool loaded_ = false;
  // Estimator diagnostic fields of the run and their recorded widths (the
  // widest over every estimator the run may switch to).
  std::set<std::string> est_fields_;
  std::map<std::string, Eigen::Index> output_widths_;
  bool any_augmented_ = false;
  void allocate_estimator_fields();
  void ensure_magnetic_model();
  // Consecutive ticks on which each fine Sun or Earth sensor gave no reading
  // although the estimate, after that tick's update, expected one; empty when
  // not recorded. The estimate itself is not changed.
  std::vector<double> expected_missing_;
  // Updates each sensor lost since the start of the run because a filter could
  // not use its reading. The filters count through est::Sensor::skipped, which
  // each update points here, so a copied sampler keeps its own counts.
  std::vector<double> skipped_;
  bool any_skipped() const;
  void report_first_skip(double time) const;
  void count_missing_expected_readings(const Eigen::Vector3d &pos,
                                       const Eigen::Vector3d &sun);
  struct GNSSDevice {
    int sensor_index;
    int offset;
    bool enabled;
    omni::hardware::estimator::orbit::Matrix6 noise;
  };
  const omni::hardware::estimator::orbit::OrbitEstimator *orbit_estimator_ =
      nullptr;
  bool use_estimated_orbit_ = true;
  omni::hardware::estimator::orbit::OrbitEstimate orbit_estimate_;
  std::vector<GNSSDevice> gnss_devices_;
  double orbit_previous_time_ = 0.0;
  void update_orbit(double time);
};
} // namespace omni::propagation
