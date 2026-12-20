#pragma once

#include "coupled_propagators/_coupled_dynamics.hpp"
#include "coupled_propagators/integrate.hpp"
#include "attitude_propagators/simulation_sampling.hpp"
#include "control_loop.hpp"
#include "orbital_propagators/sgp4_orbit_propagator.hpp"
#include <Eigen/Dense>
#include <functional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace omni::propagation {
/// Trajectory pair of elapsed times (s) and state matrix (rows x state_dim).
using SeparateTrajectory = std::pair<std::vector<double>, Eigen::MatrixXd>;
/// Progress callback invoked with completed step count.
using SeparateProgress = std::function<void(std::size_t steps_advanced)>;

/// Function that writes progress text.
using ProgressWriter = void (*)(const std::string &);
/// Set where progress text goes. The Python module sends it to sys.stderr.
void set_progress_writer(ProgressWriter writer);
/// Write progress text, to the process's stderr unless a writer is set.
void write_progress(const std::string &text);
/// Write a progress line over the previous one.
void write_progress_line(const std::string &label, std::size_t completed, std::size_t total,
                         double seconds);

/// Throw std::invalid_argument if the runtime holds zonal gravity terms, a drag,
/// SRP or third-body force, or a thruster with non-zero thrust. The split
/// solver flies a two-body Keplerian orbit and would drop them. With
/// ignore_thruster_force, thrusters are accepted: their torque acts on the
/// attitude and their force is not applied to the orbit.
void require_two_body_orbit(const Runtime &runtime,
                            bool ignore_thruster_force = false);

/// Integrate separate Keplerian orbit and reference attitude trajectory.
SeparateTrajectory integrate_separate_reference(
    const Eigen::VectorXd &initial, double mu, double initial_julian_date,
    double dt, double tf, int record_every, const std::string &mode,
    const SeparateProgress &progress = {},
    const SignalCheck &check_signal = {});

/// Reject orbit forces that SGP4 cannot apply (it has its own WGS-72 J2-J4
/// gravity and B* drag; a drag force or torque is the B* source). With
/// ignore_thruster_force, thrusters are accepted as in require_two_body_orbit.
void require_sgp4_orbit(const Runtime &runtime,
                        bool ignore_thruster_force = false);

/// Integrate uncoupled orbit and attitude (reference or RK4) with optional sampling and control loop.
/// With @p sgp4 the orbit is SGP4 at the absolute time of every stage and
/// the initial orbit is replaced by SGP4 at the initial epoch; otherwise it
/// is the Keplerian two-body step with @p mu.
/// @p sgp4_residual_s restores signed seconds lost when rounding the initial
/// Julian date. Only the SGP4 orbit uses it, never the simulation clock.
SeparateTrajectory integrate_uncoupled(
    const Eigen::VectorXd &initial, double mu, double initial_julian_date,
    double dt, double tf, int record_every, const std::string &mode,
    const SeparateProgress &progress, Runtime *runtime,
    SimulationSampler *sampler = nullptr, int sensor_every = 1,
    ControlLoopContext *ctrl_ctx = nullptr, bool ignore_thruster_force = false,
    const Sgp4Record *sgp4 = nullptr,
    const SignalCheck &check_signal = {}, double sgp4_residual_s = 0.0);

/// Integrate separate Keplerian orbit and RK4 attitude dynamics.
SeparateTrajectory integrate_separate_rk4(
    const Eigen::VectorXd &initial, double mu, double initial_julian_date,
    double dt, double tf, int record_every, Runtime &runtime,
    const SeparateProgress &progress = {}, SimulationSampler *sampler = nullptr,
    int sensor_every = 1, ControlLoopContext *ctrl_ctx = nullptr,
    const SignalCheck &check_signal = {});
/// Full simulation output: elapsed times, state matrix, and sampled sensor/control rows.
using SeparateSimulation = std::tuple<std::vector<double>, Eigen::MatrixXd, SampleRows>;
/// Run an uncoupled simulation with sensors, estimator, and optional control loop.
SeparateSimulation simulate_uncoupled(
    const Eigen::VectorXd &initial, double mu, double epoch, double dt, double tf,
    int record_every, Runtime &runtime, std::vector<omni::hardware::Sensor> sensors,
    const omni::hardware::estimator::AttitudeEstimator *estimator,
    int sensor_every, std::uint64_t seed, std::set<std::string> fields,
    const std::string &attitude_mode,
    bool progress = false, std::size_t chunk_steps = 500,
    ControlLoopContext *ctrl_ctx = nullptr, bool ignore_thruster_force = false,
    const Sgp4Record *sgp4 = nullptr,
    const omni::hardware::estimator::orbit::OrbitEstimator *orbit_estimator =
        nullptr,
    bool use_estimated_orbit = true,
    const SignalCheck &check_signal = {}, double sgp4_residual_s = 0.0);
/// Run a coupled 6-DOF simulation (RK4 or adaptive DOP853) with sensors, estimator, and optional control loop.
SeparateSimulation simulate_coupled(
    const Eigen::VectorXd &initial, double epoch, double dt, double tf,
    int record_every, Runtime &runtime, std::vector<omni::hardware::Sensor> sensors,
    const omni::hardware::estimator::AttitudeEstimator *estimator,
    int sensor_every, std::uint64_t seed, std::set<std::string> fields,
    bool adaptive, double rtol, Vector atol, double max_step, double min_step,
    bool progress, std::size_t chunk_steps,
    ControlLoopContext *ctrl_ctx = nullptr,
    const omni::hardware::estimator::orbit::OrbitEstimator *orbit_estimator =
        nullptr,
    bool use_estimated_orbit = true,
    const SignalCheck &check_signal = {});
/// Per-satellite configuration for synchronous constellation propagation.
struct ConstellationMember {
  Eigen::VectorXd initial;
  Runtime runtime;
  std::vector<omni::hardware::Sensor> sensors;
  const omni::hardware::estimator::AttitudeEstimator *estimator = nullptr;
  int sensor_every = 0;
  std::uint64_t seed = 0;
  ControlLoopContext *ctrl_ctx = nullptr;
  const omni::hardware::estimator::orbit::OrbitEstimator *orbit_estimator =
      nullptr;
  bool use_estimated_orbit = true;
};
/// Run a coupled RK4 constellation. Members are independent and run on up to
/// @p threads threads; the results do not depend on that number.
std::vector<SeparateSimulation>
simulate_constellation_coupled(std::vector<ConstellationMember> &members, double epoch, double dt,
                               double tf, int record_every, std::set<std::string> fields,
                               bool progress = false, std::size_t chunk_steps = 500,
                               const SignalCheck &check_signal = {}, std::size_t threads = 1);
/// Indices of the rows that end a whole step k = round(t / dt) with k a multiple of every.
std::vector<Eigen::Index> recorded_rows(const Eigen::VectorXd &times, double dt,
                                        int every);
} // namespace omni::propagation
