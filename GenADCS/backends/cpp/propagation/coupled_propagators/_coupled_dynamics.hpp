#pragma once
#include "../../dynamics/drag_model/sentman.hpp"
#include "../../environment/atmosphere/SMAD/smad.hpp"
#include "../../environment/atmosphere/space_weather/space_weather.hpp"
#include "../../environment/native_models.hpp"
#include "../../hardware/ADCS_subsystem/runtime_codes.hpp"
#include "../../hardware/ADCS_subsystem/sensors/wheel_speed.hpp"
#include <Eigen/Dense>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
namespace omni::environment {
class StarCatalogue;
}
namespace omni::propagation {
using Vector = Eigen::VectorXd;
// Populated during serial setup. Share a kernel only among members of this
// constellation that requested the same file.
class EphemerisCache {
public:
  std::shared_ptr<const omni::environment::DE421>
  get(const std::filesystem::path &path = {});

private:
  std::map<std::filesystem::path,
           std::shared_ptr<const omni::environment::DE421>> models_;
};

// A missing policy preserves the legacy input selection for native callers.
struct OnboardInputs {
  bool ideal_attitude, ideal_rate, ideal_orbit, inhibit;
  std::size_t member;

  [[noreturn]] void missing(double time, const char *subsystem, const std::string &mode,
                            const std::string &reason) const;
};

struct Runtime {
  double mu = 0, radius = 0, mass = 1;
  /// First reading an attitude filter could not use in a run, as (sensor
  /// index, time). Recorded natively; the `*_py` layer raises the Python
  /// warning once after the loop.
  std::optional<std::pair<std::size_t, double>> first_skip;
  Eigen::Matrix3d inertia = Eigen::Matrix3d::Identity(),
                  inverse_inertia = Eigen::Matrix3d::Identity(),
                  inverse_bus_inertia = Eigen::Matrix3d::Identity();
  Eigen::VectorXd zonals, areas, drag_coefficients, wheel_inertias,
      wheel_commands, wheel_max_momentum, mtq_max_dipole, dipole_commands,
      thruster_thrust;
  // Keep the existing command storage for native callers. Telemetry and
  // the estimator read the controller requests before plant limits.
  Vector &requested_wheel() { return wheel_commands; }
  const Vector &requested_wheel() const { return wheel_commands; }
  Vector &requested_dipole() { return dipole_commands; }
  const Vector &requested_dipole() const { return dipole_commands; }

  // Held physical inputs when a model requests more than the plant can
  // deliver. Empty vectors mean the requests can be used directly.
  Eigen::VectorXd applied_wheel, applied_dipole;
  Eigen::MatrixXd normals, arms, optical_coefficients, wheel_axes, mtq_axes,
      thruster_axes, thruster_arms;
  std::vector<bool> thruster_enabled;
  // Drag model used by drag_force/drag_torque: Sentman when set, else
  // projected-area.
  bool sentman_force = false, sentman_torque = false;
  omni::dynamics::SentmanParameters sentman;
  Eigen::Vector3d dipole = Eigen::Vector3d::Zero();
  // Drag atmosphere: 1 NRLMSISE-00 (default), 2 tabulated SMAD (`smad`).
  int atmosphere_kind = hardware::ATMOSPHERE_NRLMSISE00;
  std::shared_ptr<const omni::environment::SMADAtmosphere> smad;
  bool drag_force = false, drag_torque = false, srp_force = false,
       srp_torque = false, gravity_gradient = false, residual_dipole = false,
       third_body = false, magnetic_include_static = false;
  int magnetic_kind = hardware::MAGNETIC_NONE;
  // NRLMSISE-00 indices; the default is the fixed 150/150/4 case.
  omni::environment::SpaceWeatherIndices space_weather;
  // Constant torques and body-fixed forces: noise-free sums, one noise row
  // per noisy model, and the body torque and body force held over the
  // current plant step (mutable so a const runtime can be refreshed).
  Eigen::Vector3d disturbance_torque_nominal = Eigen::Vector3d::Zero(),
                  disturbance_force_nominal = Eigen::Vector3d::Zero();
  std::vector<Eigen::Matrix3d> disturbance_factors;
  // Empty for covariance-only disturbances. Rows are mean, lower and upper.
  std::vector<Eigen::Matrix3d> disturbance_profiles;
  std::vector<Eigen::Vector3d> disturbance_arms;
  std::vector<bool> disturbance_is_force;
  std::vector<std::uint32_t> disturbance_streams;
  std::uint64_t disturbance_seed = 0;
  bool body_fixed_force = false;
  mutable Eigen::Vector3d disturbance_torque_b = Eigen::Vector3d::Zero(),
                          disturbance_force_b = Eigen::Vector3d::Zero();
  std::filesystem::path ephemeris_path;
  std::shared_ptr<const omni::environment::DE421> ephemeris;
  std::shared_ptr<EphemerisCache> constellation_ephemeris;
  std::shared_ptr<const omni::environment::DE421> load_ephemeris() const;
  std::shared_ptr<const omni::environment::StarCatalogue> star_catalogue;
  std::unique_ptr<omni::environment::IGRF14> igrf;
  std::unique_ptr<omni::environment::CHAOS8> chaos;
  std::unique_ptr<omni::environment::WMM> wmm;
  std::optional<OnboardInputs> onboard_inputs;
  // Empty for ideal/legacy wheel inputs. Otherwise one encoder per rotor.
  std::vector<omni::hardware::sensors::WheelSpeedSensor> wheel_speed_sensors;
  Runtime() = default;
  void initialize_models();
};
Vector derivative(const Vector &y, double jd, const Runtime &runtime);
/// Write the state derivative into @p dy, which must not be @p y. Does not
/// allocate once @p dy has the size of the state.
/// An RK4 trial supplies @p step_start to distinguish existing wheel stops.
void derivative(const Vector &y, double jd, const Runtime &runtime, Vector &dy,
                const Vector *step_start = nullptr, bool ignore_thruster_force = false);
void project(Vector &y, const Runtime &runtime);
/// Draw the constant-torque and body-fixed force noise for plant step @p tick
/// with the runtime's disturbance_seed. The held values stay fixed until the
/// next call, so every stage of the step sees the same draw. Without noisy
/// models nothing changes.
void refresh_body_disturbances(const Runtime &runtime, std::uint64_t tick);
} // namespace omni::propagation
