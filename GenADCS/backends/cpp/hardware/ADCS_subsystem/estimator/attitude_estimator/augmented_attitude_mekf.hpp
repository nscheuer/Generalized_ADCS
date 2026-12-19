#pragma once
#include "attitude_mekf.hpp"
#include "augmented_process.hpp"
#include "base.hpp"
#include <array>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace omni::hardware::estimator {

struct AugmentedState {
  Eigen::Vector4d quaternion;
  Eigen::Vector3d rate;
  Eigen::VectorXd aug_state;
  Eigen::MatrixXd covariance;
};

struct AugmentedConfig {
  Eigen::VectorXd aug_state;
  Eigen::VectorXd aug_psd;
  AugmentedLayout aug_meta{};
  Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> sensor_bias_map;
  Eigen::Matrix3d nominal_inertia = Eigen::Matrix3d::Identity();
};

/// Angular acceleration of the standalone augmented prediction:
/// J^-1 (applied + m x B_b + tau_aug - w x (J w + h)), with the estimated
/// inertia, dipole and torque when they are states.
Eigen::Vector3d omega_dot(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                          const Eigen::VectorXd &aug_state, const AugmentedLayout &aug_meta,
                          const Eigen::Matrix3d &nominal_inertia,
                          const Eigen::Vector3d &applied_torque,
                          const Eigen::Vector3d &wheel_momentum,
                          const Eigen::Vector3d &mag_field_i);
/// d omega_dot / d [dtheta, w, aug_state] (3 x (6 + n)), left attitude
/// error: attitude -J^-1 [m]x[B_b]x; rate J^-1([J w + h]x - [w]x J);
/// inertia J^-1(-E_k omega_dot - w x E_k w); dipole -J^-1 [B_b]x; torque
/// J^-1; sensor biases zero.
Eigen::MatrixXd
omega_dot_jacobian(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                   const Eigen::VectorXd &aug_state, const AugmentedLayout &aug_meta,
                   const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
                   const Eigen::Vector3d &wheel_momentum, const Eigen::Vector3d &mag_field_i);

/// The one-step RK4 of the standalone prediction, (q+, w+), and Phi (6 x
/// (6 + n)) = d[dtheta+, w+] / d[dtheta, w, aug_state] in the left error,
/// chained through the four stages with the renormalisation of each stage
/// quaternion: dq = G(q) dtheta at the start, dtheta+ = 4 G(q+)^T dq+ at the
/// end.
struct StandaloneTransition {
  Eigen::Vector4d quaternion;
  Eigen::Vector3d rate;
  Eigen::MatrixXd phi;
};
StandaloneTransition rk4_transition_state(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                          const Eigen::VectorXd &aug_state,
                                          const AugmentedLayout &aug_meta,
                                          const Eigen::Matrix3d &nominal_inertia,
                                          const Eigen::Vector3d &applied_torque,
                                          const Eigen::Vector3d &wheel_momentum,
                                          const Eigen::Vector3d &mag_field_i, double dt);

class AugmentedAttitudeMEKF : public AttitudeEstimator {
public:
  AugmentedAttitudeMEKF(
      Eigen::Vector4d quaternion, Eigen::Vector3d rate, Eigen::MatrixXd covariance,
      Eigen::Matrix3d acceleration_psd, bool sensor_bias_psd_is_scalar = true,
      double sensor_bias_psd_scalar = 0.0, Eigen::VectorXd sensor_bias_psd_vec = Eigen::VectorXd(),
      std::optional<Eigen::VectorXd> initial_sensor_bias = std::nullopt,
      bool estimate_inertia = false,
      std::optional<Eigen::Matrix<double, 6, 1>> initial_inertia = std::nullopt,
      Eigen::Matrix<double, 6, 1> inertia_psd = Eigen::Matrix<double, 6, 1>::Zero(),
      bool estimate_residual_dipole = false,
      std::optional<Eigen::Vector3d> initial_residual_dipole = std::nullopt,
      Eigen::Vector3d residual_dipole_psd = Eigen::Vector3d::Zero(),
      bool estimate_external_torque = false,
      std::optional<Eigen::Vector3d> initial_external_torque = std::nullopt,
      Eigen::Vector3d external_torque_psd = Eigen::Vector3d::Zero(),
      std::optional<Eigen::Matrix3d> inertia = std::nullopt, std::set<std::string> record = {},
      const std::string &propagation = "dynamics",
      std::vector<std::string> disturbance_torques = {},
      std::optional<Eigen::VectorXd> control_noise = std::nullopt);

  AugmentedConfig
  build_augmented_config(const std::vector<Sensor> &sensors = {},
                         std::optional<Eigen::Matrix3d> satellite_inertia = std::nullopt) const;

  static AugmentedState
  predict_augmented(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                    const Eigen::VectorXd &aug_state, const Eigen::MatrixXd &p,
                    const Eigen::Matrix3d &acceleration_psd, const Eigen::VectorXd &aug_psd,
                    const AugmentedLayout &aug_meta, const Eigen::Matrix3d &nominal_inertia,
                    const Eigen::Vector3d &applied_torque, const Eigen::Vector3d &wheel_momentum,
                    const Eigen::Vector3d &mag_field_i, double dt,
                    AugmentedProcess *process = nullptr);

  static AugmentedState correct_augmented(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                          const Eigen::VectorXd &aug_state,
                                          const Eigen::MatrixXd &p, const Eigen::VectorXd &residual,
                                          const Eigen::MatrixXd &h, const Eigen::MatrixXd &r_cov);

  static AugmentedState step_augmented(
      const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state,
      const Eigen::MatrixXd &p, const Eigen::Matrix3d &acceleration_psd,
      const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
      const Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> &sensor_bias_map,
      const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
      const Eigen::Vector3d &wheel_momentum, double dt, const Eigen::VectorXd &readings,
      const std::vector<Sensor> &sensors, const Eigen::Vector3d *mag_field_i_override = nullptr);

  static std::map<std::string, Eigen::MatrixXd>
  allocate_samples(Eigen::Index rows, const std::set<std::string> &fields, Eigen::Index n_bias = 0,
                   Eigen::Index cov_size = 36);

  static void update_sample(AugmentedState &current, const Eigen::Matrix3d &acceleration_psd,
                            const AugmentedConfig &config, const Eigen::Vector3d &applied_torque,
                            const Eigen::Vector3d &wheel_momentum,
                            const Eigen::Vector3d &mag_field_i, double dt,
                            const Eigen::VectorXd &truth, const Eigen::VectorXd &readings,
                            const std::vector<Sensor> &sensors,
                            std::map<std::string, Eigen::MatrixXd> &output, Eigen::Index row);

  static std::map<std::string, Eigen::MatrixXd>
  sample_augmented_mekf(const AugmentedAttitudeMEKF &estimator, const Eigen::VectorXd &times,
                        const Eigen::MatrixXd &truth, const Eigen::MatrixXd &readings,
                        const std::vector<Sensor> &sensors, double interval,
                        const std::set<std::string> &fields,
                        std::optional<Eigen::Matrix3d> satellite_inertia = std::nullopt,
                        const Eigen::MatrixXd &applied_torques = Eigen::MatrixXd(),
                        const Eigen::MatrixXd &wheel_momenta = Eigen::MatrixXd(),
                        const Eigen::MatrixXd &mag_fields_i = Eigen::MatrixXd());

  bool sensor_bias_psd_is_scalar;
  double sensor_bias_psd_scalar;
  Eigen::VectorXd sensor_bias_psd_vec;
  std::optional<Eigen::VectorXd> initial_sensor_bias;
  bool estimate_inertia;
  Eigen::Matrix<double, 6, 1> initial_inertia;
  Eigen::Matrix<double, 6, 1> inertia_psd;
  bool estimate_residual_dipole;
  Eigen::Vector3d initial_residual_dipole;
  Eigen::Vector3d residual_dipole_psd;
  bool estimate_external_torque;
  Eigen::Vector3d initial_external_torque;
  Eigen::Vector3d external_torque_psd;
  std::optional<Eigen::Matrix3d> inertia;
};

} // namespace omni::hardware::estimator
