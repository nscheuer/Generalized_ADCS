#pragma once
#include "augmented_attitude_mekf.hpp"
#include <array>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace omni::propagation {
class SimulationSampler;
}

namespace omni::hardware::estimator {

class AugmentedAttitudeSRUKF : public AttitudeEstimator {
public:
  AugmentedAttitudeSRUKF(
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
      std::optional<Eigen::Matrix3d> inertia = std::nullopt, double alpha = 1.0, double beta = 2.0,
      std::optional<double> kappa = std::nullopt, std::set<std::string> record = {},
      const std::string &propagation = "dynamics",
      std::vector<std::string> disturbance_torques = {},
      std::optional<Eigen::VectorXd> control_noise = std::nullopt,
      bool fine_sensor_underweighting = true);

  AugmentedConfig build_augmented_config(
      const std::vector<Sensor> &sensors = {},
      std::optional<Eigen::Matrix3d> satellite_inertia = std::nullopt) const;

  static AugmentedState predict_augmented_srukf(
      const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state,
      const Eigen::MatrixXd &p, const Eigen::Matrix3d &acceleration_psd,
      const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
      const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
      const Eigen::Vector3d &wheel_momentum, const Eigen::Vector3d &mag_field_i, double dt,
      double alpha = 1.0, double beta = 2.0, std::optional<double> kappa = std::nullopt,
      AugmentedProcess *process = nullptr);

  static AugmentedState step_augmented_srukf(
      const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state,
      const Eigen::MatrixXd &p, const Eigen::Matrix3d &acceleration_psd,
      const Eigen::VectorXd &aug_psd, const AugmentedLayout &aug_meta,
      const Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> &sensor_bias_map,
      const Eigen::Matrix3d &nominal_inertia, const Eigen::Vector3d &applied_torque,
      const Eigen::Vector3d &wheel_momentum, double dt, const Eigen::VectorXd &readings,
      const std::vector<Sensor> &sensors, const Eigen::Vector3d *mag_field_i_override = nullptr,
      double alpha = 1.0, double beta = 2.0, std::optional<double> kappa = std::nullopt,
      bool fine_sensor_underweighting = true);

  static std::map<std::string, Eigen::MatrixXd>
  allocate_samples(Eigen::Index rows, const std::set<std::string> &fields,
                   Eigen::Index n_bias = 0, Eigen::Index cov_size = 36);

  static void
  update_sample(AugmentedState &current, const Eigen::Matrix3d &acceleration_psd,
                const AugmentedConfig &config, const Eigen::Vector3d &applied_torque,
                const Eigen::Vector3d &wheel_momentum, const Eigen::Vector3d &mag_field_i,
                double dt, const Eigen::VectorXd &truth, const Eigen::VectorXd &readings,
                const std::vector<Sensor> &sensors, std::map<std::string, Eigen::MatrixXd> &output,
                Eigen::Index row, double alpha = 1.0, double beta = 2.0,
                std::optional<double> kappa = std::nullopt, bool fine_sensor_underweighting = true);

  static std::map<std::string, Eigen::MatrixXd> sample_augmented_srukf(
      const AugmentedAttitudeSRUKF &estimator, const Eigen::VectorXd &times,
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
  const double alpha;
  const double beta;
  const double kappa;
  const Eigen::Vector3d ukf_params;
  // Add the second-order covariance of the fine Sun/Earth angles, from the
  // attitude rows of the sigma points, to their noise. No tuning parameter.
  const bool fine_sensor_underweighting;

private:
  // Only the sampler owns a factor guaranteed to match the input covariance.
  friend class omni::propagation::SimulationSampler;

  static AugmentedState
  predict_with_factor(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                      const Eigen::VectorXd &aug_state, const Eigen::MatrixXd &p,
                      const Eigen::Matrix3d &acceleration_psd, const Eigen::VectorXd &aug_psd,
                      const AugmentedLayout &aug_meta, const Eigen::Matrix3d &nominal_inertia,
                      const Eigen::Vector3d &applied_torque, const Eigen::Vector3d &wheel_momentum,
                      const Eigen::Vector3d &mag_field_i, double dt, double alpha, double beta,
                      std::optional<double> kappa, AugmentedProcess *process,
                      Eigen::MatrixXd *live_factor);

  static void update_with_factor(AugmentedState &current, const Eigen::Matrix3d &acceleration_psd,
                                 const AugmentedConfig &config,
                                 const Eigen::Vector3d &applied_torque,
                                 const Eigen::Vector3d &wheel_momentum,
                                 const Eigen::Vector3d &mag_field_i, double dt,
                                 const Eigen::VectorXd &truth, const Eigen::VectorXd &readings,
                                 const std::vector<Sensor> &sensors,
                                 std::map<std::string, Eigen::MatrixXd> &output, Eigen::Index row,
                                 double alpha, double beta, std::optional<double> kappa,
                                 bool fine_sensor_underweighting, Eigen::MatrixXd *live_factor);
};

} // namespace omni::hardware::estimator
