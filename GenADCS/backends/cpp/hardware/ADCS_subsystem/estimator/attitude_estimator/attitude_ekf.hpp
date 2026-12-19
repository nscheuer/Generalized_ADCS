#pragma once

#include "attitude_mekf.hpp"

namespace omni::hardware::estimator {
struct EKFCorrection {
  State state;
  Eigen::Vector3d innovation;
  Eigen::Matrix3d innovation_covariance;
  Eigen::Matrix<double, 7, 3> gain;
  Eigen::Vector3d residual;
};

/// A seven-state transition: the propagated mean, F = d[q+, w+]/d[q, w] in the
/// raw components and Gamma = d[q+, w+]/d commands (7 x m).
struct EKFTransition {
  Eigen::Vector4d quaternion;
  Eigen::Vector3d rate;
  Eigen::Matrix<double, 7, 7> f;
  Eigen::MatrixXd gamma;
};

class AttitudeEKF : public AttitudeEstimator {
public:
  AttitudeEKF(Eigen::Vector4d quaternion, Eigen::Vector3d rate,
              Eigen::MatrixXd covariance, Eigen::Matrix3d acceleration_psd,
              std::set<std::string> record = {},
              PropagationOptions options = {});

  // Update persistent state and write diagnostics for one sensor tick.
  static std::map<std::string, Eigen::MatrixXd>
  allocate_samples(Eigen::Index rows, const std::set<std::string> &fields);
  static void update_sample(State &current,
      const Eigen::Matrix3d &acceleration_psd, double dt,
      const Eigen::VectorXd &truth, const Eigen::VectorXd &readings,
      const std::vector<Sensor> &sensors,
      std::map<std::string, Eigen::MatrixXd> &output, Eigen::Index row,
      const ProcessModel *model = nullptr, const ProcessInputs *inputs = nullptr);
  static State predict(const State &state,
                       const Eigen::Matrix3d &acceleration_psd, double dt);
  /// q+ = normalize(Exp(-w dt) q), w+ = w and its exact derivative: with
  /// p = Exp(-w dt) q, dq+/dq = N(p) L(Exp(-w dt)) and
  /// dq+/dw = -G(q+) J_l(-w dt) dt (N the normalisation Jacobian, L the
  /// left-product matrix, J_l the SO(3) left Jacobian). q+ is put in the
  /// hemisphere of q, with the quaternion rows of F.
  static EKFTransition constant_rate_transition(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                                double dt);
  /// propagate() of (q / |q|, w) with the substep count of the prior rate,
  /// F = S blkdiag(N(q), I) and Gamma, S the exact derivative of the RK4 step
  /// (propagate_sensitivity). q+ is put in the hemisphere of q.
  static EKFTransition dynamics_transition(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                           const ProcessModel &model, const ProcessInputs &inputs,
                                           double dt);
  /// Propagate with the rigid-body process model: the exact derivative of the
  /// RK4 step, the lifted Van Loan acceleration noise and the held command
  /// noise through the exact command columns.
  static State predict_dynamics(const State &state,
                                const Eigen::Matrix3d &acceleration_psd,
                                double dt, const ProcessModel &model,
                                const ProcessInputs &inputs);
  static EKFCorrection correct(const State &state,
                               const Eigen::Vector3d &residual,
                               const Eigen::Matrix<double, 3, 7> &h,
                               const Eigen::Matrix3d &covariance);
  static EKFCorrection correct_gyro(const State &state,
                                    const Eigen::Vector3d &measured_rate,
                                    const Eigen::Matrix3d &mounting,
                                    const Eigen::Matrix3d &covariance);
  static EKFCorrection
  correct_star_tracker(const State &state,
                       const Eigen::Vector4d &measured_quaternion,
                       const Eigen::Vector4d &mounting_quaternion,
                       const Eigen::Matrix3d &covariance);
  /// Star-tracker residual Log(z (M q)*), with the reading z taken in the
  /// hemisphere of M q (M the normalised mounting quaternion).
  static Eigen::Vector3d tracker_residual(const Eigen::Vector4d &q, const Eigen::Vector4d &measured,
                                          const Eigen::Vector4d &mounting_quaternion);
  /// H = -d tracker_residual / d q in the four raw quaternion components,
  /// through the normalisation; residual is tracker_residual at q.
  static Eigen::Matrix<double, 3, 4> tracker_jacobian(const Eigen::Vector4d &q,
                                                      const Eigen::Vector3d &residual,
                                                      const Eigen::Vector4d &mounting_quaternion);
  static State step(const State &state, const Eigen::Matrix3d &acceleration_psd,
                    double dt, const Eigen::VectorXd &readings,
                    const std::vector<Sensor> &sensors);
  static std::map<std::string, Eigen::MatrixXd>
  sample(const AttitudeEKF &estimator, const Eigen::VectorXd &times,
         const Eigen::MatrixXd &truth, const Eigen::MatrixXd &readings,
         const std::vector<Sensor> &sensors, double interval,
         const std::set<std::string> &fields);
};
} // namespace omni::hardware::estimator
