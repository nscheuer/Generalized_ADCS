#pragma once
#include "../../runtime_codes.hpp"
#include "base.hpp"
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace omni::hardware::estimator {
struct Sensor {
  int code = -1; // a SENSOR_* kind from runtime_codes.hpp
  Eigen::Vector4d orientation = Eigen::Vector4d(1, 0, 0, 0);
  Eigen::Vector4d misalignment = Eigen::Vector4d(1, 0, 0, 0);
  Eigen::Vector3d bias = Eigen::Vector3d::Zero();
  Eigen::Matrix3d noise_cholesky = Eigen::Matrix3d::Zero();
  bool enabled = true;
  bool estimate_bias = false;
  Eigen::Index offset = 0;
  int sensor_index = -1;
  Eigen::Vector3d reference = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
  Eigen::Vector2d fov = Eigen::Vector2d::Zero();
  double sensitivity = 0.0, saturation = 0.0, noise_std = 0.0;
  /// Skipped updates of this sensor are counted here: by a simulation, or by
  /// the Python binding of a direct filter call, which then warns.
  double *skipped = nullptr;
  // Bare step calls have no estimator settings, matching zero-initialized
  // Python and Rust sensor tables. Simulation installs the active policy.
  int saturation_policy = SATURATION_AS_REPORTED;
  double saturation_inflation = 1.0;
};
/// Count a finite reading that a filter could not use. The update and the
/// reason only document the call site: every backend reports the same text.
inline void report_skipped(const Sensor &sensor, const std::string & /*update*/,
                           const std::string & /*reason*/) {
  if (sensor.skipped)
    ++*sensor.skipped;
}
struct Correction {
  State state;
  Eigen::Vector3d innovation;
  Eigen::Matrix3d innovation_covariance;
  Eigen::Matrix<double, 6, 3> gain;
  Eigen::Vector3d residual;
};
class AttitudeMEKF : public AttitudeEstimator {
public:
  AttitudeMEKF(Eigen::Vector4d quaternion, Eigen::Vector3d rate,
               Eigen::MatrixXd covariance, Eigen::Matrix3d acceleration_psd,
               std::set<std::string> record = {},
              PropagationOptions options = {});
  static std::map<std::string, Eigen::MatrixXd>
  sample(const AttitudeMEKF &estimator, const Eigen::VectorXd &times,
         const Eigen::MatrixXd &truth, const Eigen::MatrixXd &readings,
         const std::vector<Sensor> &sensors, double interval,
         const std::set<std::string> &fields);
  // Update persistent state and write diagnostics for one sensor tick.
  static std::map<std::string, Eigen::MatrixXd>
  allocate_samples(Eigen::Index rows, const std::set<std::string> &fields);
  static void update_sample(State &current,
                            const Eigen::Matrix3d &acceleration_psd, double dt,
                            const Eigen::VectorXd &truth,
                            const Eigen::VectorXd &readings,
                            const std::vector<Sensor> &sensors,
                            std::map<std::string, Eigen::MatrixXd> &output,
                            Eigen::Index row,
                            const ProcessModel *model = nullptr,
                            const ProcessInputs *inputs = nullptr);
  static State predict(const State &state,
                       const Eigen::Matrix3d &acceleration_psd, double dt);
  /// Propagate with the rigid-body process model: an RK4 mean, Phi the exact
  /// derivative of that step (error_transition), the Van Loan acceleration
  /// noise at the prior mean and the held actuator noise through the exact
  /// command columns.
  static State predict_dynamics(const State &state,
                                const Eigen::Matrix3d &acceleration_psd,
                                double dt, const ProcessModel &model,
                                const ProcessInputs &inputs);
  static Correction correct(const State &state, const Eigen::Vector3d &residual,
                            const Eigen::Matrix<double, 3, 6> &h,
                            const Eigen::Matrix3d &covariance);
  static Correction correct_gyro(const State &state,
                                 const Eigen::Vector3d &measured_rate,
                                 const Eigen::Matrix3d &mounting,
                                 const Eigen::Matrix3d &covariance);
  /// Star-tracker residual Log(z (M q)*), M the normalised mounting quaternion.
  static Eigen::Vector3d tracker_residual(const Eigen::Vector4d &q, const Eigen::Vector4d &measured,
                                          const Eigen::Vector4d &mounting_quaternion);
  /// H = -d tracker_residual / d e in the left attitude error q = Exp(e) q;
  /// residual is tracker_residual at q.
  static Eigen::Matrix3d tracker_jacobian(const Eigen::Vector3d &residual,
                                          const Eigen::Vector4d &mounting_quaternion);
  static Correction
  correct_star_tracker(const State &state,
                       const Eigen::Vector4d &measured_quaternion,
                       const Eigen::Vector4d &mounting_quaternion,
                       const Eigen::Matrix3d &covariance);
  static State step(const State &state, const Eigen::Matrix3d &acceleration_psd,
                    double dt, const Eigen::VectorXd &readings,
                    const std::vector<Sensor> &sensors);
};
} // namespace omni::hardware::estimator
