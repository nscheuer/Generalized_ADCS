#pragma once

#include "attitude_mekf.hpp"

namespace omni::hardware::estimator {

namespace detail {
struct UKFDiagnostics;
}

class AttitudeSequentialSRUKF : public AttitudeEstimator {
public:
  static constexpr int COVARIANCE_SIZE = 6;

  AttitudeSequentialSRUKF(Eigen::Vector4d quaternion, Eigen::Vector3d rate,
                          Eigen::MatrixXd covariance,
                          Eigen::Matrix3d acceleration_psd, double alpha = 1.0,
                          double beta = 2.0, double kappa = 0.0,
                          std::set<std::string> record = {},
                          bool fine_sensor_underweighting = true,
                          bool fine_sensor_no_reading_update = false,
                          PropagationOptions options = {});

  const double alpha;
  const double beta;
  const double kappa;
  const Eigen::Vector3d ukf_params;
  // On by default. true: a fine Sun/Earth update adds to its noise covariance R the
  // covariance of the angle curvature the sigma points miss, computed from
  // the prior (second_order_noise in the .cpp). No tuning parameter.
  const bool fine_sensor_underweighting;

  // Off by default. When set, a fine Sun or fine Earth sensor that returns no
  // reading is used as "target outside the field of view".
  const bool fine_sensor_no_reading_update;

  static std::map<std::string, Eigen::MatrixXd>
  allocate_samples(Eigen::Index rows, const std::set<std::string> &fields);

  static void update_sample(State &current,
                            const Eigen::Matrix3d &acceleration_psd, double dt,
                            const Eigen::VectorXd &truth,
                            const Eigen::VectorXd &readings,
                            const std::vector<Sensor> &sensors,
                            std::map<std::string, Eigen::MatrixXd> &output,
                            Eigen::Index row, double alpha = 1.0,
                            double beta = 2.0, double kappa = 0.0,
                            bool fine_sensor_underweighting = true,
                            bool no_reading_update = false,
                            bool sun_lit = false,
                            const ProcessModel *model = nullptr,
                            const ProcessInputs *inputs = nullptr);

  // For repeated updates of one output map: its fields are looked up once.
  static void update_sample(State &current,
                            const Eigen::Matrix3d &acceleration_psd, double dt,
                            const Eigen::VectorXd &truth,
                            const Eigen::VectorXd &readings,
                            const std::vector<Sensor> &sensors,
                            const detail::UKFDiagnostics &output,
                            Eigen::Index row, double alpha, double beta,
                            double kappa, bool fine_sensor_underweighting,
                            bool no_reading_update, bool sun_lit,
                            const ProcessModel *model = nullptr,
                            const ProcessInputs *inputs = nullptr);

  static State predict(const State &state,
                       const Eigen::Matrix3d &acceleration_psd, double dt,
                       double alpha = 1.0, double beta = 2.0,
                       double kappa = 0.0);
  /// Square-root prediction through the rigid-body process model.
  static State predict_dynamics(const State &state,
                                const Eigen::Matrix3d &acceleration_psd,
                                double dt, const ProcessModel &model,
                                const ProcessInputs &inputs, double alpha = 1.0,
                                double beta = 2.0, double kappa = 0.0);

  // With no_reading_update, a fine Sun or fine Earth sensor whose reading is
  // NaN is used as "target outside the field of view" (see
  // direction_correction.hpp); the Sun sensor only while sun_lit says that the
  // Sun is not eclipsed. sun_lit defaults to false: a caller that leaves it out
  // turns off the update of the fine Sun sensor only; the fine Earth sensor
  // still gets it.
  static State step(const State &state, const Eigen::Matrix3d &acceleration_psd,
                    double dt, const Eigen::VectorXd &readings,
                    const std::vector<Sensor> &sensors, double alpha = 1.0,
                    double beta = 2.0, double kappa = 0.0,
                    bool fine_sensor_underweighting = true,
                    bool no_reading_update = false, bool sun_lit = false);

  static std::map<std::string, Eigen::MatrixXd>
  sample(const AttitudeSequentialSRUKF &estimator, const Eigen::VectorXd &times,
         const Eigen::MatrixXd &truth, const Eigen::MatrixXd &readings,
         const std::vector<Sensor> &sensors, double interval,
         const std::set<std::string> &fields);
};

} // namespace omni::hardware::estimator
