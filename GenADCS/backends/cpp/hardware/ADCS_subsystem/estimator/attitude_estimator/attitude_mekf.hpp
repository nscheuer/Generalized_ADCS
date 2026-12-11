#pragma once
#include "base.hpp"
#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace omni::hardware::estimator {
struct Sensor {
  int code = -1; // 0 gyro, 1 magnetometer, 2 tracker, 3 coarse Sun, 4 fine Sun,
                 // 5 fine Earth, 8 coarse Sun sensor pair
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
  /// Pair (code 8) only: gain of the negative hemisphere; `sensitivity` is
  /// the positive one.
  double sensitivity_negative = 0.0;
};
/// Coarse Sun sensor (3) or coarse Sun sensor pair (8): one scalar reading.
inline bool is_scalar_sun(int code) { return code == 3 || code == 8; }
/// Sensor codes the attitude filters consume: 0 to 5 and the pair, 8.
inline bool is_attitude_sensor(int code) {
  return (code >= 0 && code <= 5) || code == 8;
}
/// Predicted reading of a scalar Sun sensor from the Sun vector in sensor
/// axes. A coarse Sun sensor is clipped to [0, saturation]; with clipped =
/// false it is left before the cosine cut-off and the output clip (negative
/// with the Sun behind the sensor). A pair is the signed cosine with the lit
/// hemisphere's gain and is never clipped.
inline double scalar_sun_prediction(const Sensor &sensor,
                                    const Eigen::Vector3d &sun_sensor,
                                    bool clipped = true) {
  // The cosine law needs the Sun direction, not the vector in metres.
  const double projection = sensor.normal.dot(sun_sensor.normalized());
  if (sensor.code == 8) {
    return (projection > 0.0 ? sensor.sensitivity
                             : sensor.sensitivity_negative) *
               projection +
           sensor.bias[0];
  }
  if (!clipped)
    return sensor.sensitivity * projection + sensor.bias[0];
  return std::clamp(sensor.sensitivity * std::max(0.0, projection) +
                        sensor.bias[0],
                    0.0, sensor.saturation);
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
               std::set<std::string> record = {});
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
                            Eigen::Index row);
  static State predict(const State &state,
                       const Eigen::Matrix3d &acceleration_psd, double dt);
  static Correction correct(const State &state, const Eigen::Vector3d &residual,
                            const Eigen::Matrix<double, 3, 6> &h,
                            const Eigen::Matrix3d &covariance);
  static Correction correct_gyro(const State &state,
                                 const Eigen::Vector3d &measured_rate,
                                 const Eigen::Matrix3d &mounting,
                                 const Eigen::Matrix3d &covariance);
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
