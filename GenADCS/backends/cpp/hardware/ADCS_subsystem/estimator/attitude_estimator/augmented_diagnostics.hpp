#pragma once
#include "augmented_ukf_detail.hpp"
#include "innovation.hpp"

namespace omni::hardware::estimator::detail {

// Bind only the requested fields. A later accepted correction replaces each
// whole block, including NaN padding when its measurement is narrower.
struct AugmentedDiagnostics {
  Eigen::Index row;
  Eigen::MatrixXd *innovation = nullptr;
  Eigen::MatrixXd *covariance = nullptr;
  Eigen::MatrixXd *nis = nullptr;
  Eigen::MatrixXd *residual = nullptr;
  Eigen::MatrixXd *gain = nullptr;

  AugmentedDiagnostics(std::map<std::string, Eigen::MatrixXd> &output,
                       Eigen::Index index)
      : row(index) {
    for (auto &[name, values] : output) {
      if (name == "measurement_innovation")
        innovation = &values;
      else if (name == "measurement_innovation_covariance")
        covariance = &values;
      else if (name == "normalized_innovation_squared")
        nis = &values;
      else if (name == "measurement_residual")
        residual = &values;
      else if (name == "kalman_gain")
        gain = &values;
    }
  }

  bool requested() const {
    return innovation || covariance || nis || residual || gain;
  }

  void store(const Eigen::VectorXd &r, const Eigen::MatrixXd &s,
             const Eigen::MatrixXd &k, const Eigen::VectorXd &post,
             double statistic) const {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (innovation)
      innovation->row(row).setConstant(nan);
    if (covariance)
      covariance->row(row).setConstant(nan);
    if (gain)
      gain->row(row).setConstant(nan);
    if (residual)
      residual->row(row).setConstant(nan);
    if (nis)
      (*nis)(row, 0) = std::isfinite(statistic) ? statistic : nan;
    const bool finite_post =
        residual && post.size() == r.size() && post.allFinite();
    for (Eigen::Index j = 0; j < r.size(); ++j) {
      if (innovation)
        (*innovation)(row, j) = r[j];
      if (finite_post)
        (*residual)(row, j) = post[j];
      if (covariance)
        for (Eigen::Index i = 0; i < r.size(); ++i)
          (*covariance)(row, 3 * i + j) = s(i, j);
      // The public gain has only the attitude and angular-rate rows.
      if (gain)
        for (Eigen::Index i = 0; i < 6; ++i)
          (*gain)(row, 3 * i + j) = k(i, j);
    }
  }
};

inline Eigen::VectorXd augmented_postfit(const Sensor &sensor, const Eigen::VectorXd &observed,
                                         const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                         const Eigen::VectorXd &aug_state, Eigen::Index bias_offset,
                                         bool clipped) {
  if (sensor.code == SENSOR_GYROSCOPE || sensor.code == SENSOR_AUTONOMOUS_STAR_TRACKER) {
    const Q mount =
        (quat(sensor.misalignment) * quat(sensor.orientation)).normalized();
    if (sensor.code == SENSOR_AUTONOMOUS_STAR_TRACKER) {
      const Q predicted = (mount * quat(q)).normalized();
      return logmap(quat(observed).normalized() * predicted.conjugate());
    }
    Eigen::Vector3d bias = sensor.bias;
    if (bias_offset >= 0)
      bias = aug_state.segment<3>(bias_offset);
    return observed - (mount.toRotationMatrix() * w + bias);
  }
  Eigen::VectorXd bias;
  if (bias_offset >= 0)
    bias = aug_state.segment(bias_offset, observed.size());
  // Match the ungated sigma-point model even if the corrected mean is
  // outside the field of view.
  const Eigen::VectorXd expected =
      direction_prediction_aug(sensor, q, bias, bias_offset >= 0, clipped);
  Eigen::VectorXd post(observed.size());
  for (Eigen::Index j = 0; j < observed.size(); ++j) {
    const double value = observed[j] - expected[j];
    post[j] = sensor.code == SENSOR_FINE_SUN_SENSOR || sensor.code == SENSOR_FINE_EARTH_SENSOR
                  ? wrap_angle(value)
                  : value;
  }
  return post;
}

// The SRUKF retains the accepted lower factor, the UKF the covariance.
struct UnscentedMeasurement {
  Eigen::MatrixXd gain;
  Eigen::MatrixXd innovation;

  void record(const AugmentedDiagnostics &log, const Sensor &sensor,
              const Eigen::VectorXd &observed, const Eigen::VectorXd &r, const Eigen::Vector4d &q,
              const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state, Eigen::Index bias_offset,
              bool square_root, const SaturationAdjustment &adjustment) const {
    Eigen::VectorXd post;
    if (log.residual) {
      const bool saturated = saturated_vector(sensor, observed);
      post =
          augmented_postfit(sensor, observed, q, w, aug_state, bias_offset, !latent_field(sensor));
      if (saturated)
        post += adjustment.shift;
    }
    double nis = std::numeric_limits<double>::quiet_NaN();
    if (log.nis) {
      if (square_root) {
        // Use the same accepted factor even for nearly singular observations.
        Eigen::Vector3d y = Eigen::Vector3d::Zero();
        nis = 0.0;
        for (Eigen::Index i = 0; i < r.size(); ++i) {
          double value = r[i];
          for (Eigen::Index j = 0; j < i; ++j)
            value -= innovation(i, j) * y[j];
          y[i] = value / innovation(i, i);
          nis += y[i] * y[i];
        }
      } else {
        nis = innovation_nis(innovation, r);
      }
    }
    if (square_root && log.covariance)
      log.store(r, innovation * innovation.transpose(), gain, post, nis);
    else
      log.store(r, innovation, gain, post, nis);
    adjustment.mask(log.row, log.innovation, log.covariance, log.residual);
  }
};

} // namespace omni::hardware::estimator::detail
