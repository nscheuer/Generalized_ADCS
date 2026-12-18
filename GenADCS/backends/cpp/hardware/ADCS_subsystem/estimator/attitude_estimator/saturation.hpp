#pragma once

#include "attitude_mekf.hpp"
#include <array>
#include <limits>

namespace omni::hardware::estimator {

// An in-range reading measures the latent field even if a prior or
// sigma point lies outside the range. Only as_reported clips predictions.
inline bool latent_field(const Sensor &sensor) {
  return sensor.code == SENSOR_MAGNETOMETER && sensor.saturation_policy != SATURATION_AS_REPORTED;
}

// Work in the instrument axes, before subtracting a fixed or estimated bias.
// A zero range is the legacy default for a low-level sensor without limits.
template <class Derived>
inline bool saturated_vector(const Sensor &sensor, const Eigen::MatrixBase<Derived> &observed) {
  return (sensor.code == SENSOR_GYROSCOPE || sensor.code == SENSOR_MAGNETOMETER) &&
         sensor.saturation_policy != SATURATION_AS_REPORTED && sensor.saturation > 0.0 &&
         observed.cwiseAbs().maxCoeff() >= sensor.saturation;
}

struct SaturationAdjustment {
  std::array<bool, 3> keep{true, true, true};
  Eigen::Vector3d shift = Eigen::Vector3d::Zero();
  bool any() const { return keep[0] || keep[1] || keep[2]; }

  void mask(Eigen::Index row, std::map<std::string, Eigen::MatrixXd> &output) const {
    if (keep[0] && keep[1] && keep[2])
      return;
    const auto field = [&](const char *name) -> Eigen::MatrixXd * {
      auto it = output.find(name);
      return it == output.end() ? nullptr : &it->second;
    };
    mask(row, field("measurement_innovation"), field("measurement_innovation_covariance"),
         field("measurement_residual"));
  }

  template <class Diagnostics> void mask(Eigen::Index row, const Diagnostics &output) const {
    mask(row, output.innovation ? &output.innovation->second : nullptr,
         output.innovation_covariance ? &output.innovation_covariance->second : nullptr,
         output.residual ? &output.residual->second : nullptr);
  }

  // Mark isolated padding only after the solve and NIS. The gain column
  // stays zero to show that no information entered on the dropped channel.
  void mask(Eigen::Index row, Eigen::MatrixXd *innovation, Eigen::MatrixXd *covariance,
            Eigen::MatrixXd *post) const {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int j = 0; j < 3; ++j) {
      if (keep[j])
        continue;
      if (innovation)
        (*innovation)(row, j) = nan;
      if (post)
        (*post)(row, j) = nan;
      if (covariance)
        for (int k = 0; k < 3; ++k) {
          (*covariance)(row, 3 * j + k) = nan;
          (*covariance)(row, 3 * k + j) = nan;
        }
    }
  }
};

SaturationAdjustment condition_linear(const Sensor &sensor, const Eigen::Vector3d &observed,
                                      const Eigen::Ref<const Eigen::MatrixXd> &prior,
                                      Eigen::Ref<Eigen::MatrixXd> h,
                                      Eigen::Ref<Eigen::VectorXd> residual,
                                      Eigen::Ref<Eigen::MatrixXd> noise);

SaturationAdjustment condition_sigma(const Sensor &sensor, const Eigen::Vector3d &observed,
                                     const Eigen::Ref<const Eigen::VectorXd> &weights,
                                     Eigen::Ref<Eigen::MatrixXd> deviations,
                                     Eigen::Ref<Eigen::VectorXd> residual,
                                     Eigen::Ref<Eigen::MatrixXd> noise, bool square_root);

// The ordinary EKF and MEKF share the same sensor-frame rate block.
// Return the effective debiased reading expected by correct_gyro.
inline SaturationAdjustment condition_gyro(const State &state, const Sensor &sensor,
                                           const Eigen::Vector3d &observed, Eigen::Matrix3d &mount,
                                           Eigen::Vector3d &reading, Eigen::Matrix3d &noise) {
  if (!saturated_vector(sensor, observed))
    return {};
  const Eigen::Vector3d predicted = mount * state.rate;
  Eigen::Vector3d residual = reading - predicted;
  const auto result = condition_linear(sensor, observed, state.covariance.bottomRightCorner<3, 3>(),
                                       mount, residual, noise);
  reading += result.shift;
  for (int i = 0; i < 3; ++i)
    if (!result.keep[i])
      reading[i] = 0.0;
  return result;
}

} // namespace omni::hardware::estimator
