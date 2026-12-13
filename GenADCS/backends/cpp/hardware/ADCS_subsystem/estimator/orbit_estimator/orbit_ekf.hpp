#pragma once
#include "base.hpp"

namespace omni::hardware::estimator::orbit {
/// Six-state GCRF orbit EKF (the 0.2.2 Orbit_EKF). Prediction is one RK4 step
/// of point mass (+ J2 when gravity_degree is 2) with the exact RK4 state
/// transition matrix and a discrete process_noise added once per tick; the
/// first tick only updates. GNSS readings are direct measurements of [r, v]
/// with the Joseph-form update.
class OrbitEKF : public OrbitEstimator {
public:
  OrbitEKF(Eigen::Vector3d position, Eigen::Vector3d velocity,
           Matrix6 covariance, Matrix6 process_noise, int gravity_degree = 2,
           std::string measurement_noise_frame = "sensor",
           std::set<std::string> record = {});
  int kind() const override { return kOrbitEKF; }
};
} // namespace omni::hardware::estimator::orbit
