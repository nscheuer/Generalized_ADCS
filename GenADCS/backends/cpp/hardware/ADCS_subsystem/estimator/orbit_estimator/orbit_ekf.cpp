#include "orbit_ekf.hpp"

namespace omni::hardware::estimator::orbit {
OrbitEKF::OrbitEKF(Eigen::Vector3d position_value,
                   Eigen::Vector3d velocity_value, Matrix6 covariance_value,
                   Matrix6 process_noise_value, int gravity_degree_value,
                   std::string frame, std::set<std::string> record_value)
    : OrbitEstimator(std::move(position_value), std::move(velocity_value),
                     std::move(covariance_value),
                     std::move(process_noise_value), gravity_degree_value,
                     std::move(frame), std::move(record_value), true) {}
} // namespace omni::hardware::estimator::orbit
