#include "orbit_gnss.hpp"
#include <limits>

namespace omni::hardware::estimator::orbit {
OrbitGNSS::OrbitGNSS(std::string frame, std::set<std::string> record)
    : OrbitEstimator(
          Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN()),
          Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN()),
          Matrix6::Constant(std::numeric_limits<double>::quiet_NaN()),
          Matrix6::Zero(), 0, std::move(frame), std::move(record), false) {}
} // namespace omni::hardware::estimator::orbit
