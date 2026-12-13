#pragma once
#include "base.hpp"

namespace omni::hardware::estimator::orbit {
/// GNSS pass-through (the 0.2.2 Orbit_GPS): the estimate is the first
/// enabled receiver's finite reading with that receiver's covariance, held
/// until the next reading. There is no estimate before the first reading.
class OrbitGNSS : public OrbitEstimator {
public:
  explicit OrbitGNSS(std::string measurement_noise_frame = "sensor",
                     std::set<std::string> record = {});
  int kind() const override { return kOrbitGNSS; }
};
} // namespace omni::hardware::estimator::orbit
