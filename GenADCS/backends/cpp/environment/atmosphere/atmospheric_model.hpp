#ifndef ADCS_OMNI_ENVIRONMENT_ATMOSPHERIC_MODEL_HPP
#define ADCS_OMNI_ENVIRONMENT_ATMOSPHERIC_MODEL_HPP
#include "../../helpers/math/frames/conversions.hpp"
#include <Eigen/Core>
namespace omni::environment {
/// @brief Base interface for atmospheric density models.
struct AtmosphericModel {
  virtual ~AtmosphericModel() = default;
  /// @brief Compute atmospheric density [kg/m^3] at an ECI position and epoch.
  virtual double density(const Eigen::Vector3d &position,
                         double epoch_jd) const;
};
/// @brief Compute rigidly co-rotating atmospheric velocity [m/s] in ECI coordinates.
Eigen::Vector3d co_rotating_atmosphere_velocity(
    const Eigen::Vector3d &position, double epoch_jd,
    const Eigen::Vector3d &angular_velocity = Eigen::Vector3d(
        0.0, 0.0, omni::frames::kEarthRotationRateRadPerS));
/// @brief Placeholder atmospheric density function (throws if not specialized).
double atmospheric_density(const Eigen::Vector3d &position, double epoch_jd);
} // namespace omni::environment
#endif
