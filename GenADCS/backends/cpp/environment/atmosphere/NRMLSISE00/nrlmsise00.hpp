#pragma once
#include "../../native_models.hpp"
#include "../atmospheric_model.hpp"
#include "../space_weather/space_weather.hpp"
#include <utility>
namespace omni::environment {
/// @brief Compute NRLMSISE-00 atmospheric mass density [kg/m^3] from geodetic coordinates.
double nrlmsise_density_geodetic(int, double, double, double, double, double,
                                 double, double, bool,
                                 const std::array<double, 7> &);
/// @brief Compute NRLMSISE-00 atmospheric mass density [kg/m^3] at an ECI position and epoch.
double nrlmsise_density(const Eigen::Vector3d &, double, double, double, double,
                        bool, const std::array<double, 7> &);
/// @brief NRLMSISE-00 density with pinned, recorded or fallback indices.
///
/// Default-constructed, it uses F10.7 = F10.7A = 150 sfu and Ap = 4.
class Nrlmsise00 : public AtmosphericModel {
public:
  Nrlmsise00() = default;
  explicit Nrlmsise00(SpaceWeatherIndices settings)
      : settings_(std::move(settings)) {}
  const SpaceWeatherIndices &settings() const { return settings_; }
  /// @brief F10.7, F10.7A and daily Ap used at a UTC epoch.
  SpaceWeatherValues indices(double epoch_jd) const {
    return settings_.at(epoch_jd);
  }
  /// @brief Effective (anomalous-oxygen) mass density [kg/m^3].
  double density(const Eigen::Vector3d &position, double epoch_jd) const override;

private:
  SpaceWeatherIndices settings_;
};
} // namespace omni::environment
