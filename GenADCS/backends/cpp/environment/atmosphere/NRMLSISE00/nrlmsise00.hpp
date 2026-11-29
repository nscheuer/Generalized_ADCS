#pragma once
#include "../../native_models.hpp"
namespace omni::environment {
/// @brief Compute NRLMSISE-00 atmospheric mass density [kg/m^3] from geodetic coordinates.
double nrlmsise_density_geodetic(int, double, double, double, double, double,
                                 double, double, bool,
                                 const std::array<double, 7> &);
/// @brief Compute NRLMSISE-00 atmospheric mass density [kg/m^3] at an ECI position and epoch.
double nrlmsise_density(const Eigen::Vector3d &, double, double, double, double,
                        bool, const std::array<double, 7> &);
} // namespace omni::environment
