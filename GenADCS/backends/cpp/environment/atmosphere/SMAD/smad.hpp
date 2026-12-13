#ifndef ADCS_OMNI_ENVIRONMENT_ATMOSPHERE_SMAD_HPP
#define ADCS_OMNI_ENVIRONMENT_ATMOSPHERE_SMAD_HPP
#include "../atmospheric_model.hpp"
#include <Eigen/Core>
#include <array>
namespace omni::environment {
/// @brief Number of nodes in the default SMAD density table.
inline constexpr std::size_t smad_table_size = 25;
/// @brief Default SMAD node altitudes [km] (GenADCS 0.2.2 table).
inline constexpr std::array<double, smad_table_size> smad_altitude_km{
    0.0,   100.0, 150.0, 175.0, 200.0, 225.0, 250.0, 275.0, 300.0,
    325.0, 350.0, 375.0, 400.0, 450.0, 500.0, 550.0, 600.0, 650.0,
    700.0, 750.0, 800.0, 850.0, 900.0, 950.0, 1000.0};
/// @brief Default SMAD node densities [kg/m^3] (GenADCS 0.2.2 table).
inline constexpr std::array<double, smad_table_size> smad_density_kg_m3{
    1.2,      5.69e-7,  2.02e-9,  7.66e-10, 2.90e-10, 1.46e-10, 7.30e-11,
    4.10e-11, 2.30e-11, 1.38e-11, 8.33e-12, 5.24e-12, 3.29e-12, 1.39e-12,
    6.15e-13, 2.84e-13, 1.37e-13, 6.87e-14, 3.63e-14, 2.02e-14, 1.21e-14,
    7.69e-15, 5.24e-15, 3.78e-15, 2.86e-15};
/// @brief Spherical Earth radius for the SMAD altitude [km] (0.2.2 R_e).
inline constexpr double smad_earth_radius_km = 6378.1363;

/// @brief Tabulated density [kg/m^3] at an altitude [km].
///
/// Log-linear between nodes, the first density below the first node, and
/// exponential decay with the last interval's scale height at and above the
/// last node. Tables must already be validated (see SMADAtmosphere).
double smad_density_altitude(double altitude_km,
                             const Eigen::VectorXd &altitude_table_km,
                             const Eigen::VectorXd &log_density_table);

/// @brief Tabulated SMAD atmosphere (Wertz and Larson, Space Mission Analysis
/// and Design, 3rd ed., 1999), evaluated at the spherical altitude
/// |r| - 6378.1363 km. The epoch is unused.
class SMADAtmosphere final : public AtmosphericModel {
public:
  /// @brief Default SMAD table.
  SMADAtmosphere();
  /// @brief Custom table; throws std::invalid_argument unless both vectors
  /// are finite, the same size (>= 2), altitudes >= 0 and strictly increasing,
  /// densities > 0, and density falls over the last interval.
  SMADAtmosphere(Eigen::VectorXd altitude_km, Eigen::VectorXd density_kg_m3);
  /// @brief Density [kg/m^3] at an ECI position [m]; the epoch is ignored.
  double density(const Eigen::Vector3d &position_inertial_m,
                 double epoch_jd) const override;
  /// @brief Density [kg/m^3] at an altitude [km].
  double interpolate(double altitude_km) const;
  /// @brief Density [kg/m^3] at each altitude [km].
  Eigen::VectorXd interpolate(const Eigen::VectorXd &altitude_km) const;
  const Eigen::VectorXd &altitude_range() const { return altitude_km_; }
  const Eigen::VectorXd &rho_range() const { return density_kg_m3_; }
  const Eigen::VectorXd &log_density() const { return log_density_; }

private:
  Eigen::VectorXd altitude_km_;
  Eigen::VectorXd density_kg_m3_;
  Eigen::VectorXd log_density_;
};
} // namespace omni::environment
#endif
