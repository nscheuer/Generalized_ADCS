#ifndef ADCS_OMNI_ENVIRONMENT_J_GRAVITY_MODEL_HPP
#define ADCS_OMNI_ENVIRONMENT_J_GRAVITY_MODEL_HPP
#include "../../helpers/earth_constants.hpp"

#include <Eigen/Core>
#include <vector>
namespace omni::environment {
// Earth gravity field constants, all from one model: EGM2008 (Pavlis, Holmes,
// Kenyon and Factor, J. Geophys. Res. 117, B04406, 2012), tide-free
// coefficient file as distributed by ICGEM. The zonals are
// J_n = -sqrt(2n + 1) * C_n0 for n = 2..6. GM and the reference radius are
// the model's own scaling values (TT-compatible, IERS Conventions (2010),
// sec. 6.1). The reference radius belongs to the coefficients; it is not the
// WGS 84 ellipsoid radius (6378137.0 m) used for altitude and geometry.
inline constexpr double kEarthGravityMuM3S2 = constants::EARTH_MU_M3_S2;
inline constexpr double kEarthGravityReferenceRadiusM = constants::EARTH_GRAVITY_RADIUS_M;
inline constexpr double kEarthZonalCoefficients[5] = {
    1.082626173852222e-3, -2.532410518567722e-6, -1.619897599916973e-6,
    -2.277535907308362e-7, 5.406665762838132e-7};
/// @brief Compute central plus zonal (J2-J6) gravitational acceleration [m/s^2] in ECI coordinates.
Eigen::Vector3d gravity_acceleration_inertial_m_s2(
    const Eigen::Vector3d &position, double epoch_jd, double mu,
    double reference_radius, const Eigen::VectorXd &coefficients);
/// @brief Zonal harmonic gravity perturbation model (degrees J2 through J6).
class JGravityModel {
public:
  explicit JGravityModel(
      std::vector<int> degrees = {2, 3, 4, 5, 6},
      const Eigen::VectorXd &coefficients = Eigen::VectorXd());
  virtual ~JGravityModel() noexcept = default;
  Eigen::Vector3d evaluate(const Eigen::Vector3d &position,
                           double epoch_jd = 0.0) const;
  Eigen::Vector3d acceleration(const Eigen::Vector3d &position,
                               double epoch_jd = 0.0) const;
  const std::vector<int> &degrees() const noexcept;
  const Eigen::VectorXd &zonal_coefficients() const noexcept;
  /// True when the constructor selected the bundled EGM2008 coefficients.
  bool uses_default_coefficients() const noexcept;
  virtual int degree() const noexcept;

protected:
  explicit JGravityModel(int single_degree);

private:
  std::vector<int> degrees_;
  Eigen::VectorXd coefficients_;
  bool uses_default_coefficients_;
};
class J2 final : public JGravityModel {
public:
  J2();
  int degree() const noexcept override;
};
class J3 final : public JGravityModel {
public:
  J3();
  int degree() const noexcept override;
};
class J4 final : public JGravityModel {
public:
  J4();
  int degree() const noexcept override;
};
class J5 final : public JGravityModel {
public:
  J5();
  int degree() const noexcept override;
};
class J6 final : public JGravityModel {
public:
  J6();
  int degree() const noexcept override;
};
} // namespace omni::environment
#endif
