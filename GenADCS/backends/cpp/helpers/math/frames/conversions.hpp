// Rotations between GCRF, ECEF, Body, LVLH and TEME. LVLH means RSW axes:
// radial, along-track, cross-track. See docs/source/CONVENTIONS.md.
#ifndef ADCS_OMNI_FRAMES_CONVERSIONS_HPP
#define ADCS_OMNI_FRAMES_CONVERSIONS_HPP

#include "../../earth_constants.hpp"
#include "frames.hpp"

#include <optional>
#include <string>
#include <utility>

namespace omni::frames {
/// Nominal mean angular velocity of the Earth, rad/s: the WGS 84 and GRS80
/// defining value (NIMA TR8350.2, eq. 3-6 and Table 3.1; IERS Conventions
/// (2010), Table 1.2). It gives the velocity of an Earth-fixed point in an
/// inertial frame (omega x r). The other WGS 84 rate, 7.2921158553e-5 rad/s
/// (TR8350.2 eq. 3-10), is measured in a frame that precesses with the
/// equinox and is not used for that.
inline constexpr double kEarthRotationRateRadPerS = constants::EARTH_ROTATION_RATE_RAD_S;
/// @brief Supported reference frames for coordinate transformations.
enum class Frame { Gcrf, Ecef, Body, Lvlh, Teme };

/// @brief Context parameters required for frame transformations.
struct FrameContext {
  std::optional<double> jd_ut1;
  std::optional<double> jd_tt;
  double xp = 0.0;
  double yp = 0.0;
  std::optional<Vector3> position_gcrf;
  std::optional<Vector3> velocity_gcrf;
  std::optional<Quaternion> quaternion_body_from_gcrf;
};

/// @brief Compute the 3x3 rotation matrix from GCRF to LVLH frame.
Matrix3 gcrf_to_lvlh_matrix(const Vector3 &position_gcrf,
                            const Vector3 &velocity_gcrf);
/// @brief Compute the 3x3 rotation matrix from GCRF to ECEF (ITRF) frame.
Matrix3 gcrf_to_ecef_matrix(double jd_ut1, double jd_tt, double xp = 0.0,
                            double yp = 0.0);
/// @brief GCRF-to-ECEF matrix and its exact time derivative [1/s].
///
/// Differentiates precession, the four-term nutation, the equation of the
/// equinoxes and GMST82 with both Julian dates advancing at one day per day;
/// polar motion is constant. The ECEF-to-GCRF rate is the transpose.
std::pair<Matrix3, Matrix3> gcrf_to_ecef_matrix_and_rate(double jd_ut1, double jd_tt,
                                                         double xp = 0.0, double yp = 0.0);
/// @brief Time derivative [1/s] of gcrf_to_ecef_matrix.
Matrix3 gcrf_to_ecef_matrix_rate(double jd_ut1, double jd_tt, double xp = 0.0, double yp = 0.0);
/// @brief Compute the 3x3 rotation matrix from ECEF (ITRF) to GCRF frame.
Matrix3 ecef_to_gcrf_matrix(double jd_ut1, double jd_tt, double xp = 0.0,
                            double yp = 0.0);
/// @brief Compute the 3x3 rotation matrix from GCRF to TEME frame.
Matrix3 gcrf_to_teme_matrix(double jd_tt);
/// @brief Compute the 3x3 rotation matrix from TEME to GCRF frame.
Matrix3 teme_to_gcrf_matrix(double jd_tt);
/// @brief Compute the 3x3 rotation matrix from TEME to ECEF frame.
Matrix3 teme_to_ecef_matrix(double jd_ut1, double xp = 0.0, double yp = 0.0);
/// @brief Compute the 3x3 rotation matrix from ECEF to TEME frame.
Matrix3 ecef_to_teme_matrix(double jd_ut1, double xp = 0.0, double yp = 0.0);
/// @brief Compute the 3x3 rotation matrix from @p source frame to @p target frame.
Matrix3 frame_rotation(Frame source, Frame target,
                       const FrameContext &context = {});
/// @brief Convert a 3D vector from @p source frame to @p target frame.
Vector3 convert_vector(const Vector3 &vector, Frame source, Frame target,
                       const FrameContext &context = {});
/// @brief Convert ECEF Cartesian coordinates (m) to WGS-84 geodetic (lat, lon, alt).
Vector3 ecef_to_geodetic(const Vector3 &position_ecef_m);
/// @brief Convert GCRF position (m) to WGS-84 geodetic (lat, lon, alt).
Vector3 gcrf_position_to_geodetic(const Vector3 &position_gcrf_m, double jd_ut1,
                                  double jd_tt, double xp = 0.0,
                                  double yp = 0.0);
/// @brief Parse a frame name string into a Frame enum value.
Frame parse_frame(const std::string &name);
} // namespace omni::frames

#endif // ADCS_OMNI_FRAMES_CONVERSIONS_HPP
