#ifndef GENADCS_HARDWARE_SENSORS_KERNELS_HPP
#define GENADCS_HARDWARE_SENSORS_KERNELS_HPP
#include "../../../helpers/math/rotations/sensor_kernels.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
namespace omni::hardware::sensors::kernels {
/// Return a noise covariance after rejecting one with a non-finite entry or
/// whose transpose differs by more than roundoff.
template <std::size_t N>
const std::array<std::array<double, N>, N> &
checked_symmetric(const std::array<std::array<double, N>, N> &a) {
  double scale = 0.0;
  for (const auto &row : a) {
    for (double value : row) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("noise covariance must be finite");
      }
      scale = std::max(scale, std::abs(value));
    }
  }
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      if (std::abs(a[i][j] - a[j][i]) > 1e-12 * scale) {
        throw std::invalid_argument("noise covariance must be symmetric");
      }
    }
  }
  return a;
}
// A zero half-angle is an unset low-level estimator slot. A hemisphere
// keeps the signed latent cosine for the existing censored update.
inline bool outside_coarse_cone(double cosine, double half_angle) {
  return half_angle > 0.0 && half_angle < 1.5707963267948966 && cosine < std::cos(half_angle);
}
V rate_measurement(const V &angular_velocity_body, const QuatArray &orientation,
                   const QuatArray &misalignment, const V &bias, const M &noise_cholesky,
                   double saturation, bool with_bias, bool with_noise, const V *noise_draw);
V vector_measurement(const V &vector_inertial, const QuatArray &attitude,
                     const QuatArray &orientation, const QuatArray &misalignment, const V &bias,
                     const M &noise_cholesky, double saturation, bool with_bias, bool with_noise,
                     const V *noise_draw);
M magnetometer_information(const V &field, const QuatArray &attitude, const QuatArray &orientation,
                           const QuatArray &misalignment, const M &noise,
                           const M &field_covariance);
V accelerometer_measurement(const V &acceleration_inertial, const V &gravity_inertial,
                            const QuatArray &attitude, const QuatArray &orientation,
                            const QuatArray &misalignment, const V &bias, const M &noise_cholesky,
                            double saturation, bool with_bias, bool with_noise,
                            const V *noise_draw);
double scalar_sun_measurement(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                              const QuatArray &misalignment, const V &normal, double sensitivity,
                              double bias, double noise_std, double saturation, bool with_bias,
                              bool with_noise, double noise_draw);
/// Coarse Sun reading with an additive earthshine term, added before bias,
/// noise and clamping (skipped when zero, so the plain overload is unchanged).
double scalar_sun_measurement(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                              const QuatArray &misalignment, const V &normal, double sensitivity,
                              double bias, double noise_std, double saturation, bool with_bias,
                              bool with_noise, double noise_draw, double earthshine,
                              double half_angle = 0.0);
/// Attitude-free earthshine factor a (R/|r|)^2 max(r_hat . s_hat_earth, 0):
/// Lambertian Earth seen as a point at the sub-satellite point (GenADCS
/// 0.2.2; full model in Bhanderi and Bak 2005, doi:10.2514/6.2005-6465).
/// `sun_from_earth` is the Sun from the Earth's centre, `position` the
/// satellite, both inertial.
double earthshine_scale(const V &sun_from_earth, const V &position,
                        double albedo, double earth_radius);
/// Earthshine reading of one photodiode: the factor times its cosine to nadir.
double earthshine_measurement(const V &sun_from_earth, const V &position, const QuatArray &attitude,
                              const QuatArray &orientation, const QuatArray &misalignment,
                              const V &normal, double sensitivity, double albedo,
                              double earth_radius, double half_angle = 0.0);
/// Attitude Jacobian of earthshine_measurement (zero unless facing the
/// Earth); kind as for coarse_sun_attitude_jacobian.
V earthshine_attitude_jacobian(const V &sun_from_earth, const V &position,
                               const QuatArray &attitude, const QuatArray &orientation,
                               const QuatArray &misalignment, const V &normal, double sensitivity,
                               double albedo, double earth_radius, const QuatArray &delta, int kind,
                               double half_angle = 0.0);
V earthshine_attitude_jacobian(const V &sun_from_earth, const V &position,
                               const QuatArray &attitude, const QuatArray &orientation,
                               const QuatArray &misalignment, const V &normal, double sensitivity,
                               double albedo, double earth_radius, const V &delta, int kind,
                               double half_angle = 0.0);
bool coarse_sun_available(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                          const QuatArray &misalignment, const V &normal, double fov, bool enabled,
                          bool visible);
V coarse_sun_attitude_jacobian(const V &sun, const QuatArray &attitude,
                               const QuatArray &orientation, const QuatArray &misalignment,
                               const V &normal, double sensitivity, const QuatArray &delta,
                               int kind, double half_angle = 0.0);
V coarse_sun_attitude_jacobian(const V &sun, const QuatArray &attitude,
                               const QuatArray &orientation, const QuatArray &misalignment,
                               const V &normal, double sensitivity, const V &delta, int kind,
                               double half_angle = 0.0);
M coarse_sun_information(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                         const QuatArray &misalignment, const V &normal, double sensitivity,
                         double variance);
std::array<double, 2>
fine_direction_measurement(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                           const QuatArray &misalignment, const std::array<double, 2> &bias,
                           const std::array<std::array<double, 2>, 2> &noise_cholesky,
                           bool with_bias, bool with_noise, const std::array<double, 2> *draw);
bool fine_direction_available(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                              const QuatArray &misalignment, const std::array<double, 2> &fov,
                              bool enabled, bool visible);
// One-sigma spread of the two predicted angles, to first order.
// attitude_covariance is the 3x3 covariance of the body-frame rotation vector
// error of attitude in rad^2.
std::array<double, 2> fine_direction_angle_sigma(const V &direction, const QuatArray &attitude,
                                                 const QuatArray &orientation,
                                                 const QuatArray &misalignment,
                                                 const M &attitude_covariance);
// Whether the estimate puts the target inside the FOV by margin_sigma sigma.
// When this is true and the sensor returns no reading, the silence
// contradicts the estimate.
bool fine_direction_expected(const V &direction, const QuatArray &attitude,
                             const QuatArray &orientation, const QuatArray &misalignment,
                             const std::array<double, 2> &fov,
                             const M &attitude_covariance, double margin_sigma,
                             bool enabled, bool visible);
std::array<std::array<double, 3>, 2>
fine_sun_attitude_jacobian(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                           const QuatArray &misalignment, const QuatArray &delta, int kind);
std::array<std::array<double, 3>, 2>
fine_sun_attitude_jacobian(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                           const QuatArray &misalignment, const V &delta, int kind);
M fine_sun_fisher_information(const std::array<double, 2> &angles,
                              const std::array<std::array<double, 2>, 2> &covariance,
                              const QuatArray &orientation, const QuatArray &misalignment);
} // namespace omni::hardware::sensors::kernels
#endif
