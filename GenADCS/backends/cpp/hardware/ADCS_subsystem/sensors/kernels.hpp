#ifndef GENADCS_HARDWARE_SENSORS_KERNELS_HPP
#define GENADCS_HARDWARE_SENSORS_KERNELS_HPP
#include "../../../helpers/math/rotations/sensor_kernels.hpp"
namespace omni::hardware::sensors::kernels {
V rate_measurement(const V &angular_velocity_body, const Q &orientation,
                   const Q &misalignment, const V &bias,
                   const M &noise_cholesky, double saturation, bool with_bias,
                   bool with_noise, const V *noise_draw);
V vector_measurement(const V &vector_inertial, const Q &attitude,
                     const Q &orientation, const Q &misalignment, const V &bias,
                     const M &noise_cholesky, double saturation, bool with_bias,
                     bool with_noise, const V *noise_draw);
M magnetometer_information(const V &field, const Q &attitude,
                           const Q &orientation, const Q &misalignment,
                           const M &noise, const M &field_covariance);
V accelerometer_measurement(const V &acceleration_inertial,
                            const V &gravity_inertial, const Q &attitude,
                            const Q &orientation, const Q &misalignment,
                            const V &bias, const M &noise_cholesky,
                            double saturation, bool with_bias, bool with_noise,
                            const V *noise_draw);
double scalar_sun_measurement(const V &sun, const Q &attitude,
                              const Q &orientation, const Q &misalignment,
                              const V &normal, double sensitivity, double bias,
                              double noise_std, double saturation,
                              bool with_bias, bool with_noise,
                              double noise_draw);
bool coarse_sun_available(const V &sun, const Q &attitude, const Q &orientation,
                          const Q &misalignment, const V &normal, double fov,
                          bool enabled, bool visible);
V coarse_sun_attitude_jacobian(const V &sun, const Q &attitude,
                               const Q &orientation, const Q &misalignment,
                               const V &normal, double sensitivity,
                               const Q &delta, int kind);
V coarse_sun_attitude_jacobian(const V &sun, const Q &attitude,
                               const Q &orientation, const Q &misalignment,
                               const V &normal, double sensitivity,
                               const V &delta, int kind);
M coarse_sun_information(const V &sun, const Q &attitude, const Q &orientation,
                         const Q &misalignment, const V &normal,
                         double sensitivity, double variance);
/// Signed cosine law of two opposed coarse Sun sensors along `axis`:
/// k (a . s) + bias + noise with the lit hemisphere's gain k
/// (`sensitivity_positive` when a . s > 0). Nothing is clipped. Markley and
/// Crassidis, Fundamentals of Spacecraft Attitude Determination and Control,
/// Springer, 2014, Ch. 4, doi:10.1007/978-1-4939-0802-8.
double sun_pair_measurement(const V &sun, const Q &attitude,
                            const Q &orientation, const Q &misalignment,
                            const V &axis, double sensitivity_positive,
                            double sensitivity_negative, double bias,
                            double noise_std, bool with_bias, bool with_noise,
                            double noise_draw);
/// Attitude Jacobian of the pair reading; the gain of the hemisphere lit at
/// the perturbed attitude is held constant. kind: 1 MRP, 2 angle vector.
V sun_pair_attitude_jacobian(const V &sun, const Q &attitude,
                             const Q &orientation, const Q &misalignment,
                             const V &axis, double sensitivity_positive,
                             double sensitivity_negative, const Q &delta,
                             int kind);
V sun_pair_attitude_jacobian(const V &sun, const Q &attitude,
                             const Q &orientation, const Q &misalignment,
                             const V &axis, double sensitivity_positive,
                             double sensitivity_negative, const V &delta,
                             int kind);
/// A pair sees the whole sphere: it reads whenever the Sun is visible.
bool sun_pair_available(const V &sun, bool enabled, bool visible);
M sun_pair_information(const V &sun, const Q &attitude, const Q &orientation,
                       const Q &misalignment, const V &axis,
                       double sensitivity_positive,
                       double sensitivity_negative, double variance);
std::array<double, 2> fine_direction_measurement(
    const V &sun, const Q &attitude, const Q &orientation,
    const Q &misalignment, const std::array<double, 2> &bias,
    const std::array<std::array<double, 2>, 2> &noise_cholesky, bool with_bias,
    bool with_noise, const std::array<double, 2> *draw);
bool fine_direction_available(const V &sun, const Q &attitude,
                              const Q &orientation, const Q &misalignment,
                              const std::array<double, 2> &fov, bool enabled,
                              bool visible);
// One-sigma spread of the two predicted angles, to first order.
// attitude_covariance is the 3x3 covariance of the body-frame rotation vector
// error of attitude in rad^2.
std::array<double, 2> fine_direction_angle_sigma(const V &direction,
                                                 const Q &attitude,
                                                 const Q &orientation,
                                                 const Q &misalignment,
                                                 const M &attitude_covariance);
// Whether the estimate puts the target inside the FOV by margin_sigma sigma.
// When this is true and the sensor returns no reading, the silence
// contradicts the estimate.
bool fine_direction_expected(const V &direction, const Q &attitude,
                             const Q &orientation, const Q &misalignment,
                             const std::array<double, 2> &fov,
                             const M &attitude_covariance, double margin_sigma,
                             bool enabled, bool visible);
std::array<std::array<double, 3>, 2>
fine_sun_attitude_jacobian(const V &sun, const Q &attitude,
                           const Q &orientation, const Q &misalignment,
                           const Q &delta, int kind);
std::array<std::array<double, 3>, 2>
fine_sun_attitude_jacobian(const V &sun, const Q &attitude,
                           const Q &orientation, const Q &misalignment,
                           const V &delta, int kind);
M fine_sun_fisher_information(
    const std::array<double, 2> &angles,
    const std::array<std::array<double, 2>, 2> &covariance,
    const Q &orientation, const Q &misalignment);
} // namespace omni::hardware::sensors::kernels
#endif
