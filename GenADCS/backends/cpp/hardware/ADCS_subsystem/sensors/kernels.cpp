#include "kernels.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace omni::hardware::sensors::kernels {
namespace {
V finish(V value, const V &bias, const M &noise_cholesky, double saturation, bool with_bias,
         bool with_noise, const V *noise_draw) {
  Eigen::Map<Eigen::Vector3d> measured(value.data());
  if (with_bias) {
    measured += Eigen::Map<const Eigen::Vector3d>(bias.data());
  }
  if (with_noise) {
    if (noise_draw == nullptr) {
      throw std::invalid_argument("A noisy measurement requires noise_draw");
    }
    using Matrix = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
    measured += Eigen::Map<const Matrix>(noise_cholesky[0].data()) *
                Eigen::Map<const Eigen::Vector3d>(noise_draw->data());
  }
  for (double &component : value) {
    component = std::min(std::max(component, -saturation), saturation);
  }
  return value;
}
} // namespace
V rate_measurement(const V &angular_velocity_body, const QuatArray &orientation,
                   const QuatArray &misalignment, const V &bias, const M &noise_cholesky,
                   double saturation, bool with_bias, bool with_noise, const V *noise_draw) {
  return finish(rotate_body_to_sensor(angular_velocity_body, orientation, misalignment), bias,
                noise_cholesky, saturation, with_bias, with_noise, noise_draw);
}
V vector_measurement(const V &vector_inertial, const QuatArray &attitude,
                     const QuatArray &orientation, const QuatArray &misalignment, const V &bias,
                     const M &noise_cholesky, double saturation, bool with_bias,
                     bool with_noise, const V *noise_draw) {
  return finish(rotate_inertial_to_sensor(vector_inertial, attitude,
                                          orientation, misalignment),
                bias, noise_cholesky, saturation, with_bias, with_noise,
                noise_draw);
}
M magnetometer_information(const V &field, const QuatArray &attitude, const QuatArray &orientation,
                           const QuatArray &misalignment, const M &noise,
                           const M &field_covariance) {
  const M mounting = quaternion_matrix(multiply(misalignment, orientation));
  const M body = quaternion_matrix(normalize(attitude));
  const M rotation = multiply(mounting, body);
  const M cross = skew(multiply(mounting, multiply(body, field)));
  const M covariance = multiply(multiply(rotation, field_covariance), transpose(rotation));
  const M inverse = inverse_from_cholesky(cholesky(add(noise, covariance)));
  return multiply(
      transpose(mounting),
      multiply(transpose(cross), multiply(inverse, multiply(cross, mounting))));
}
V accelerometer_measurement(const V &acceleration, const V &gravity, const QuatArray &attitude,
                            const QuatArray &orientation, const QuatArray &misalignment,
                            const V &bias, const M &noise_cholesky, double saturation,
                            bool with_bias, bool with_noise, const V *noise_draw) {
  Eigen::Vector3d force = Eigen::Map<const Eigen::Vector3d>(acceleration.data()) -
                          Eigen::Map<const Eigen::Vector3d>(gravity.data());
  const V specific_force{{force[0], force[1], force[2]}};
  return finish(rotate_inertial_to_sensor(specific_force, attitude, orientation,
                                          misalignment),
                bias, noise_cholesky, saturation, with_bias, with_noise,
                noise_draw);
}
double scalar_sun_measurement(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                              const QuatArray &misalignment, const V &normal, double sensitivity,
                              double bias, double noise_std, double saturation, bool with_bias,
                              bool with_noise, double draw) {
  return scalar_sun_measurement(sun, attitude, orientation, misalignment, normal, sensitivity, bias,
                                noise_std, saturation, with_bias, with_noise, draw, 0.0);
}
double scalar_sun_measurement(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                              const QuatArray &misalignment, const V &normal, double sensitivity,
                              double bias, double noise_std, double saturation, bool with_bias,
                              bool with_noise, double draw, double earthshine, double half_angle) {
  const double sun_norm = std::sqrt(sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]);
  double projection = 0.0;
  if (sun_norm > 0.0) {
    const V sensor_sun =
        rotate_inertial_to_sensor(sun, attitude, orientation, misalignment);
    projection = std::max(
        0.0, Eigen::Map<const Eigen::Vector3d>(normal.data())
                 .dot(Eigen::Map<const Eigen::Vector3d>(sensor_sun.data())) /
                 sun_norm);
  }
  if (outside_coarse_cone(projection, half_angle))
    projection = 0.0;
  double value = sensitivity * projection;
  if (earthshine != 0.0) {
    value += earthshine;
  }
  if (with_bias) {
    value += bias;
  }
  if (with_noise) {
    value += noise_std * draw;
  }
  return std::min(std::max(value, 0.0), saturation);
}
bool coarse_sun_available(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                          const QuatArray &misalignment, const V &normal, double fov, bool enabled,
                          bool visible) {
  if (!enabled || !visible) {
    return false;
  }
  const double sun_norm =
      std::sqrt(sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]);
  if (sun_norm <= 0.0) {
    return false;
  }
  const V body = multiply(quaternion_matrix(normalize(attitude)), sun);
  const M mounting = quaternion_matrix(multiply(misalignment, orientation));
  const V normal_body = multiply(transpose(mounting), normal);
  return Eigen::Map<const Eigen::Vector3d>(normal_body.data())
             .dot(Eigen::Map<const Eigen::Vector3d>(body.data())) >=
         sun_norm * std::cos(fov);
}
namespace {
V unit_sun(const V &sun, bool &ok) {
  const double norm =
      std::sqrt(sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]);
  if (norm <= 0.0) {
    ok = false;
    return {};
  }
  ok = true;
  const double inv = 1.0 / norm;
  return {{sun[0] * inv, sun[1] * inv, sun[2] * inv}};
}
QuatArray coarse_delta(const QuatArray &delta, int) { return delta; }
QuatArray coarse_delta(const V &delta, int kind) {
  if (kind != 1) {
    return rotation_vector_quaternion(delta);
  }
  const double s = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
  const double den = 1.0 + s;
  return {{(1.0 - s) / den, 2.0 * delta[0] / den, 2.0 * delta[1] / den, 2.0 * delta[2] / den}};
}
bool shaded(const V &normal_body, const V &rotated, double half_angle) {
  // At grazing incidence retain the illuminated-side slope for direct Sun.
  const double cosine = Eigen::Map<const Eigen::Vector3d>(normal_body.data())
                            .dot(Eigen::Map<const Eigen::Vector3d>(rotated.data()));
  return cosine < 0.0 || outside_coarse_cone(cosine, half_angle);
}
V coarse_jacobian(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                  const QuatArray &misalignment, const V &normal, double sensitivity,
                  const V &delta, int kind, double half_angle) {
  bool ok = false;
  const V sun_unit = unit_sun(sun, ok);
  if (!ok) {
    return {};
  }
  const V body = multiply(quaternion_matrix(normalize(attitude)), sun_unit);
  const M mounting = quaternion_matrix(multiply(misalignment, orientation));
  const V normal_body = multiply(transpose(mounting), normal);
  const V rotated = multiply(quaternion_matrix(coarse_delta(delta, kind)), body);
  if (shaded(normal_body, rotated, half_angle)) {
    return {};
  }
  M jac{};
  if (kind == 1) {
    jac = attitude_vector_jacobian_mrp(body, delta);
  } else {
    jac = attitude_vector_jacobian_angle(body, delta);
  }
  const V row = multiply(transpose(jac), normal_body);
  return {{sensitivity * row[0], sensitivity * row[1], sensitivity * row[2]}};
}
} // namespace
V coarse_sun_attitude_jacobian(const V &sun, const QuatArray &attitude,
                               const QuatArray &orientation, const QuatArray &misalignment,
                               const V &normal, double sensitivity, const QuatArray &delta, int,
                               double half_angle) {
  bool ok = false;
  const V sun_unit = unit_sun(sun, ok);
  if (!ok) {
    return {};
  }
  const V body = multiply(quaternion_matrix(normalize(attitude)), sun_unit);
  const QuatArray q = normalize(delta);
  const V rotated = multiply(quaternion_matrix(q), body);
  const V normal_body =
      multiply(transpose(quaternion_matrix(multiply(misalignment, orientation))), normal);
  if (shaded(normal_body, rotated, half_angle)) {
    return {};
  }
  const M right = scale(
      -2.0,
      multiply(skew(rotated),
               add(scale(q[0], identity()),
                   add(skew(V{{q[1], q[2], q[3]}}),
                       scale(1.0 / q[0], outer(V{{q[1], q[2], q[3]}},
                                               V{{q[1], q[2], q[3]}}))))));
  const V row = multiply(transpose(right), normal_body);
  return {{sensitivity * row[0], sensitivity * row[1], sensitivity * row[2]}};
}
V coarse_sun_attitude_jacobian(const V &sun, const QuatArray &attitude,
                               const QuatArray &orientation, const QuatArray &misalignment,
                               const V &normal, double sensitivity, const V &delta, int kind,
                               double half_angle) {
  return coarse_jacobian(sun, attitude, orientation, misalignment, normal, sensitivity, delta, kind,
                         half_angle);
}
double earthshine_scale(const V &sun_from_earth, const V &position,
                        double albedo, double earth_radius) {
  const Eigen::Map<const Eigen::Vector3d> r(position.data()),
      s(sun_from_earth.data());
  const double radius = r.norm(), sun_norm = s.norm();
  if (albedo == 0.0 || radius <= 0.0 || sun_norm <= 0.0) {
    return 0.0;
  }
  const double elevation = std::max(r.dot(s) / (radius * sun_norm), 0.0);
  const double ratio = earth_radius / radius;
  return albedo * ratio * ratio * elevation;
}
namespace {
V nadir_of(const V &position) {
  return {{-position[0], -position[1], -position[2]}};
}
double nadir_cosine(const V &position, const QuatArray &attitude, const QuatArray &orientation,
                    const QuatArray &misalignment, const V &normal, double sensitivity,
                    double half_angle) {
  return scalar_sun_measurement(nadir_of(position), attitude, orientation, misalignment, normal,
                                sensitivity, 0.0, 0.0, std::numeric_limits<double>::infinity(),
                                false, false, 0.0, 0.0, half_angle);
}
template <typename Delta>
V earthshine_jacobian(const V &sun_from_earth, const V &position, const QuatArray &attitude,
                      const QuatArray &orientation, const QuatArray &misalignment, const V &normal,
                      double sensitivity, double albedo, double earth_radius, const Delta &delta,
                      int kind, double half_angle) {
  const double factor = earthshine_scale(sun_from_earth, position, albedo, earth_radius);
  if (factor == 0.0) {
    return {};
  }
  // Test visibility at the same left perturbation used by the Jacobian.
  const QuatArray perturbed = multiply(coarse_delta(delta, kind), attitude);
  if (nadir_cosine(position, perturbed, orientation, misalignment, normal, sensitivity,
                   half_angle) <= 0.0) {
    return {};
  }
  const V row =
      coarse_sun_attitude_jacobian(nadir_of(position), attitude, orientation, misalignment, normal,
                                   sensitivity, delta, kind, half_angle);
  return {{factor * row[0], factor * row[1], factor * row[2]}};
}
} // namespace
double earthshine_measurement(const V &sun_from_earth, const V &position, const QuatArray &attitude,
                              const QuatArray &orientation, const QuatArray &misalignment,
                              const V &normal, double sensitivity, double albedo,
                              double earth_radius, double half_angle) {
  const double factor =
      earthshine_scale(sun_from_earth, position, albedo, earth_radius);
  if (factor == 0.0) {
    return 0.0;
  }
  return factor * nadir_cosine(position, attitude, orientation, misalignment, normal, sensitivity,
                               half_angle);
}
V earthshine_attitude_jacobian(const V &sun_from_earth, const V &position,
                               const QuatArray &attitude, const QuatArray &orientation,
                               const QuatArray &misalignment, const V &normal, double sensitivity,
                               double albedo, double earth_radius, const QuatArray &delta, int kind,
                               double half_angle) {
  return earthshine_jacobian(sun_from_earth, position, attitude, orientation, misalignment, normal,
                             sensitivity, albedo, earth_radius, delta, kind, half_angle);
}
V earthshine_attitude_jacobian(const V &sun_from_earth, const V &position,
                               const QuatArray &attitude, const QuatArray &orientation,
                               const QuatArray &misalignment, const V &normal, double sensitivity,
                               double albedo, double earth_radius, const V &delta, int kind,
                               double half_angle) {
  return earthshine_jacobian(sun_from_earth, position, attitude, orientation, misalignment, normal,
                             sensitivity, albedo, earth_radius, delta, kind, half_angle);
}
M coarse_sun_information(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                         const QuatArray &misalignment, const V &normal, double sensitivity,
                         double variance) {
  bool ok = false;
  const V sun_unit = unit_sun(sun, ok);
  if (!ok) {
    return {};
  }
  const V body = multiply(quaternion_matrix(normalize(attitude)), sun_unit);
  const V normal_body = multiply(
      transpose(quaternion_matrix(multiply(misalignment, orientation))),
      normal);
  Eigen::Map<const Eigen::Vector3d> n(normal_body.data()), s(body.data());
  Eigen::Vector3d d = n.cross(s);
  const Eigen::Matrix3d information =
      (sensitivity * sensitivity / variance) * (d * d.transpose());
  M result{};
  Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(result[0].data()) =
      information;
  return result;
}
std::array<double, 2>
fine_direction_measurement(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                           const QuatArray &misalignment, const std::array<double, 2> &bias,
                           const std::array<std::array<double, 2>, 2> &noise_cholesky,
                           bool with_bias, bool with_noise, const std::array<double, 2> *draw) {
  const V s = rotate_inertial_to_sensor(sun, attitude, orientation, misalignment);
  std::array<double, 2> out{{std::atan2(s[0], s[2]), std::atan2(s[1], s[2])}};
  Eigen::Map<Eigen::Vector2d> y(out.data());
  if (with_bias) {
    y += Eigen::Map<const Eigen::Vector2d>(bias.data());
  }
  if (with_noise) {
    if (draw == nullptr) {
      throw std::invalid_argument("A noisy measurement requires noise_draw");
    }
    using Mat = Eigen::Matrix<double, 2, 2, Eigen::RowMajor>;
    y += Eigen::Map<const Mat>(noise_cholesky[0].data()) *
         Eigen::Map<const Eigen::Vector2d>(draw->data());
  }
  return out;
}
bool fine_direction_available(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                              const QuatArray &misalignment, const std::array<double, 2> &fov,
                              bool enabled, bool visible) {
  if (!enabled || !visible) {
    return false;
  }
  auto angles = fine_direction_measurement(
      sun, attitude, orientation, misalignment, {{0, 0}},
      {{{{0, 0}}, {{0, 0}}}}, false, false, nullptr);
  return std::abs(angles[0]) <= fov[0] && std::abs(angles[1]) <= fov[1];
}
std::array<double, 2> fine_direction_angle_sigma(const V &direction, const QuatArray &attitude,
                                                 const QuatArray &orientation,
                                                 const QuatArray &misalignment,
                                                 const M &attitude_covariance) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  V s = rotate_inertial_to_sensor(direction, attitude, orientation,
                                  misalignment);
  const double norm = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
  if (norm == 0.0) {
    return {{nan, nan}};
  }
  for (double &component : s) {
    component /= norm;
  }
  // A body-frame rotation error e moves the sensor-frame direction by
  // s x (C e).
  const M moved = multiply(
      skew(s), quaternion_matrix(multiply(misalignment, orientation)));
  const double xden = s[0] * s[0] + s[2] * s[2];
  const double yden = s[1] * s[1] + s[2] * s[2];
  std::array<double, 2> sigma{};
  for (int axis = 0; axis < 2; ++axis) {
    const double den = axis == 0 ? xden : yden;
    V row{};
    for (int j = 0; j < 3; ++j) {
      row[j] = (s[2] * moved[axis][j] - s[axis] * moved[2][j]) / den;
    }
    const V weighted = multiply(attitude_covariance, row);
    const double variance =
        row[0] * weighted[0] + row[1] * weighted[1] + row[2] * weighted[2];
    sigma[axis] = std::sqrt(std::max(variance, 0.0));
  }
  return sigma;
}
bool fine_direction_expected(const V &direction, const QuatArray &attitude,
                             const QuatArray &orientation, const QuatArray &misalignment,
                             const std::array<double, 2> &fov,
                             const M &attitude_covariance, double margin_sigma,
                             bool enabled, bool visible) {
  if (!enabled || !visible) {
    return false;
  }
  const auto angles = fine_direction_measurement(
      direction, attitude, orientation, misalignment, {{0, 0}},
      {{{{0, 0}}, {{0, 0}}}}, false, false, nullptr);
  const auto sigma = fine_direction_angle_sigma(
      direction, attitude, orientation, misalignment, attitude_covariance);
  return std::abs(angles[0]) + margin_sigma * sigma[0] <= fov[0] &&
         std::abs(angles[1]) + margin_sigma * sigma[1] <= fov[1];
}
namespace {
using J = std::array<std::array<double, 3>, 2>;
J fine_jacobian(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                const QuatArray &misalignment, const V &delta, int kind) {
  const V body = multiply(quaternion_matrix(normalize(attitude)), sun);
  const M mount = quaternion_matrix(multiply(misalignment, orientation));
  QuatArray dq{};
  M direction{};
  if (kind == 1) {
    double r = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2],
           den = 1 + r;
    dq = {{(1 - r) / den, 2 * delta[0] / den, 2 * delta[1] / den,
           2 * delta[2] / den}};
    direction = attitude_vector_jacobian_mrp(body, delta);
  } else if (kind == 2) {
    dq = rotation_vector_quaternion(delta);
    direction = attitude_vector_jacobian_angle(body, delta);
  } else {
    return {};
  }
  V mounted = multiply(mount, multiply(quaternion_matrix(dq), body));
  double x = mounted[0], y = mounted[1], z = mounted[2], xd = x * x + z * z,
         yd = y * y + z * z;
  Eigen::Matrix<double, 2, 3> d;
  d << z / xd, 0, -x / xd, 0, z / yd, -y / yd;
  Eigen::Matrix<double, 2, 3> result =
      d *
      Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
          mount[0].data()) *
      Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
          direction[0].data());
  J out{};
  Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>(out[0].data()) =
      result;
  return out;
}
} // namespace
std::array<std::array<double, 3>, 2>
fine_sun_attitude_jacobian(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                           const QuatArray &misalignment, const QuatArray &delta, int) {
  const V body = multiply(quaternion_matrix(normalize(attitude)), sun);
  const QuatArray q = normalize(delta);
  const M mount = quaternion_matrix(multiply(misalignment, orientation));
  const V rotated = multiply(quaternion_matrix(q), body), v{{q[1], q[2], q[3]}};
  const M right =
      scale(-2., multiply(skew(rotated),
                          add(scale(q[0], identity()),
                              add(skew(v), scale(1. / q[0], outer(v, v))))));
  V mounted = multiply(mount, rotated);
  double x = mounted[0], y = mounted[1], z = mounted[2], xd = x * x + z * z,
         yd = y * y + z * z;
  Eigen::Matrix<double, 2, 3> d;
  d << z / xd, 0, -x / xd, 0, z / yd, -y / yd;
  Eigen::Matrix<double, 2, 3> result =
      d *
      Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
          mount[0].data()) *
      Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
          right[0].data());
  std::array<std::array<double, 3>, 2> out{};
  Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>(out[0].data()) =
      result;
  return out;
}
std::array<std::array<double, 3>, 2>
fine_sun_attitude_jacobian(const V &sun, const QuatArray &attitude, const QuatArray &orientation,
                           const QuatArray &misalignment, const V &delta, int kind) {
  return fine_jacobian(sun, attitude, orientation, misalignment, delta, kind);
}
M fine_sun_fisher_information(const std::array<double, 2> &angles,
                              const std::array<std::array<double, 2>, 2> &covariance,
                              const QuatArray &orientation, const QuatArray &misalignment) {
  double u = std::tan(angles[0]), v = std::tan(angles[1]);
  Eigen::Matrix<double, 2, 3> k;
  k << -u * v / (1 + u * u), 1., -v / (1 + u * u), -1., u * v / (1 + v * v),
      u / (1 + v * v);
  using C = Eigen::Matrix<double, 2, 2, Eigen::RowMajor>;
  Eigen::Matrix2d cov = Eigen::Map<const C>(covariance[0].data());
  Eigen::Matrix3d mount =
      Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
          quaternion_matrix(multiply(misalignment, orientation))[0].data());
  // Whiten the two angular rows without forming the covariance determinant.
  const Eigen::LLT<Eigen::Matrix2d> factor(cov);
  if (factor.info() != Eigen::Success) {
    throw std::invalid_argument("noise covariance must be positive definite");
  }
  const Eigen::Matrix<double, 2, 3> whitened = factor.matrixL().solve(k * mount);
  const Eigen::Matrix3d info = whitened.transpose() * whitened;
  M out{};
  Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(out[0].data()) =
      info;
  return out;
}
} // namespace omni::hardware::sensors::kernels
