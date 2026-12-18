#include "_spherical_harmonics.hpp"
#include "../../helpers/math/frames/conversions.hpp"
#include "../../helpers/math/time/conversions.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <utility>
#include <vector>
namespace omni::environment {
constexpr double kMagneticReferenceRadiusKm = 6371.2;
constexpr double kPi = 3.14159265358979323846;

namespace {
// Below sin(theta) = 1e-4 both acos(z/r) and the spherical derivatives lose precision.
constexpr double kPolarSinSquared = 1e-8;

bool near_axis(const Eigen::Vector3d &fixed, double radius) {
  return fixed.head<2>().squaredNorm() < kPolarSinSquared * radius * radius;
}

// On the unit sphere write w = x + i y. The angular terms of degree n
// sum to H = sum_m F_nm(z) Re[(g_nm - i h_nm) w^m]. Removing sin(theta)^m
// from P_nm leaves F_nn = 1 and the same off-diagonal Legendre recurrence.
// Return the ECEF field [T] and its time derivative [T/s] without longitude.
std::pair<Eigen::Vector3d, Eigen::Vector3d>
polar_field_and_rate(const Eigen::Vector3d &fixed, const Eigen::Vector3d &velocity, double radius,
                     const Eigen::MatrixXd &g, const Eigen::MatrixXd &h, int nmax,
                     const Eigen::MatrixXd *g_dot = nullptr,
                     const Eigen::MatrixXd *h_dot = nullptr) {
  using Complex = std::complex<double>;
  const Eigen::Vector3d u = fixed / radius;
  const double dilation = u.dot(velocity) / radius;
  const Eigen::Vector3d du = velocity / radius - dilation * u;
  const double z = u.z(), dz = du.z();
  const Complex w(u.x(), u.y()), dw(du.x(), du.y());
  // F and its first two derivatives with respect to z.
  using Row = std::vector<std::array<double, 3>>;
  Row previous(static_cast<std::size_t>(nmax + 1)), current(previous);
  current[0][0] = 1.0;
  Eigen::Vector3d field = Eigen::Vector3d::Zero(), rate = Eigen::Vector3d::Zero();
  const double ar = kMagneticReferenceRadiusKm / (radius / 1000.0);
  double weight = ar * ar * 1e-9;
  for (int n = 1; n <= nmax; ++n) {
    weight *= ar;
    double angular = 0., d_angular = 0., grad_z = 0., d_grad_z = 0.;
    // The complex gradient stores dH/dx - i dH/dy.
    Complex grad_xy{}, d_grad_xy{}, power{1.}, first{}, second{};
    for (int m = 0; m <= n; ++m) {
      double f = 1., fp = 0., fpp = 0.;
      if (m != n) {
        const double k = ((n - 1.) * (n - 1.) - m * m) / ((2. * n - 1.) * (2. * n - 3.));
        const auto &a = current[m];
        const auto &b = previous[m];
        f = z * a[0] - k * b[0];
        fp = z * a[1] + a[0] - k * b[1];
        fpp = z * a[2] + 2. * a[1] - k * b[2];
      }
      previous[m] = {f, fp, fpp};
      const Complex c(g(n, m), -h(n, m));
      const Complex dc = g_dot && h_dot ? Complex((*g_dot)(n, m), -(*h_dot)(n, m)) : Complex{};
      const double value = (c * power).real();
      const double change = (dc * power + c * first * dw).real();
      angular += f * value;
      d_angular += fp * dz * value + f * change;
      grad_z += fp * value;
      d_grad_z += fpp * dz * value + fp * change;
      grad_xy += f * c * first;
      d_grad_xy += (fp * dz * c + f * dc) * first + f * c * second * dw;
      // w^(m+1) and its first two derivatives with respect to w.
      second = w * second + 2. * first;
      first = w * first + power;
      power *= w;
    }
    std::swap(previous, current);
    const Eigen::Vector3d grad(grad_xy.real(), -grad_xy.imag(), grad_z);
    const Eigen::Vector3d d_grad(d_grad_xy.real(), -d_grad_xy.imag(), d_grad_z);
    const double radial = (n + 1.) * angular + u.dot(grad);
    const double d_radial = (n + 1.) * d_angular + du.dot(grad) + u.dot(d_grad);
    const Eigen::Vector3d term = radial * u - grad;
    field += weight * term;
    rate += weight * (d_radial * u + radial * du - d_grad - (n + 2.) * dilation * term);
  }
  return {field, rate};
}
} // namespace

Eigen::Vector3d eval_field(const Eigen::Vector3d &position, double jd, const Eigen::MatrixXd &g,
                           const Eigen::MatrixXd &h, int nmax) {
  const double jdtt = jd >= 2441317.5 ? omni::time::utc_jd_to_tt_jd(jd) : jd;
  const Eigen::Matrix3d rot = omni::frames::gcrf_to_ecef_matrix(jd, jdtt);
  const Eigen::Vector3d fixed = rot * position;
  const double radius = fixed.norm();
  if (radius <= 0.0) {
    throw std::invalid_argument("position must have positive radius");
  }
  if (near_axis(fixed, radius)) {
    const auto result = polar_field_and_rate(fixed, Eigen::Vector3d::Zero(), radius, g, h, nmax);
    return rot.transpose() * result.first;
  }
  const double theta = std::acos(std::clamp(fixed.z() / radius, -1.0, 1.0));
  const double phi = std::atan2(fixed.y(), fixed.x());
  const double st = std::sin(theta), ct = std::cos(theta), sp = std::sin(phi),
               cp = std::cos(phi);
  const double safe_theta =
      (theta == 0.0) ? 1.0e-7 : ((theta == kPi) ? kPi - 1.0e-7 : theta);
  const double safe_sin = std::sin(safe_theta);
  std::vector<double> p1(static_cast<std::size_t>(nmax + 2), 0.0), p2(p1),
      pc(p1), d1(p1), d2(p1), dc(p1);
  std::vector<double> cm(static_cast<std::size_t>(nmax + 1), 0.0), sm(cm);
  cm[0] = 1.0;
  for (int m = 1; m <= nmax; ++m) {
    const double previous_cos = cm[m - 1], previous_sin = sm[m - 1];
    cm[m] = previous_cos * cp - previous_sin * sp;
    sm[m] = previous_sin * cp + previous_cos * sp;
  }
  p1[0] = 1.0;
  const double ar = kMagneticReferenceRadiusKm / (radius / 1000.0);
  double arn = ar * ar;
  double br = 0.0, bt = 0.0, bp = 0.0;
  for (int n = 1; n <= nmax; ++n) {
    arn *= ar;
    for (int m = 0; m <= n; ++m) {
      if (n == m) {
        pc[n] = safe_sin * p1[m - 1];
        dc[n] = safe_sin * d1[m - 1] + std::cos(safe_theta) * p1[n - 1];
      } else if (n == 1) {
        pc[m] = std::cos(safe_theta) * p1[m];
        dc[m] = std::cos(safe_theta) * d1[m] - safe_sin * p1[m];
      } else {
        const double q = ((n - 1.0) * (n - 1.0) - m * m) /
                         ((2.0 * n - 1.0) * (2.0 * n - 3.0));
        pc[m] = std::cos(safe_theta) * p1[m] - q * p2[m];
        dc[m] = std::cos(safe_theta) * d1[m] - safe_sin * p1[m] - q * d2[m];
      }
    }
    pc[n + 1] = 0.0;
    dc[n + 1] = 0.0;
    for (int m = 0; m <= n; ++m) {
      const double gn = g(n, m), hn = h(n, m), cc = gn * cm[m] + hn * sm[m];
      br += arn * (n + 1.0) * cc * pc[m];
      bt -= arn * cc * dc[m];
      bp -= arn * m * (hn * cm[m] - gn * sm[m]) * pc[m];
    }
    std::vector<double> old_p2 = std::move(p2);
    p2 = std::move(p1);
    p1 = std::move(pc);
    pc = std::move(old_p2);
    std::vector<double> old_d2 = std::move(d2);
    d2 = std::move(d1);
    d1 = std::move(dc);
    dc = std::move(old_d2);
  }
  bp /= safe_sin;
  const Eigen::Vector3d bfixed((br * st * cp + bt * ct * cp - bp * sp) * 1e-9,
                               (br * st * sp + bt * ct * sp + bp * cp) * 1e-9,
                               (br * ct - bt * st) * 1e-9);
  return rot.transpose() * bfixed;
}

std::pair<Eigen::Vector3d, Eigen::Vector3d>
eval_field_and_rate(const Eigen::Vector3d &position, const Eigen::Vector3d &velocity, double jd,
                    const Eigen::MatrixXd &g, const Eigen::MatrixXd &h,
                    const Eigen::MatrixXd &g_dot, const Eigen::MatrixXd &h_dot, int nmax) {
  const double jdtt = jd >= 2441317.5 ? omni::time::utc_jd_to_tt_jd(jd) : jd;
  const auto [rot, rot_rate] = omni::frames::gcrf_to_ecef_matrix_and_rate(jd, jdtt);
  const Eigen::Vector3d fixed = rot * position;
  const Eigen::Vector3d fixed_velocity = rot_rate * position + rot * velocity;
  const double radius = fixed.norm();
  if (radius <= 0.0) {
    throw std::invalid_argument("position must have positive radius");
  }
  if (near_axis(fixed, radius)) {
    const auto [field, rate] =
        polar_field_and_rate(fixed, fixed_velocity, radius, g, h, nmax, &g_dot, &h_dot);
    return {rot.transpose() * field, rot_rate.transpose() * field + rot.transpose() * rate};
  }
  const double theta = std::acos(std::clamp(fixed.z() / radius, -1.0, 1.0));
  const double phi = std::atan2(fixed.y(), fixed.x());
  // The Legendre functions use the same tiny offset at the poles as
  // eval_field.
  const double safe_theta =
      (theta == 0.0) ? 1.0e-7 * kPi / 180.0 : ((theta == kPi) ? kPi - 1.0e-7 * kPi / 180.0 : theta);
  const double sinth = std::sin(safe_theta), costh = std::cos(safe_theta);
  const double cp = std::cos(phi), sp = std::sin(phi);
  const std::size_t size = static_cast<std::size_t>(nmax + 2);
  std::vector<double> p1(size, 0.0), p2(p1), pc(p1), d1(p1), d2(p1), dc(p1), e1(p1), e2(p1), ec(p1);
  std::vector<double> cm(static_cast<std::size_t>(nmax + 1), 0.0), sm(cm);
  cm[0] = 1.0;
  for (int m = 1; m <= nmax; ++m) {
    cm[m] = cm[m - 1] * cp - sm[m - 1] * sp;
    sm[m] = sm[m - 1] * cp + cm[m - 1] * sp;
  }
  p1[0] = 1.0;
  const double ri = radius / 1000.0;
  const double ar = kMagneticReferenceRadiusKm / ri;
  double arn = ar * ar;
  double br = 0.0, bt = 0.0, q = 0.0;
  double br_r = 0.0, br_t = 0.0, br_p = 0.0;
  double bt_r = 0.0, bt_t = 0.0, bt_p = 0.0;
  double q_r = 0.0, q_t = 0.0, q_p = 0.0;
  double br_c = 0.0, bt_c = 0.0, q_c = 0.0;
  for (int n = 1; n <= nmax; ++n) {
    arn *= ar;
    for (int m = 0; m <= n; ++m) {
      if (n == m) {
        pc[n] = sinth * p1[m - 1];
        dc[n] = sinth * d1[m - 1] + costh * p1[m - 1];
        ec[n] = sinth * e1[m - 1] + 2.0 * costh * d1[m - 1] - sinth * p1[m - 1];
      } else if (n == 1) {
        pc[m] = costh * p1[m];
        dc[m] = costh * d1[m] - sinth * p1[m];
        ec[m] = costh * e1[m] - 2.0 * sinth * d1[m] - costh * p1[m];
      } else {
        const double k = ((n - 1.0) * (n - 1.0) - m * m) / ((2.0 * n - 1.0) * (2.0 * n - 3.0));
        pc[m] = costh * p1[m] - k * p2[m];
        dc[m] = costh * d1[m] - sinth * p1[m] - k * d2[m];
        ec[m] = costh * e1[m] - 2.0 * sinth * d1[m] - costh * p1[m] - k * e2[m];
      }
    }
    pc[n + 1] = 0.0;
    dc[n + 1] = 0.0;
    ec[n + 1] = 0.0;
    const double radial = -(n + 2.0) / ri;
    for (int m = 0; m <= n; ++m) {
      const double cc = g(n, m) * cm[m] + h(n, m) * sm[m];
      const double ss = h(n, m) * cm[m] - g(n, m) * sm[m];
      const double cc_c = g_dot(n, m) * cm[m] + h_dot(n, m) * sm[m];
      const double ss_c = h_dot(n, m) * cm[m] - g_dot(n, m) * sm[m];
      const double term_r = arn * (n + 1.0) * cc * pc[m];
      const double term_t = -arn * cc * dc[m];
      const double term_q = -arn * m * ss * pc[m];
      br += term_r;
      bt += term_t;
      q += term_q;
      br_r += radial * term_r;
      bt_r += radial * term_t;
      q_r += radial * term_q;
      br_t += arn * (n + 1.0) * cc * dc[m];
      bt_t -= arn * cc * ec[m];
      q_t -= arn * m * ss * dc[m];
      br_p += arn * (n + 1.0) * m * ss * pc[m];
      bt_p -= arn * m * ss * dc[m];
      q_p += arn * m * m * cc * pc[m];
      br_c += arn * (n + 1.0) * cc_c * pc[m];
      bt_c -= arn * cc_c * dc[m];
      q_c -= arn * m * ss_c * pc[m];
    }
    std::swap(p2, p1);
    std::swap(p1, pc);
    std::swap(d2, d1);
    std::swap(d1, dc);
    std::swap(e2, e1);
    std::swap(e1, ec);
  }
  const double bp = q / sinth;
  const double bp_r = q_r / sinth;
  const double bp_t = q_t / sinth - q * costh / (sinth * sinth);
  const double bp_p = q_p / sinth;
  const double bp_c = q_c / sinth;

  const double st = std::sin(theta), ct = std::cos(theta);
  const Eigen::Vector3d e_r(st * cp, st * sp, ct);
  const Eigen::Vector3d e_t(ct * cp, ct * sp, -st);
  const Eigen::Vector3d e_p(-sp, cp, 0.0);
  const Eigen::Vector3d fixed_field = (br * e_r + bt * e_t + bp * e_p) * 1e-9;
  // Partials of the Earth-fixed field by radius [m], colatitude, longitude.
  const Eigen::Vector3d by_radius = (br_r * e_r + bt_r * e_t + bp_r * e_p) * 1e-12;
  const Eigen::Vector3d by_colatitude = ((br_t - bt) * e_r + (bt_t + br) * e_t + bp_t * e_p) * 1e-9;
  const Eigen::Vector3d by_longitude =
      ((br_p - bp * st) * e_r + (bt_p - bp * ct) * e_t + (bp_p + br * st + bt * ct) * e_p) * 1e-9;
  const double radius_rate = e_r.dot(fixed_velocity);
  const double colatitude_rate = e_t.dot(fixed_velocity) / radius;
  const double longitude_rate = e_p.dot(fixed_velocity) / (radius * st);
  const Eigen::Vector3d fixed_rate = by_radius * radius_rate + by_colatitude * colatitude_rate +
                                     by_longitude * longitude_rate +
                                     (br_c * e_r + bt_c * e_t + bp_c * e_p) * 1e-9;
  return {rot.transpose() * fixed_field,
          rot_rate.transpose() * fixed_field + rot.transpose() * fixed_rate};
}
} // namespace omni::environment
