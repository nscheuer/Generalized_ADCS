#pragma once
// Independent references for the native orbit-estimator tests: the IAU 2000
// Earth rotation angle, a Keplerian truth from Kepler's equation (Newton on
// E), and a fixed-step RK4 on the repository's J-gravity kernel.
#include "environment/gravity/j_gravity_model.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <random>

namespace orbit_test {
using Vector6 = Eigen::Matrix<double, 6, 1>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
constexpr double kMu = 3.986004415e14;
constexpr double kRe = 6378137.0;
constexpr double kJ2 = 1.082626173852222e-3;
constexpr double kPi = 3.14159265358979323846;

inline Eigen::Vector3d accel(const Eigen::Vector3d &r, bool j2) {
  Eigen::VectorXd zonals = Eigen::VectorXd::Zero(5);
  if (j2)
    zonals[0] = kJ2;
  return omni::environment::gravity_acceleration_inertial_m_s2(r, 0.0, kMu, kRe,
                                                               zonals);
}

inline Vector6 rk4_reference(const Vector6 &x, double h, bool j2) {
  auto f = [&](const Vector6 &s) {
    Vector6 d;
    d.head<3>() = s.tail<3>();
    d.tail<3>() = accel(s.head<3>(), j2);
    return d;
  };
  const Vector6 k1 = f(x);
  const Vector6 k2 = f(x + 0.5 * h * k1);
  const Vector6 k3 = f(x + 0.5 * h * k2);
  const Vector6 k4 = f(x + h * k3);
  return x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4);
}

inline double era(double jd_ut1) {
  const double turns =
      0.7790572732640 + 1.00273781191135448 * (jd_ut1 - 2451545.0);
  return 2.0 * kPi * (turns - std::floor(turns));
}

inline Eigen::Matrix3d rz(double a) {
  Eigen::Matrix3d m;
  m << std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a), 0, 0, 0, 1;
  return m;
}
inline Eigen::Matrix3d rx(double a) {
  Eigen::Matrix3d m;
  m << 1, 0, 0, 0, std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a);
  return m;
}

inline Vector6 kepler_state(double t) {
  const double a = 6.878e6, e = 0.01, inc = 51.6 * kPi / 180.0, raan = 0.3,
               argp = 1.1, m0 = 0.2;
  const double n = std::sqrt(kMu / (a * a * a));
  const double mean = m0 + n * t;
  double ecc = mean;
  for (int i = 0; i < 30; ++i)
    ecc -= (ecc - e * std::sin(ecc) - mean) / (1.0 - e * std::cos(ecc));
  const double root = std::sqrt(1.0 - e * e);
  const Eigen::Vector3d r_pf(a * (std::cos(ecc) - e), a * root * std::sin(ecc), 0);
  const double scale = std::sqrt(kMu * a) / (a * (1.0 - e * std::cos(ecc)));
  const Eigen::Vector3d v_pf(-scale * std::sin(ecc), scale * root * std::cos(ecc), 0);
  const Eigen::Matrix3d rot = rz(raan) * rx(inc) * rz(argp);
  Vector6 x;
  x.head<3>() = rot * r_pf;
  x.tail<3>() = rot * v_pf;
  return x;
}

inline Vector6 normals(std::mt19937_64 &rng) {
  std::normal_distribution<double> n(0.0, 1.0);
  Vector6 v;
  for (int i = 0; i < 6; ++i)
    v[i] = n(rng);
  return v;
}
} // namespace orbit_test
