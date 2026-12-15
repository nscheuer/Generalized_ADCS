#pragma once
// Orbit estimators on GNSS readings: shared contract and kernels.
//
// The estimate is x = [r, v] in GCRF (m, m/s) with a 6x6 covariance.
// References: Montenbruck & Gill, Satellite Orbits (2000), chs. 3, 7, 8;
// Tapley, Schutz & Born, Statistical Orbit Determination (2004), ch. 4.
#include "../../../../environment/gravity/j_gravity_model.hpp"
#include <Eigen/Dense>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace omni::hardware::estimator::orbit {
using Vector6 = Eigen::Matrix<double, 6, 1>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;

// Earth constants of the GenADCS J-gravity model (environment/gravity).
inline constexpr double kEarthMu = omni::environment::kEarthGravityMuM3S2;
inline constexpr double kEarthRadius =
    omni::environment::kEarthGravityReferenceRadiusM;
inline constexpr double kEarthJ2 = omni::environment::kEarthZonalCoefficients[0];

inline constexpr int kOrbitNone = 0;
inline constexpr int kOrbitGNSS = 1;
inline constexpr int kOrbitEKF = 2;
inline constexpr int kOrbitRecordWidth = 42;

/// Run-time orbit estimate. `valid` is false before a pass-through has seen
/// a reading; `predicted` is set once the estimate has been used, after which
/// an update predicts over dt first.
struct OrbitEstimate {
  Eigen::Vector3d position = Eigen::Vector3d::Constant(
      std::numeric_limits<double>::quiet_NaN());
  Eigen::Vector3d velocity = Eigen::Vector3d::Constant(
      std::numeric_limits<double>::quiet_NaN());
  Matrix6 covariance = Matrix6::Constant(
      std::numeric_limits<double>::quiet_NaN());
  double julian_date = std::numeric_limits<double>::quiet_NaN();
  bool valid = false;
  bool predicted = false;
  Vector6 state() const;
};

/// One GNSS reading [r, v] (GCRF) and its 6x6 sensor-frame covariance.
struct OrbitMeasurement {
  Vector6 value;
  Matrix6 noise;
};

/// Time derivative of [r, v] for point-mass gravity plus J2 when degree >= 2.
Vector6 two_body_derivative(const Vector6 &x, int gravity_degree);
/// Gravity gradient da/dr of two_body_derivative.
Eigen::Matrix3d two_body_gradient(const Eigen::Vector3d &position,
                                  int gravity_degree);
/// One RK4 step of two_body_derivative and the exact Jacobian of that step.
std::pair<Vector6, Matrix6> rk4_state_and_stm(const Vector6 &x, double dt,
                                              int gravity_degree);
/// GCRF covariance of one reading. With ecef_axes the diagonal of each 3x3
/// block is a per-axis ECEF variance rotated into GCRF at julian_date.
Matrix6 measurement_covariance(const Matrix6 &noise, bool ecef_axes,
                               double julian_date);
/// Advance an estimate in place: kind 1 copies the first finite reading,
/// kind 2 predicts (RK4 + STM, then adds Q) and applies each finite reading
/// with a Joseph-form update.
void orbit_update(int kind, OrbitEstimate &estimate, const Matrix6 &process_noise,
                  int gravity_degree, bool ecef_axes, double dt,
                  const std::vector<OrbitMeasurement> &measurements,
                  double julian_date);

/// Validated configuration shared by OrbitGNSS and OrbitEKF.
class OrbitEstimator {
public:
  virtual ~OrbitEstimator() = default;
  virtual int kind() const { return kOrbitNone; }
  OrbitEstimate prepare() const;
  OrbitEstimate update(const OrbitEstimate &estimate,
                       const std::vector<OrbitMeasurement> &measurements,
                       double dt, double julian_date) const;
  bool ecef_axes() const { return measurement_noise_frame == "ecef"; }
  const Eigen::Vector3d position;
  const Eigen::Vector3d velocity;
  const Matrix6 covariance;
  const Matrix6 process_noise;
  const int gravity_degree;
  const std::string measurement_noise_frame;
  const std::set<std::string> record;

protected:
  OrbitEstimator(Eigen::Vector3d position, Eigen::Vector3d velocity,
                 Matrix6 covariance, Matrix6 process_noise, int gravity_degree,
                 std::string measurement_noise_frame,
                 std::set<std::string> record, bool require_finite);
};
} // namespace omni::hardware::estimator::orbit
