#pragma once

#include "attitude_mekf.hpp"
#include "base.hpp"

#include <Eigen/Core>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace omni::hardware::estimator {

Eigen::Vector4d quest(const Eigen::MatrixXd &bodies,
                      const Eigen::MatrixXd &references,
                      const Eigen::VectorXd &weights);

Eigen::Matrix3d triad(const Eigen::Vector3d &b1, const Eigen::Vector3d &b2,
                      const Eigen::Vector3d &r1, const Eigen::Vector3d &r2);

class AttitudeQUEST : public AttitudeEstimator {
public:
  explicit AttitudeQUEST(std::optional<Eigen::VectorXd> weights = std::nullopt,
                         std::set<std::string> record = {});

  Eigen::Vector4d resolve(const Eigen::MatrixXd &bodies,
                          const Eigen::MatrixXd &references) const;

  const std::optional<Eigen::VectorXd> weights;
};

class AttitudeTRIAD : public AttitudeEstimator {
public:
  explicit AttitudeTRIAD(std::set<std::string> record = {});

  Eigen::Vector4d resolve(const Eigen::Vector3d &b1, const Eigen::Vector3d &b2,
                          const Eigen::Vector3d &r1,
                          const Eigen::Vector3d &r2) const;
};

// Recursive QUEST (REQUEST, Bar-Itzhack 1996): QUEST on a memory of the
// directions of earlier ticks, turned with the gyroscope rate and faded by
// `rho`; see the Python AttitudeREQUEST. `weights` holds one weight per
// sensor of the ADCS subsystem.
class AttitudeREQUEST : public AttitudeEstimator {
public:
  explicit AttitudeREQUEST(double rho = 1.0,
                           std::optional<Eigen::VectorXd> weights = std::nullopt,
                           std::set<std::string> record = {});

  const double rho;
  const std::optional<Eigen::VectorXd> weights;
};

// REQUEST memory: [m, n, B (9), F (9), U (9), G (9), N (9), X (9)], matrices
// row-major. F is the body-frame information, G the inertial-frame information
// of the same references (never turned by the gyro), N the body-frame noise of
// the rate that turns the memory over the next tick. X is the cross covariance
// between the weighted attitude error and the held rate error.
inline constexpr Eigen::Index REQUEST_MEMORY_SIZE = 56;

/// Body rate from the last enabled gyro with a complete, unsaturated reading.
bool determination_rate(const Eigen::VectorXd &readings, const std::vector<Sensor> &sensors,
                        Eigen::Vector3d &rate);

void step_determination(int kind, Eigen::Vector4d &q, Eigen::Vector3d &w,
                        Eigen::MatrixXd &covariance,
                        const Eigen::VectorXd &readings,
                        const std::vector<Sensor> &sensors,
                        const Eigen::Vector3d &mag_ref,
                        const Eigen::Vector3d &sun_ref,
                        const Eigen::Vector3d &earth_ref,
                        const Eigen::VectorXd &weights);

// One REQUEST tick: turn `memory` over `dt` with the previous rate `w`, add
// this tick's directions and solve. Without a solution the attitude is held
// and the attitude block of `covariance` is NaN; the other blocks are
// untouched. An all-zero `memory` is empty.
void step_request(Eigen::Vector4d &q, Eigen::Vector3d &w,
                  Eigen::MatrixXd &covariance, Eigen::VectorXd &memory,
                  double rho, double dt, const Eigen::VectorXd &readings,
                  const std::vector<Sensor> &sensors,
                  const Eigen::Vector3d &mag_ref,
                  const Eigen::Vector3d &sun_ref,
                  const Eigen::Vector3d &earth_ref,
                  const Eigen::VectorXd &weights);

} // namespace omni::hardware::estimator
