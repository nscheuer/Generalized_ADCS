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

void step_determination(int kind, Eigen::Vector4d &q, Eigen::Vector3d &w,
                        Eigen::MatrixXd &covariance,
                        const Eigen::VectorXd &readings,
                        const std::vector<Sensor> &sensors,
                        const Eigen::Vector3d &mag_ref,
                        const Eigen::Vector3d &sun_ref,
                        const Eigen::Vector3d &earth_ref,
                        const Eigen::VectorXd &weights);

} // namespace omni::hardware::estimator
