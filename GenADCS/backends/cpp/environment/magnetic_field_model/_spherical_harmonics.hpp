#pragma once
#include <Eigen/Dense>
namespace omni::environment {
Eigen::Vector3d eval_field(const Eigen::Vector3d &position, double jd,
                           const Eigen::MatrixXd &g, const Eigen::MatrixXd &h,
                           int nmax);
}
