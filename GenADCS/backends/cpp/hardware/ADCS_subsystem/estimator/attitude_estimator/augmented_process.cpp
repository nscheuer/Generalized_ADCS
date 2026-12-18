#include "augmented_process.hpp"
#include "../../../../helpers/math/matrix_exponential.hpp"
#include "../../../../helpers/math/vector.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace omni::hardware::estimator {
AugmentedProcess::AugmentedProcess(const ProcessModel &model, const ProcessInputs &inputs,
                                   const Layout &layout)
    : model_(model), inputs_(inputs), layout_(layout), known_torque_(inputs.end.segment<3>(14)) {}

void AugmentedProcess::set_parameters(const Eigen::VectorXd &state) {
  // SimulationSampler passes observed wheel impulse (which already includes
  // rotor acceleration) with zeroed wheel_inertias in the process model.
  // Direct callers passing raw motor commands keep non-zero wheel_inertias,
  // so subtract the rotor spin-axis inertia here to match process_model.
  if (layout_[1]) {
    const auto j = state.segment<6>(layout_[2]);
    model_.inertia << j[0], j[3], j[4], j[3], j[1], j[5], j[4], j[5], j[2];
    Eigen::Matrix3d bus = model_.inertia;
    for (Eigen::Index i = 0; i < model_.wheel_axes.rows(); ++i) {
      const Eigen::Vector3d axis = model_.wheel_axes.row(i).transpose();
      bus -= model_.wheel_inertias[i] * (axis * axis.transpose());
    }
    model_.inverse_bus = bus.inverse();
    if (!model_.inverse_bus.allFinite())
      throw std::runtime_error("singular estimated inertia during prediction");
  }
  // Estimating the dipole switches its torque on; the simulation sets the
  // same flag.
  if (layout_[3]) {
    model_.flags |= kResidualDipole;
    model_.dipole = state.segment<3>(layout_[4]);
  }
  if (layout_[5]) {
    model_.flags |= kThruster;
    inputs_.end.segment<3>(14) = known_torque_ + state.segment<3>(layout_[6]);
  }
}

std::pair<Eigen::Vector4d, Eigen::Vector3d> AugmentedProcess::predict(const Eigen::Vector4d &q,
                                                                      const Eigen::Vector3d &w,
                                                                      const Eigen::VectorXd &state,
                                                                      double dt) {
  set_parameters(state);
  return propagate(q, w, model_, inputs_, dt);
}

Eigen::MatrixXd AugmentedProcess::noise(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                        const Eigen::VectorXd &state,
                                        const Eigen::Matrix3d &acceleration_psd,
                                        const Eigen::VectorXd &aug_psd, double dt,
                                        Eigen::MatrixXd *transition) {
  set_parameters(state);
  const auto [phi, qd] = discrete_noise(q, w, acceleration_psd, model_, inputs_, dt);
  const auto n = 6 + state.size();
  Eigen::MatrixXd noise = Eigen::MatrixXd::Zero(n, n);
  noise.topLeftCorner<6, 6>() = qd;
  noise.diagonal().tail(state.size()) = aug_psd * dt;
  if (!transition)
    return noise;

  transition->setIdentity(n, n);
  transition->topLeftCorner<6, 6>() = phi;
  const auto bias_count = layout_[0];
  if (bias_count == state.size())
    return noise;

  // Only the physical parameters drive angular acceleration. The first six
  // columns use the plain model.
  Eigen::MatrixXd f = Eigen::MatrixXd::Zero(n, n);
  f.topLeftCorner<6, 6>() = error_jacobians(q, w, model_, inputs_).first;
  f.block(3, 6, 3, state.size()) = parameter_jacobian(q, w, state);
  const auto count = state.size() - bias_count;
  transition->topRightCorner(6, count) =
      omni::math::matrix_exponential(f * dt).topRightCorner(6, count);
  return noise;
}

Eigen::Vector3d AugmentedProcess::acceleration(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                               const Eigen::VectorXd &state) {
  set_parameters(state);
  return rates(q, w, inputs_.momentum, model_, inputs_, 0.0).first;
}

Eigen::MatrixXd AugmentedProcess::parameter_jacobian(const Eigen::Vector4d &q,
                                                     const Eigen::Vector3d &w,
                                                     const Eigen::VectorXd &state) {
  using omni::math::skew;
  set_parameters(state);
  const Eigen::Matrix3d &inverse = model_.inverse_bus;
  const Eigen::Matrix3d rot =
      Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix();
  Eigen::MatrixXd columns = Eigen::MatrixXd::Zero(3, state.size());
  if (layout_[1]) {
    const Eigen::Vector3d wdot = rates(q, w, inputs_.momentum, model_, inputs_, 0.0).first;
    const bool gravity = (model_.flags & kGravityGradient) != 0;
    Eigen::Vector3d radial = Eigen::Vector3d::Zero();
    double scale = 0.0;
    if (gravity) {
      const Eigen::Vector3d position = interpolate(inputs_.start, inputs_.end, 0, 0.0);
      const double r = position.norm();
      if (r == 0.0)
        throw std::invalid_argument("gravity gradient is undefined at the body's centre");
      radial = rot * (position / r);
      scale = 3.0 * model_.mu / (r * r * r);
    }
    for (int k = 0; k < 6; ++k) {
      Eigen::Matrix<double, 6, 1> unit = Eigen::Matrix<double, 6, 1>::Zero();
      unit[k] = 1.0;
      Eigen::Matrix3d basis;
      basis << unit[0], unit[3], unit[4], unit[3], unit[1], unit[5], unit[4], unit[5], unit[2];
      Eigen::Vector3d term = -(basis * wdot) - w.cross(basis * w);
      if (gravity)
        term += scale * radial.cross(basis * radial);
      // Fixed-size source and destination: GCC 15 misreads a vectorised copy into
      // a dynamic-size column as an out-of-bounds read.
      const Eigen::Vector3d column = inverse * term;
      columns.block<3, 1>(0, layout_[2] + k) = column;
    }
  }
  if (layout_[3]) {
    const Eigen::Vector3d field = interpolate(inputs_.start, inputs_.end, 6, 0.0);
    if (field.allFinite())
      columns.middleCols(layout_[4], 3) = -(inverse * skew(Eigen::Vector3d(rot * field)));
  }
  if (layout_[5])
    columns.middleCols(layout_[6], 3) = inverse;
  return columns;
}
} // namespace omni::hardware::estimator
