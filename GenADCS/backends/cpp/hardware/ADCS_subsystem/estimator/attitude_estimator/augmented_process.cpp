#include "augmented_process.hpp"
#include "../../../../helpers/math/matrix_exponential.hpp"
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
  if (layout_.estimate_inertia) {
    const auto j = state.segment<6>(layout_.idx_inertia);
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
  if (layout_.estimate_residual_dipole)
    model_.dipole = state.segment<3>(layout_.idx_dipole);
  if (layout_.estimate_external_torque) {
    model_.flags |= kThruster;
    inputs_.end.segment<3>(14) = known_torque_ + state.segment<3>(layout_.idx_torque);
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
  const auto bias_count = layout_.n_bias;
  if (bias_count == state.size())
    return noise;

  // Differentiate only the physical parameters. Bias random walks do not
  // drive angular acceleration. The first six columns use the plain model.
  Eigen::MatrixXd f = Eigen::MatrixXd::Zero(n, n);
  f.topLeftCorner<6, 6>() = error_jacobians(q, w, model_, inputs_).first;
  auto acceleration = [&](const Eigen::VectorXd &parameters) {
    set_parameters(parameters);
    return rates(q, w, inputs_.momentum, model_, inputs_, 0.0).first;
  };
  for (Eigen::Index j = bias_count; j < state.size(); ++j) {
    const double delta = 1e-6 * std::max(1.0, std::abs(state[j]));
    Eigen::VectorXd perturbed = state;
    perturbed[j] += delta;
    const Eigen::Vector3d plus = acceleration(perturbed);
    perturbed[j] = state[j] - delta;
    const Eigen::Vector3d minus = acceleration(perturbed);
    f.block<3, 1>(3, 6 + j) = (plus - minus) / (2.0 * delta);
  }
  const auto count = state.size() - bias_count;
  transition->topRightCorner(6, count) =
      omni::math::matrix_exponential(f * dt).topRightCorner(6, count);
  return noise;
}
} // namespace omni::hardware::estimator
