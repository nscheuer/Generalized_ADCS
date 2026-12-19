#include "augmented_process.hpp"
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
  // Estimating the dipole switches its torque on; the simulation sets the
  // same flag.
  if (layout_.estimate_residual_dipole) {
    model_.flags |= kResidualDipole;
    model_.dipole = state.segment<3>(layout_.idx_dipole);
  }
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
                                        const Eigen::VectorXd &aug_psd, double dt) {
  set_parameters(state);
  const auto n = 6 + state.size();
  Eigen::MatrixXd noise = Eigen::MatrixXd::Zero(n, n);
  noise.topLeftCorner<6, 6>() = discrete_noise(q, w, acceleration_psd, model_, inputs_, dt);
  noise.diagonal().tail(state.size()) = aug_psd * dt;
  return noise;
}

AugmentedProcess::Linearised
AugmentedProcess::linearise(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                            const Eigen::VectorXd &state, const Eigen::Matrix3d &acceleration_psd,
                            const Eigen::VectorXd &aug_psd, double dt) {
  set_parameters(state);
  const ErrorTransition t = error_transition(q, w, model_, inputs_, dt, layout_, state.size());
  const auto n = 6 + state.size();
  Linearised result{t.quaternion, t.rate, Eigen::MatrixXd::Identity(n, n),
                    Eigen::MatrixXd::Zero(n, n)};
  result.transition.topLeftCorner<6, 6>() = t.phi;
  result.transition.topRightCorner(6, state.size()) = t.parameters;
  const Eigen::Matrix<double, 6, 6> qd =
      acceleration_noise(q, w, acceleration_psd, model_, inputs_, dt) +
      held_command_noise(t.gamma, model_);
  result.noise.topLeftCorner<6, 6>() = qd;
  result.noise.diagonal().tail(state.size()) = aug_psd * dt;
  return result;
}

Eigen::Vector3d AugmentedProcess::acceleration(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                               const Eigen::VectorXd &state) {
  set_parameters(state);
  return rates(q, w, inputs_.momentum, model_, inputs_, 0.0).first;
}

Eigen::MatrixXd AugmentedProcess::parameter_jacobian(const Eigen::Vector4d &q,
                                                     const Eigen::Vector3d &w,
                                                     const Eigen::VectorXd &state) {
  set_parameters(state);
  const Eigen::Vector3d wdot = layout_.estimate_inertia
                                   ? rates(q, w, inputs_.momentum, model_, inputs_, 0.0).first
                                   : Eigen::Vector3d::Zero();
  return parameter_rate_jacobian(q, w, wdot, model_, inputs_, 0.0, layout_, state.size());
}
} // namespace omni::hardware::estimator
