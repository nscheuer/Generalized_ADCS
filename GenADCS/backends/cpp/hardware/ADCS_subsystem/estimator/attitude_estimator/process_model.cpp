#include "process_model.hpp"
#include "../../../../helpers/math/matrix_exponential.hpp"
#include "../../../../helpers/math/vector.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni::hardware::estimator {
namespace {
using V3 = Eigen::Vector3d;
using V4 = Eigen::Vector4d;
using M6 = Eigen::Matrix<double, 6, 6>;
using omni::math::skew;

const std::vector<std::string> kDisturbanceNames = {"gravity_gradient", "residual_dipole", "drag",
                                                    "srp", "thruster"};
constexpr double kSolarPressure = 1361.0 / 299792458.0;
constexpr double kAstronomicalUnit = 149597870700.0;

bool positive_definite(const Eigen::Matrix3d &j) {
  if (!j.allFinite()) {
    return false;
  }
  // A singular pivot can round upward. Use the covariance roundoff scale.
  constexpr double tol = 64 * 3 * std::numeric_limits<double>::epsilon();
  const Eigen::LLT<Eigen::Matrix3d> factor(j);
  return factor.info() == Eigen::Success &&
         (factor.matrixLLT().diagonal().array().square() > tol * j.diagonal().array()).all();
}

// Use the handoff relative Frobenius tolerance, then test the tensor we store.
Eigen::Matrix3d validated_inertia(Eigen::Matrix3d j) {
  constexpr const char *error = "inertia must be a finite symmetric positive definite 3x3 matrix";
  const double scale = j.cwiseAbs().maxCoeff();
  if (!j.allFinite() || scale == 0.0) {
    throw std::invalid_argument(error);
  }
  const Eigen::Matrix3d scaled = j / scale;
  if ((scaled - scaled.transpose()).norm() > 1e-8 * scaled.norm()) {
    throw std::invalid_argument(error);
  }
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < i; ++k) {
      const double mean = 0.5 * j(i, k) + 0.5 * j(k, i);
      j(i, k) = j(k, i) = mean;
    }
  }
  if (!positive_definite(j)) {
    throw std::invalid_argument(error);
  }
  return j;
}

/// Body-from-inertial rotation of a scalar-first quaternion.
Eigen::Matrix3d rotation(const V4 &q) {
  return Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix();
}
V4 normalized(const V4 &q) { return q / q.norm(); }
V4 quaternion_derivative(const V4 &q, const V3 &w) {
  return {0.5 * (q[1] * w[0] + q[2] * w[1] + q[3] * w[2]),
          -0.5 * (q[0] * w[0] + w[1] * q[3] - w[2] * q[2]),
          -0.5 * (q[0] * w[1] + w[2] * q[1] - w[0] * q[3]),
          -0.5 * (q[0] * w[2] + w[0] * q[2] - w[1] * q[1])};
}
} // namespace

V3 interpolate(const ProcessEnvironment &start, const ProcessEnvironment &end, int k, double s) {
  return (1.0 - s) * start.segment<3>(k) + s * end.segment<3>(k);
}

PropagationOptions PropagationOptions::make(const std::string &propagation,
                                            std::optional<Eigen::Matrix3d> inertia,
                                            std::vector<std::string> disturbance_torques,
                                            std::optional<Eigen::VectorXd> control_noise) {
  PropagationOptions options;
  if (propagation == "dynamics") {
    options.propagation = Propagation::dynamics;
  } else if (propagation == "constant_rate") {
    options.propagation = Propagation::constant_rate;
  } else {
    throw std::invalid_argument("propagation must be 'dynamics' or 'constant_rate'");
  }
  if (inertia) {
    inertia = validated_inertia(*inertia);
  }
  for (std::size_t k = 0; k < disturbance_torques.size(); ++k) {
    const auto &name = disturbance_torques[k];
    if (std::find(kDisturbanceNames.begin(), kDisturbanceNames.end(), name) ==
            kDisturbanceNames.end() ||
        std::find(disturbance_torques.begin(), disturbance_torques.begin() + k, name) !=
            disturbance_torques.begin() + k) {
      throw std::invalid_argument(
          "disturbance_torques must be distinct names from gravity_gradient, "
          "residual_dipole, drag, srp, thruster");
    }
  }
  if (control_noise && (!control_noise->allFinite() || (control_noise->array() < 0.0).any())) {
    throw std::invalid_argument("control_noise must be a finite nonnegative 1-D array");
  }
  options.inertia = std::move(inertia);
  options.disturbance_torques = std::move(disturbance_torques);
  options.control_noise = std::move(control_noise);
  return options;
}

std::string PropagationOptions::propagation_name() const {
  return propagation == Propagation::dynamics ? "dynamics" : "constant_rate";
}

unsigned PropagationOptions::flags() const {
  unsigned flags = 0;
  for (const auto &name : disturbance_torques) {
    const auto it = std::find(kDisturbanceNames.begin(), kDisturbanceNames.end(), name);
    if (it != kDisturbanceNames.end()) {
      flags |= 1u << static_cast<unsigned>(it - kDisturbanceNames.begin());
    }
  }
  return flags;
}

ProcessModel::ProcessModel(unsigned flags_, const Eigen::Matrix3d &inertia_,
                           Eigen::MatrixXd wheel_axes_, Eigen::VectorXd wheel_inertias_,
                           Eigen::MatrixXd mtq_axes_, const Eigen::VectorXd &control_noise,
                           Eigen::MatrixXd normals_, Eigen::MatrixXd arms_, Eigen::VectorXd areas_,
                           Eigen::VectorXd drag_coefficients_,
                           Eigen::MatrixXd optical_coefficients_, Eigen::Vector3d dipole_,
                           double mu_)
    : flags(flags_), inertia(validated_inertia(inertia_)), wheel_axes(std::move(wheel_axes_)),
      wheel_inertias(std::move(wheel_inertias_)), mtq_axes(std::move(mtq_axes_)),
      normals(std::move(normals_)), arms(std::move(arms_)), areas(std::move(areas_)),
      drag_coefficients(std::move(drag_coefficients_)),
      optical_coefficients(std::move(optical_coefficients_)), dipole(dipole_), mu(mu_) {
  if (wheel_axes.rows() != wheel_inertias.size() ||
      (wheel_axes.rows() > 0 && wheel_axes.cols() != 3) ||
      (mtq_axes.rows() > 0 && mtq_axes.cols() != 3)) {
    throw std::invalid_argument("wheel axes and inertias must have matching lengths");
  }
  if (control_noise.size() != wheel_axes.rows() + mtq_axes.rows()) {
    throw std::invalid_argument("control_noise needs one entry per reaction "
                                "wheel then per magnetorquer");
  }
  Eigen::Matrix3d bus = inertia;
  for (Eigen::Index i = 0; i < wheel_axes.rows(); ++i) {
    const V3 axis = wheel_axes.row(i).transpose();
    bus -= wheel_inertias[i] * axis * axis.transpose();
  }
  if (!positive_definite(bus)) {
    throw std::invalid_argument(
        "estimator inertia excluding wheel rotors must be positive definite");
  }
  inverse_bus = bus.inverse();
  control_variance = control_noise.array().square().matrix();
}

ProcessInputs ProcessModel::advance(const ProcessEnvironment &environment, Eigen::VectorXd commands,
                                    Eigen::VectorXd momentum) {
  ProcessInputs inputs;
  inputs.commands = std::move(commands);
  inputs.end = environment;
  if (has_memory_) {
    inputs.start = memory_environment_;
    inputs.momentum = memory_momentum_;
  } else {
    inputs.start = environment;
    inputs.momentum = momentum;
  }
  memory_environment_ = environment;
  memory_momentum_ = std::move(momentum);
  has_memory_ = true;
  return inputs;
}

void ProcessModel::carry_momentum(const ProcessInputs &inputs, double dt,
                                  const Eigen::Vector3d &rate_change) {
  const Eigen::Index n_w = inputs.momentum.size();
  memory_momentum_ = inputs.momentum - dt * inputs.commands.head(n_w) -
                     wheel_inertias.cwiseProduct(wheel_axes * rate_change);
}

V3 body_torque(const V4 &q, const ProcessModel &model, const ProcessInputs &inputs,
               double fraction) {
  const Eigen::Index n_w = model.wheel_axes.rows();
  const Eigen::Matrix3d rot = rotation(q);
  V3 torque = V3::Zero();
  for (Eigen::Index i = 0; i < n_w; ++i) {
    torque += model.wheel_axes.row(i).transpose() * inputs.commands[i];
  }
  if (model.mtq_axes.rows() > 0 || (model.flags & kResidualDipole)) {
    const V3 field = interpolate(inputs.start, inputs.end, 6, fraction);
    if (field.allFinite()) {
      const V3 field_b = rot * field;
      if (model.mtq_axes.rows() > 0) {
        V3 moment = V3::Zero();
        for (Eigen::Index j = 0; j < model.mtq_axes.rows(); ++j) {
          moment += model.mtq_axes.row(j).transpose() * inputs.commands[n_w + j];
        }
        torque += moment.cross(field_b);
      }
      if (model.flags & kResidualDipole) {
        torque += model.dipole.cross(field_b);
      }
    }
  }
  if (model.flags & kGravityGradient) {
    const V3 position = interpolate(inputs.start, inputs.end, 0, fraction);
    const double r = position.norm();
    if (r == 0.0) {
      throw std::invalid_argument("gravity gradient is undefined at the body's centre");
    }
    if (r > 0.0) {
      const V3 radial = rot * (position / r);
      torque += (3.0 * model.mu / (r * r * r)) * radial.cross(model.inertia * radial);
    }
  }
  if (model.flags & kDrag) {
    const double density = inputs.end[12];
    const V3 v = rot * interpolate(inputs.start, inputs.end, 3, fraction);
    const double speed = v.norm();
    if (speed > 0.0 && density > 0.0) {
      for (Eigen::Index i = 0; i < model.areas.size(); ++i) {
        const V3 normal = model.normals.row(i).transpose();
        const double incidence = normal.dot(v) / speed;
        if (incidence > 0.0) {
          const V3 panel =
              -0.5 * density * speed * model.areas[i] * model.drag_coefficients[i] * incidence * v;
          torque += V3(model.arms.row(i).transpose()).cross(panel);
        }
      }
    }
  }
  if (model.flags & kSrp) {
    const V3 position = interpolate(inputs.start, inputs.end, 0, fraction);
    const V3 delta = V3(inputs.end.segment<3>(9)) - position;
    const double distance = delta.norm();
    if (distance > 0.0) {
      const V3 direction = rot * (delta / distance);
      const double ratio = kAstronomicalUnit / distance;
      const double pressure = kSolarPressure * ratio * ratio * inputs.end[13];
      for (Eigen::Index i = 0; i < model.areas.size(); ++i) {
        const V3 normal = model.normals.row(i).transpose();
        const double cosine = normal.dot(direction);
        if (cosine > 0.0) {
          const double spec = model.optical_coefficients(i, 0),
                       diff = model.optical_coefficients(i, 1),
                       absorbed = model.optical_coefficients(i, 2);
          const V3 panel =
              -pressure * model.areas[i] * cosine *
              ((absorbed + diff) * direction + (2.0 * spec * cosine + 2.0 * diff / 3.0) * normal);
          torque += V3(model.arms.row(i).transpose()).cross(panel);
        }
      }
    }
  }
  if (model.flags & kThruster) {
    torque += inputs.end.segment<3>(14);
  }
  return torque;
}

Eigen::Matrix3d body_torque_attitude_jacobian(const V4 &q, const ProcessModel &model,
                                              const ProcessInputs &inputs, double fraction) {
  using M3 = Eigen::Matrix3d;
  const Eigen::Index n_w = model.wheel_axes.rows();
  const M3 rot = rotation(q);
  M3 g = M3::Zero();
  if (model.mtq_axes.rows() > 0 || (model.flags & kResidualDipole)) {
    const V3 field = interpolate(inputs.start, inputs.end, 6, fraction);
    if (field.allFinite()) {
      V3 moment = V3::Zero();
      for (Eigen::Index j = 0; j < model.mtq_axes.rows(); ++j) {
        moment += model.mtq_axes.row(j).transpose() * inputs.commands[n_w + j];
      }
      if (model.flags & kResidualDipole) {
        moment += model.dipole;
      }
      g -= skew(moment) * skew(V3(rot * field));
    }
  }
  if (model.flags & kGravityGradient) {
    const V3 position = interpolate(inputs.start, inputs.end, 0, fraction);
    const double r = position.norm();
    if (r == 0.0) {
      throw std::invalid_argument("gravity gradient is undefined at the body's centre");
    }
    const V3 radial = rot * (position / r);
    const double scale = 3.0 * model.mu / (r * r * r);
    g -= scale * (skew(radial) * model.inertia - skew(V3(model.inertia * radial))) * skew(radial);
  }
  if (model.flags & kDrag) {
    const double density = inputs.end[12];
    const V3 v = rot * interpolate(inputs.start, inputs.end, 3, fraction);
    const double speed = v.norm();
    if (speed > 0.0 && density > 0.0) {
      const M3 rotated = skew(v);
      for (Eigen::Index i = 0; i < model.areas.size(); ++i) {
        const V3 normal = model.normals.row(i).transpose();
        const double along = normal.dot(v);
        if (along / speed > 0.0) {
          const double c = 0.5 * density * model.areas[i] * model.drag_coefficients[i];
          const M3 d_force = -c * (v * normal.transpose() + along * M3::Identity());
          g -= skew(V3(model.arms.row(i).transpose())) * d_force * rotated;
        }
      }
    }
  }
  if (model.flags & kSrp) {
    const V3 position = interpolate(inputs.start, inputs.end, 0, fraction);
    const V3 delta = V3(inputs.end.segment<3>(9)) - position;
    const double distance = delta.norm();
    if (distance > 0.0) {
      const V3 direction = rot * (delta / distance);
      const double ratio = kAstronomicalUnit / distance;
      const double pressure = kSolarPressure * ratio * ratio * inputs.end[13];
      const M3 rotated = skew(direction);
      for (Eigen::Index i = 0; i < model.areas.size(); ++i) {
        const V3 normal = model.normals.row(i).transpose();
        const double cosine = normal.dot(direction);
        if (cosine > 0.0) {
          const double spec = model.optical_coefficients(i, 0),
                       diff = model.optical_coefficients(i, 1),
                       absorbed = model.optical_coefficients(i, 2);
          const M3 d_force =
              -pressure * model.areas[i] *
              ((absorbed + diff) * (direction * normal.transpose() + cosine * M3::Identity()) +
               (4.0 * spec * cosine + 2.0 * diff / 3.0) * normal * normal.transpose());
          g -= skew(V3(model.arms.row(i).transpose())) * d_force * rotated;
        }
      }
    }
  }
  return g;
}

namespace {
// rates() with hdot written into `hdot` (sized to the wheel count).
V3 rates_into(const V4 &q, const V3 &w, const Eigen::VectorXd &h, const ProcessModel &model,
              const ProcessInputs &inputs, double fraction, Eigen::VectorXd &hdot) {
  V3 momentum = model.inertia * w;
  for (Eigen::Index i = 0; i < model.wheel_axes.rows(); ++i) {
    momentum += model.wheel_axes.row(i).transpose() * h[i];
  }
  const V3 wdot = model.inverse_bus * (body_torque(q, model, inputs, fraction) - w.cross(momentum));
  for (Eigen::Index i = 0; i < model.wheel_axes.rows(); ++i) {
    hdot[i] = -inputs.commands[i] - model.wheel_inertias[i] * model.wheel_axes.row(i).dot(wdot);
  }
  return wdot;
}
} // namespace

std::pair<V3, Eigen::VectorXd> rates(const V4 &q, const V3 &w, const Eigen::VectorXd &h,
                                     const ProcessModel &model, const ProcessInputs &inputs,
                                     double fraction) {
  Eigen::VectorXd hdot(model.wheel_axes.rows());
  const V3 wdot = rates_into(q, w, h, model, inputs, fraction, hdot);
  return {wdot, hdot};
}

namespace {
// One RK4 step over the interval fractions [f0, f1] of the inputs.
ProcessState rk4_span(const V4 &q, const V3 &w, const Eigen::VectorXd &h, const ProcessModel &model,
                      const ProcessInputs &inputs, double dt, double f0, double f1) {
  const double fm = 0.5 * (f0 + f1);
  const V4 k1q = quaternion_derivative(q, w);
  const auto [k1w, k1h] = rates(q, w, h, model, inputs, f0);
  const V4 q2 = normalized(q + 0.5 * dt * k1q);
  const V3 w2 = w + 0.5 * dt * k1w;
  const Eigen::VectorXd h2 = h + 0.5 * dt * k1h;
  const V4 k2q = quaternion_derivative(q2, w2);
  const auto [k2w, k2h] = rates(q2, w2, h2, model, inputs, fm);
  const V4 q3 = normalized(q + 0.5 * dt * k2q);
  const V3 w3 = w + 0.5 * dt * k2w;
  const Eigen::VectorXd h3 = h + 0.5 * dt * k2h;
  const V4 k3q = quaternion_derivative(q3, w3);
  const auto [k3w, k3h] = rates(q3, w3, h3, model, inputs, fm);
  const V4 q4 = normalized(q + dt * k3q);
  const V3 w4 = w + dt * k3w;
  const Eigen::VectorXd h4 = h + dt * k3h;
  const V4 k4q = quaternion_derivative(q4, w4);
  const auto [k4w, k4h] = rates(q4, w4, h4, model, inputs, f1);
  return {normalized(q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)),
          w + (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w),
          h + (dt / 6.0) * (k1h + 2.0 * k2h + 2.0 * k3h + k4h)};
}
} // namespace

ProcessState rk4_step(const V4 &q, const V3 &w, const Eigen::VectorXd &h, const ProcessModel &model,
                      const ProcessInputs &inputs, double dt) {
  return rk4_span(q, w, h, model, inputs, dt, 0.0, 1.0);
}

int substeps(const V3 &w, double dt) {
  const double angle = w.norm() * dt;
  if (!std::isfinite(angle)) {
    return 1;
  }
  return static_cast<int>(
      std::clamp(std::ceil(angle / kMaxSubstepAngle), 1.0, static_cast<double>(kMaxSubsteps)));
}

std::pair<V4, V3> propagate(const V4 &q, const V3 &w, const ProcessModel &model,
                            const ProcessInputs &inputs, double dt, int steps) {
  const int n = steps > 0 ? steps : substeps(w, dt);
  ProcessState state{q, w, inputs.momentum};
  for (int k = 0; k < n; ++k) {
    state = rk4_span(state.quaternion, state.rate, state.momentum, model, inputs, dt / n,
                     static_cast<double>(k) / n, static_cast<double>(k + 1) / n);
  }
  return {state.quaternion, state.rate};
}

// Acceleration diffusion requires only F, not the actuator columns B.
static M6 error_dynamics(const V4 &q, const V3 &w, const ProcessModel &model,
                         const ProcessInputs &inputs) {
  const Eigen::Index n_w = model.wheel_axes.rows(), n_m = model.mtq_axes.rows();
  M6 f = M6::Zero();
  f.topLeftCorner<3, 3>() = -skew(w);
  f.topRightCorner<3, 3>() = -Eigen::Matrix3d::Identity();
  V3 momentum = model.inertia * w;
  for (Eigen::Index i = 0; i < n_w; ++i) {
    momentum += model.wheel_axes.row(i).transpose() * inputs.momentum[i];
  }
  f.bottomRightCorner<3, 3>() = model.inverse_bus * (skew(momentum) - skew(w) * model.inertia);
  // With only body-fixed wheel torques, the attitude derivative is zero.
  if (model.flags != 0 || n_m > 0) {
    f.bottomLeftCorner<3, 3>() =
        model.inverse_bus * body_torque_attitude_jacobian(q, model, inputs, 0.0);
  }
  return f;
}

std::pair<M6, Eigen::MatrixXd> error_jacobians(const V4 &q, const V3 &w, const ProcessModel &model,
                                               const ProcessInputs &inputs) {
  const Eigen::Index n_w = model.wheel_axes.rows(), n_m = model.mtq_axes.rows();
  const M6 f = error_dynamics(q, w, model, inputs);
  Eigen::MatrixXd b = Eigen::MatrixXd::Zero(6, n_w + n_m);
  for (Eigen::Index i = 0; i < n_w; ++i) {
    b.block<3, 1>(3, i) = model.inverse_bus * model.wheel_axes.row(i).transpose();
  }
  if (n_m > 0) {
    const V3 field = inputs.start.segment<3>(6);
    if (field.allFinite()) {
      const V3 field_b = rotation(q) * field;
      for (Eigen::Index j = 0; j < n_m; ++j) {
        b.block<3, 1>(3, n_w + j) =
            model.inverse_bus * V3(model.mtq_axes.row(j).transpose()).cross(field_b);
      }
    }
  }
  return {f, b};
}

M6 acceleration_noise(const V4 &q, const V3 &w, const Eigen::Matrix3d &acceleration_psd,
                      const ProcessModel &model, const ProcessInputs &inputs, double dt) {
  const M6 f = error_dynamics(q, w, model, inputs);
  if (dt >= 0.0 && std::isfinite(dt) && acceleration_psd.isZero(0.0) && f.allFinite())
    return M6::Zero();
  Eigen::MatrixXd qc = Eigen::MatrixXd::Zero(6, 6);
  qc.bottomRightCorner<3, 3>() = acceleration_psd;
  return M6(omni::math::van_loan_discretize(f, qc, dt).second);
}

M6 discrete_noise(const V4 &q, const V3 &w, const Eigen::Matrix3d &acceleration_psd,
                  const ProcessModel &model, const ProcessInputs &inputs, double dt) {
  const M6 qd = acceleration_noise(q, w, acceleration_psd, model, inputs, dt);
  if (!(model.control_variance.array() > 0.0).any()) {
    return qd;
  }
  return qd + held_command_noise(error_transition(q, w, model, inputs, dt).gamma, model);
}

Eigen::MatrixXd held_command_noise(const Eigen::MatrixXd &gamma, const ProcessModel &model) {
  Eigen::MatrixXd noise = Eigen::MatrixXd::Zero(gamma.rows(), gamma.rows());
  for (Eigen::Index k = 0; k < model.control_variance.size(); ++k) {
    noise += model.control_variance[k] * gamma.col(k) * gamma.col(k).transpose();
  }
  return 0.5 * (noise + noise.transpose());
}

Eigen::Matrix<double, 4, 3> quaternion_error_basis(const V4 &q) {
  Eigen::Matrix<double, 4, 3> g;
  g.row(0) = -0.5 * q.tail<3>().transpose();
  g.bottomRows<3>() = 0.5 * (q[0] * Eigen::Matrix3d::Identity() - skew(V3(q.tail<3>())));
  return g;
}

namespace {
// parameter_rate_jacobian written into `columns` (3 x count).
void parameter_rate_columns(const V4 &q, const V3 &w, const V3 &wdot, const ProcessModel &model,
                            const ProcessInputs &inputs, double fraction,
                            const AugmentedLayout &layout, Eigen::Ref<Eigen::MatrixXd> columns) {
  const Eigen::Matrix3d &inverse = model.inverse_bus;
  const Eigen::Matrix3d rot = rotation(q);
  columns.setZero();
  if (layout.estimate_inertia) {
    const bool gravity = (model.flags & kGravityGradient) != 0;
    V3 radial = V3::Zero();
    double scale = 0.0;
    if (gravity) {
      const V3 position = interpolate(inputs.start, inputs.end, 0, fraction);
      const double r = position.norm();
      if (r == 0.0)
        throw std::invalid_argument("gravity gradient is undefined at the body's centre");
      radial = rot * (position / r);
      scale = 3.0 * model.mu / (r * r * r);
    }
    for (int k = 0; k < 6; ++k) {
      Eigen::Matrix<double, 6, 1> unit = Eigen::Matrix<double, 6, 1>::Zero();
      unit[k] = 1.0;
      Eigen::Matrix3d basis;
      basis << unit[0], unit[3], unit[4], unit[3], unit[1], unit[5], unit[4], unit[5], unit[2];
      V3 term = -(basis * wdot) - w.cross(basis * w);
      if (gravity)
        term += scale * radial.cross(basis * radial);
      const V3 column = inverse * term;
      columns.block<3, 1>(0, layout.idx_inertia + k) = column;
    }
  }
  if (layout.estimate_residual_dipole) {
    const V3 field = interpolate(inputs.start, inputs.end, 6, fraction);
    if (field.allFinite()) {
      const Eigen::Matrix3d block = -(inverse * skew(V3(rot * field)));
      columns.block<3, 3>(0, layout.idx_dipole) = block;
    }
  }
  if (layout.estimate_external_torque)
    columns.block<3, 3>(0, layout.idx_torque) = inverse;
}
} // namespace

Eigen::MatrixXd parameter_rate_jacobian(const V4 &q, const V3 &w, const V3 &wdot,
                                        const ProcessModel &model, const ProcessInputs &inputs,
                                        double fraction, const AugmentedLayout &layout,
                                        Eigen::Index count) {
  Eigen::MatrixXd columns(3, count);
  parameter_rate_columns(q, w, wdot, model, inputs, fraction, layout, columns);
  return columns;
}

namespace {
// d quaternion_derivative(q, w) / dq (4x4), linear in w.
Eigen::Matrix4d quaternion_derivative_jacobian(const V3 &w) {
  Eigen::Matrix4d a = Eigen::Matrix4d::Zero();
  a.block<1, 3>(0, 1) = 0.5 * w.transpose();
  a.block<3, 1>(1, 0) = -0.5 * w;
  a.block<3, 3>(1, 1) = -0.5 * skew(w);
  return a;
}
// d quaternion_derivative(q, w) / dw (4x3).
Eigen::Matrix<double, 4, 3> quaternion_rate_matrix(const V4 &q) {
  Eigen::Matrix<double, 4, 3> g;
  g << q[1], q[2], q[3], -q[0], -q[3], q[2], q[3], -q[0], -q[1], -q[2], q[1], -q[0];
  return 0.5 * g;
}
// d (v / |v|) / dv.
Eigen::Matrix4d normalization_jacobian(const V4 &v) {
  const double m = v.norm();
  return Eigen::Matrix4d::Identity() / m - v * v.transpose() / (m * m * m);
}

// Buffers of the sensitivity chain, sized once per propagate_sensitivity call
// and reused by every stage of every substep: the stage Jacobians (a, b),
// the stage tangent derivatives d1..d4, the tangent at the current stage, the
// normalised quaternion rows, the wheel rows of (a, b), the stage wheel
// momentum and the stage wheel-momentum rates.
struct SensitivityWorkspace {
  SensitivityWorkspace(Eigen::Index n_w, Eigen::Index cols)
      : a(7 + n_w, 7 + n_w), b(7 + n_w, cols), d1(7 + n_w, cols), d2(7 + n_w, cols),
        d3(7 + n_w, cols), d4(7 + n_w, cols), stage(7 + n_w, cols), top(4, cols), a_row(7 + n_w),
        b_row(cols), h(n_w), k1h(n_w), k2h(n_w), k3h(n_w), k4h(n_w) {}
  Eigen::MatrixXd a, b, d1, d2, d3, d4, stage;
  Eigen::Matrix<double, 4, Eigen::Dynamic> top;
  Eigen::RowVectorXd a_row, b_row;
  Eigen::VectorXd h, k1h, k2h, k3h, k4h;
};

// (A, B) of the rates [qdot, wdot, hdot] at one RK4 stage, into
// (workspace.a, workspace.b): A = d rates / d [q, w, h] in the raw
// components, the attitude columns J_bus^-1 d(tau)/d(dtheta) 4 G(q)^T, exact
// along the unit sphere where every stage quaternion moves; B the explicit
// derivatives with respect to the columns [n_seed directions, commands,
// parameters].
void stage_jacobians(const V4 &q, const V3 &w, const Eigen::VectorXd &h, const V3 &wdot,
                     const ProcessModel &model, const ProcessInputs &inputs, double fraction,
                     const AugmentedLayout &layout, Eigen::Index n_seed, Eigen::Index count,
                     SensitivityWorkspace &workspace) {
  const Eigen::Index n_w = model.wheel_axes.rows(), n_m = model.mtq_axes.rows();
  const Eigen::Matrix3d &inverse = model.inverse_bus;
  Eigen::MatrixXd &a = workspace.a, &b = workspace.b;
  a.setZero(7 + n_w, 7 + n_w);
  b.setZero(7 + n_w, n_seed + n_w + n_m + count);
  a.topLeftCorner<4, 4>() = quaternion_derivative_jacobian(w);
  a.block<4, 3>(0, 4) = quaternion_rate_matrix(q);
  V3 momentum = model.inertia * w;
  for (Eigen::Index i = 0; i < n_w; ++i) {
    momentum += model.wheel_axes.row(i).transpose() * h[i];
  }
  const Eigen::Matrix3d gyro = inverse * (skew(momentum) - skew(w) * model.inertia);
  a.block<3, 3>(4, 4) = gyro;
  for (Eigen::Index i = 0; i < n_w; ++i) {
    const V3 axis = model.wheel_axes.row(i).transpose();
    const V3 coupling = -(inverse * w.cross(axis));
    const V3 torque = inverse * axis;
    a.block<3, 1>(4, 7 + i) = coupling;
    b.block<3, 1>(4, n_seed + i) = torque;
  }
  // With only body-fixed wheel torques, the attitude derivative is zero.
  if (model.flags != 0 || n_m > 0) {
    const Eigen::Matrix<double, 3, 4> attitude =
        inverse * body_torque_attitude_jacobian(q, model, inputs, fraction) *
        (4.0 * quaternion_error_basis(q).transpose());
    a.block<3, 4>(4, 0) = attitude;
  }
  if (n_m > 0) {
    const V3 field = interpolate(inputs.start, inputs.end, 6, fraction);
    if (field.allFinite()) {
      const V3 field_b = rotation(q) * field;
      for (Eigen::Index j = 0; j < n_m; ++j) {
        const V3 column = inverse * V3(model.mtq_axes.row(j).transpose()).cross(field_b);
        b.block<3, 1>(4, n_seed + n_w + j) = column;
      }
    }
  }
  if (count > 0) {
    parameter_rate_columns(q, w, wdot, model, inputs, fraction, layout,
                           b.block(4, n_seed + n_w + n_m, 3, count));
  }
  for (Eigen::Index i = 0; i < n_w; ++i) {
    const Eigen::RowVector3d axis = model.wheel_axes.row(i);
    const double rotor = model.wheel_inertias[i];
    workspace.a_row.noalias() = -rotor * (axis * a.middleRows(4, 3));
    workspace.b_row.noalias() = -rotor * (axis * b.middleRows(4, 3));
    a.row(7 + i) = workspace.a_row;
    b.row(7 + i) = workspace.b_row;
    b(7 + i, n_seed + i) -= 1.0;
  }
}

// d = A t + B of one stage, the tangent derivative.
void stage_derivative(const Eigen::MatrixXd &t, const SensitivityWorkspace &workspace,
                      Eigen::MatrixXd &d) {
  d.noalias() = workspace.a * t;
  d += workspace.b;
}

// The quaternion rows of t through the normalisation Jacobian at v.
void normalize_rows(const V4 &v, Eigen::MatrixXd &t, SensitivityWorkspace &workspace) {
  workspace.top.noalias() = normalization_jacobian(v) * t.topRows<4>();
  t.topRows<4>() = workspace.top;
}

// rk4_span and the forward sensitivity t of [q, w, h], both updated in place:
// d_i = A_i t_i + B_i for the stage rates, t + c dt d_i for the next stage,
// and the normalisation Jacobian on the quaternion rows wherever the
// quaternion is renormalised.
void rk4_span_sensitivity(ProcessState &state, Eigen::MatrixXd &t, const ProcessModel &model,
                          const ProcessInputs &inputs, double dt, double f0, double f1,
                          const AugmentedLayout &layout, Eigen::Index n_seed, Eigen::Index count,
                          SensitivityWorkspace &ws) {
  const double fm = 0.5 * (f0 + f1);
  const V4 q = state.quaternion;
  const V3 w = state.rate;
  Eigen::VectorXd &h = state.momentum;
  const V4 k1q = quaternion_derivative(q, w);
  const V3 k1w = rates_into(q, w, h, model, inputs, f0, ws.k1h);
  stage_jacobians(q, w, h, k1w, model, inputs, f0, layout, n_seed, count, ws);
  stage_derivative(t, ws, ws.d1);
  const V4 v2 = q + 0.5 * dt * k1q;
  const V4 q2 = normalized(v2);
  const V3 w2 = w + 0.5 * dt * k1w;
  ws.h = h + 0.5 * dt * ws.k1h;
  ws.stage = t + 0.5 * dt * ws.d1;
  normalize_rows(v2, ws.stage, ws);
  const V4 k2q = quaternion_derivative(q2, w2);
  const V3 k2w = rates_into(q2, w2, ws.h, model, inputs, fm, ws.k2h);
  stage_jacobians(q2, w2, ws.h, k2w, model, inputs, fm, layout, n_seed, count, ws);
  stage_derivative(ws.stage, ws, ws.d2);
  const V4 v3 = q + 0.5 * dt * k2q;
  const V4 q3 = normalized(v3);
  const V3 w3 = w + 0.5 * dt * k2w;
  ws.h = h + 0.5 * dt * ws.k2h;
  ws.stage = t + 0.5 * dt * ws.d2;
  normalize_rows(v3, ws.stage, ws);
  const V4 k3q = quaternion_derivative(q3, w3);
  const V3 k3w = rates_into(q3, w3, ws.h, model, inputs, fm, ws.k3h);
  stage_jacobians(q3, w3, ws.h, k3w, model, inputs, fm, layout, n_seed, count, ws);
  stage_derivative(ws.stage, ws, ws.d3);
  const V4 v4 = q + dt * k3q;
  const V4 q4 = normalized(v4);
  const V3 w4 = w + dt * k3w;
  ws.h = h + dt * ws.k3h;
  ws.stage = t + dt * ws.d3;
  normalize_rows(v4, ws.stage, ws);
  const V4 k4q = quaternion_derivative(q4, w4);
  const V3 k4w = rates_into(q4, w4, ws.h, model, inputs, f1, ws.k4h);
  stage_jacobians(q4, w4, ws.h, k4w, model, inputs, f1, layout, n_seed, count, ws);
  stage_derivative(ws.stage, ws, ws.d4);
  const V4 v_next = q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);
  t += (dt / 6.0) * (ws.d1 + 2.0 * ws.d2 + 2.0 * ws.d3 + ws.d4);
  normalize_rows(v_next, t, ws);
  state.quaternion = normalized(v_next);
  state.rate = w + (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w);
  h += (dt / 6.0) * (ws.k1h + 2.0 * ws.k2h + 2.0 * ws.k3h + ws.k4h);
}
} // namespace

Sensitivity propagate_sensitivity(const V4 &q, const V3 &w, const Eigen::MatrixXd &seed,
                                  const ProcessModel &model, const ProcessInputs &inputs, double dt,
                                  int steps, const AugmentedLayout &layout, Eigen::Index count) {
  if (seed.rows() != 7) {
    throw std::invalid_argument("seed must have seven rows (q, w)");
  }
  const int n = steps > 0 ? steps : substeps(w, dt);
  const Eigen::Index n_w = model.wheel_axes.rows();
  const Eigen::Index n_u = n_w + model.mtq_axes.rows();
  const Eigen::Index n_seed = seed.cols();
  ProcessState state{q, w, inputs.momentum};
  Eigen::MatrixXd tangent = Eigen::MatrixXd::Zero(7 + n_w, n_seed + n_u + count);
  tangent.topLeftCorner(7, n_seed) = seed;
  SensitivityWorkspace workspace(n_w, tangent.cols());
  for (int k = 0; k < n; ++k) {
    rk4_span_sensitivity(state, tangent, model, inputs, dt / n, static_cast<double>(k) / n,
                         static_cast<double>(k + 1) / n, layout, n_seed, count, workspace);
  }
  return {state.quaternion, state.rate, tangent.topRows(7)};
}

ErrorTransition error_transition(const V4 &q, const V3 &w, const ProcessModel &model,
                                 const ProcessInputs &inputs, double dt,
                                 const AugmentedLayout &layout, Eigen::Index count) {
  Eigen::MatrixXd seed = Eigen::MatrixXd::Zero(7, 6);
  seed.topLeftCorner<4, 3>() = quaternion_error_basis(q);
  seed.bottomRightCorner<3, 3>().setIdentity();
  const Sensitivity s = propagate_sensitivity(q, w, seed, model, inputs, dt, 0, layout, count);
  Eigen::MatrixXd full(6, s.jacobian.cols());
  full.topRows<3>() =
      (4.0 * quaternion_error_basis(s.quaternion).transpose()) * s.jacobian.topRows<4>();
  full.bottomRows<3>() = s.jacobian.bottomRows<3>();
  const Eigen::Index n_u = model.wheel_axes.rows() + model.mtq_axes.rows();
  return {s.quaternion, s.rate, full.leftCols<6>(), full.middleCols(6, n_u), full.rightCols(count)};
}
} // namespace omni::hardware::estimator
