#include "process_model.hpp"
#include "../../../../helpers/math/vector.hpp"
#include "../../../../helpers/math/matrix_exponential.hpp"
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

const std::vector<std::string> kDisturbanceNames = {
    "gravity_gradient", "residual_dipole", "drag", "srp", "thruster"};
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
         (factor.matrixLLT().diagonal().array().square() >
          tol * j.diagonal().array()).all();
}

// Use the handoff relative Frobenius tolerance, then test the tensor we store.
Eigen::Matrix3d validated_inertia(Eigen::Matrix3d j) {
  constexpr const char *error =
      "inertia must be a finite symmetric positive definite 3x3 matrix";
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
  return Eigen::Quaterniond(q[0], q[1], q[2], q[3])
      .normalized()
      .toRotationMatrix();
}
V4 normalized(const V4 &q) { return q / q.norm(); }
V4 quaternion_derivative(const V4 &q, const V3 &w) {
  return {0.5 * (q[1] * w[0] + q[2] * w[1] + q[3] * w[2]),
          -0.5 * (q[0] * w[0] + w[1] * q[3] - w[2] * q[2]),
          -0.5 * (q[0] * w[1] + w[2] * q[1] - w[0] * q[3]),
          -0.5 * (q[0] * w[2] + w[0] * q[2] - w[1] * q[1])};
}
} // namespace

V3 interpolate(const ProcessEnvironment &start, const ProcessEnvironment &end, int k,
               double s) {
  return (1.0 - s) * start.segment<3>(k) + s * end.segment<3>(k);
}

PropagationOptions
PropagationOptions::make(const std::string &propagation,
                         std::optional<Eigen::Matrix3d> inertia,
                         std::vector<std::string> disturbance_torques,
                         std::optional<Eigen::VectorXd> control_noise) {
  PropagationOptions options;
  if (propagation == "dynamics") {
    options.propagation = Propagation::dynamics;
  } else if (propagation == "constant_rate") {
    options.propagation = Propagation::constant_rate;
  } else {
    throw std::invalid_argument(
        "propagation must be 'dynamics' or 'constant_rate'");
  }
  if (inertia) {
    inertia = validated_inertia(*inertia);
  }
  for (std::size_t k = 0; k < disturbance_torques.size(); ++k) {
    const auto &name = disturbance_torques[k];
    if (std::find(kDisturbanceNames.begin(), kDisturbanceNames.end(), name) ==
            kDisturbanceNames.end() ||
        std::find(disturbance_torques.begin(), disturbance_torques.begin() + k,
                  name) != disturbance_torques.begin() + k) {
      throw std::invalid_argument(
          "disturbance_torques must be distinct names from gravity_gradient, "
          "residual_dipole, drag, srp, thruster");
    }
  }
  if (control_noise &&
      (!control_noise->allFinite() || (control_noise->array() < 0.0).any())) {
    throw std::invalid_argument(
        "control_noise must be a finite nonnegative 1-D array");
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
    const auto it =
        std::find(kDisturbanceNames.begin(), kDisturbanceNames.end(), name);
    if (it != kDisturbanceNames.end()) {
      flags |= 1u << static_cast<unsigned>(it - kDisturbanceNames.begin());
    }
  }
  return flags;
}

ProcessModel::ProcessModel(unsigned flags_, const Eigen::Matrix3d &inertia_,
                           Eigen::MatrixXd wheel_axes_,
                           Eigen::VectorXd wheel_inertias_,
                           Eigen::MatrixXd mtq_axes_,
                           const Eigen::VectorXd &control_noise,
                           Eigen::MatrixXd normals_, Eigen::MatrixXd arms_,
                           Eigen::VectorXd areas_,
                           Eigen::VectorXd drag_coefficients_,
                           Eigen::MatrixXd optical_coefficients_,
                           Eigen::Vector3d dipole_, double mu_)
    : flags(flags_), inertia(validated_inertia(inertia_)),
      wheel_axes(std::move(wheel_axes_)),
      wheel_inertias(std::move(wheel_inertias_)),
      mtq_axes(std::move(mtq_axes_)), normals(std::move(normals_)),
      arms(std::move(arms_)), areas(std::move(areas_)),
      drag_coefficients(std::move(drag_coefficients_)),
      optical_coefficients(std::move(optical_coefficients_)), dipole(dipole_),
      mu(mu_) {
  if (wheel_axes.rows() != wheel_inertias.size() ||
      (wheel_axes.rows() > 0 && wheel_axes.cols() != 3) ||
      (mtq_axes.rows() > 0 && mtq_axes.cols() != 3)) {
    throw std::invalid_argument(
        "wheel axes and inertias must have matching lengths");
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

ProcessInputs ProcessModel::advance(const ProcessEnvironment &environment,
                                    Eigen::VectorXd commands,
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

V3 body_torque(const V4 &q, const ProcessModel &model,
               const ProcessInputs &inputs, double fraction) {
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
      throw std::invalid_argument(
          "gravity gradient is undefined at the body's centre");
    }
    if (r > 0.0) {
      const V3 radial = rot * (position / r);
      torque += (3.0 * model.mu / (r * r * r)) *
                radial.cross(model.inertia * radial);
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
          const V3 panel = -0.5 * density * speed * model.areas[i] *
                           model.drag_coefficients[i] * incidence * v;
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
          const V3 panel = -pressure * model.areas[i] * cosine *
                           ((absorbed + diff) * direction +
                            (2.0 * spec * cosine + 2.0 * diff / 3.0) * normal);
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

std::pair<V3, Eigen::VectorXd> rates(const V4 &q, const V3 &w,
                                     const Eigen::VectorXd &h,
                                     const ProcessModel &model,
                                     const ProcessInputs &inputs,
                                     double fraction) {
  V3 momentum = model.inertia * w;
  for (Eigen::Index i = 0; i < model.wheel_axes.rows(); ++i) {
    momentum += model.wheel_axes.row(i).transpose() * h[i];
  }
  const V3 wdot = model.inverse_bus *
                  (body_torque(q, model, inputs, fraction) - w.cross(momentum));
  Eigen::VectorXd hdot(model.wheel_axes.rows());
  for (Eigen::Index i = 0; i < model.wheel_axes.rows(); ++i) {
    hdot[i] = -inputs.commands[i] -
              model.wheel_inertias[i] * model.wheel_axes.row(i).dot(wdot);
  }
  return {wdot, hdot};
}

namespace {
// One RK4 step over the interval fractions [f0, f1] of the inputs.
ProcessState rk4_span(const V4 &q, const V3 &w, const Eigen::VectorXd &h,
                      const ProcessModel &model, const ProcessInputs &inputs,
                      double dt, double f0, double f1) {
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

ProcessState rk4_step(const V4 &q, const V3 &w, const Eigen::VectorXd &h,
                      const ProcessModel &model, const ProcessInputs &inputs,
                      double dt) {
  return rk4_span(q, w, h, model, inputs, dt, 0.0, 1.0);
}

int substeps(const V3 &w, double dt) {
  const double angle = w.norm() * dt;
  if (!std::isfinite(angle)) {
    return 1;
  }
  return static_cast<int>(std::clamp(std::ceil(angle / kMaxSubstepAngle), 1.0,
                                     static_cast<double>(kMaxSubsteps)));
}

std::pair<V4, V3> propagate(const V4 &q, const V3 &w, const ProcessModel &model,
                            const ProcessInputs &inputs, double dt, int steps) {
  const int n = steps > 0 ? steps : substeps(w, dt);
  ProcessState state{q, w, inputs.momentum};
  for (int k = 0; k < n; ++k) {
    state = rk4_span(state.quaternion, state.rate, state.momentum, model,
                     inputs, dt / n, static_cast<double>(k) / n,
                     static_cast<double>(k + 1) / n);
  }
  return {state.quaternion, state.rate};
}

std::pair<M6, Eigen::MatrixXd> error_jacobians(const V4 &q, const V3 &w,
                                               const ProcessModel &model,
                                               const ProcessInputs &inputs) {
  const Eigen::Index n_w = model.wheel_axes.rows(),
                     n_m = model.mtq_axes.rows();
  M6 f = M6::Zero();
  f.topLeftCorner<3, 3>() = -skew(w);
  f.topRightCorner<3, 3>() = -Eigen::Matrix3d::Identity();
  V3 momentum = model.inertia * w;
  for (Eigen::Index i = 0; i < n_w; ++i) {
    momentum += model.wheel_axes.row(i).transpose() * inputs.momentum[i];
  }
  f.bottomRightCorner<3, 3>() =
      model.inverse_bus * (skew(momentum) - skew(w) * model.inertia);
  // With only body-fixed wheel torques, the attitude derivative is zero.
  if (model.flags != 0 || n_m > 0) {
    f.bottomLeftCorner<3, 3>() =
        model.inverse_bus * body_torque_attitude_jacobian(q, model, inputs, 0.0);
  }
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
            model.inverse_bus *
            V3(model.mtq_axes.row(j).transpose()).cross(field_b);
      }
    }
  }
  return {f, b};
}

std::pair<M6, M6> discrete_noise(const V4 &q, const V3 &w,
                                 const Eigen::Matrix3d &acceleration_psd,
                                 const ProcessModel &model,
                                 const ProcessInputs &inputs, double dt) {
  const auto [f, b] = error_jacobians(q, w, model, inputs);
  Eigen::MatrixXd qc = Eigen::MatrixXd::Zero(6, 6);
  qc.bottomRightCorner<3, 3>() = acceleration_psd;
  auto [phi, qd] = omni::math::van_loan_discretize(f, qc, dt);
  if (model.control_variance.size() > 0) {
    qd += omni::math::zero_order_hold_noise(
        f, b, model.control_variance.asDiagonal().toDenseMatrix(), dt);
  }
  return {M6(phi), M6(qd)};
}
} // namespace omni::hardware::estimator
