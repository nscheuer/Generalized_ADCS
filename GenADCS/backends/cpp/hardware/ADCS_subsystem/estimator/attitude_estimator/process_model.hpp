#pragma once
// Estimator-side rigid-body process model for the plain attitude filters.
//
// The plain filters (EKF, MEKF, sequential/batched UKF, SRUKF) propagate their
// mean by default using nominal inertia, the commanded wheel
// torques and magnetorquer dipoles held over the step, the simulated (true)
// wheel momentum, as the augmented filters use (there is no wheel-speed sensor
// model yet), and the disturbance torques the estimator is configured with.
// Covariance uses the continuous left-error Jacobian (analytic in every block,
// including the attitude derivative of the disturbance torques), Van Loan
// discretization
// of the angular-acceleration PSD and the held actuator-noise term
// (Markley and Crassidis 2014, doi:10.1007/978-1-4939-0802-8;
// Van Loan 1978, doi:10.1109/TAC.1978.1101743).
//
// Environment layout (kEnvironmentSize entries, inertial frame): [0,3)
// position [m], [3,6) velocity relative to the atmosphere [m/s], [6,9)
// magnetic field [T] (NaN without a field model), [9,12) Sun position [m],
// [12] density [kg/m^3], [13] illumination, [14,17) thruster torque in body
// axes [N m]. Position, relative velocity and field are interpolated linearly
// over the step; the rest is held at the end value.
#include "../../../../helpers/earth_constants.hpp"

#include <Eigen/Dense>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace omni::hardware::estimator {
constexpr int kEnvironmentSize = 17;
constexpr unsigned kGravityGradient = 1, kResidualDipole = 2, kDrag = 4,
                   kSrp = 8, kThruster = 16;
using ProcessEnvironment = Eigen::Matrix<double, kEnvironmentSize, 1>;

/// How the plain filters propagate their mean between sensor ticks.
enum class Propagation { dynamics, constant_rate };

/// User options shared by the plain filters.
struct PropagationOptions {
  Propagation propagation = Propagation::dynamics;
  /// Estimator inertia including wheel rotors; empty uses the satellite's.
  std::optional<Eigen::Matrix3d> inertia;
  std::vector<std::string> disturbance_torques;
  /// One-sigma command noise, wheels then magnetorquers; empty uses zeros
  /// natively (the simulation front ends fill in each actuator's noise).
  std::optional<Eigen::VectorXd> control_noise;
  /// Validate and build options; throws std::invalid_argument.
  static PropagationOptions
  make(const std::string &propagation,
       std::optional<Eigen::Matrix3d> inertia = std::nullopt,
       std::vector<std::string> disturbance_torques = {},
       std::optional<Eigen::VectorXd> control_noise = std::nullopt);
  std::string propagation_name() const;
  unsigned flags() const;
};

/// Inputs of one prediction interval.
struct ProcessInputs {
  /// Wheel torques [N m] then magnetorquer dipoles [A m^2], held over the step.
  Eigen::VectorXd commands;
  /// Wheel momentum at the start of the step [N m s].
  Eigen::VectorXd momentum;
  ProcessEnvironment start = ProcessEnvironment::Zero(),
                     end = ProcessEnvironment::Zero();
};

/// Numeric estimator dynamics model for one simulation.
class ProcessModel {
public:
  ProcessModel(unsigned flags, const Eigen::Matrix3d &inertia,
               Eigen::MatrixXd wheel_axes, Eigen::VectorXd wheel_inertias,
               Eigen::MatrixXd mtq_axes, const Eigen::VectorXd &control_noise,
               Eigen::MatrixXd normals = Eigen::MatrixXd(0, 3),
               Eigen::MatrixXd arms = Eigen::MatrixXd(0, 3),
               Eigen::VectorXd areas = Eigen::VectorXd(0),
               Eigen::VectorXd drag_coefficients = Eigen::VectorXd(0),
               Eigen::MatrixXd optical_coefficients = Eigen::MatrixXd(0, 3),
               Eigen::Vector3d dipole = Eigen::Vector3d::Zero(),
               double mu = omni::constants::EARTH_MU_M3_S2);
  /// Inputs of the step ending now; remembers its end values. The first call
  /// uses the current values at both ends (exact for the zero-length first
  /// prediction).
  ProcessInputs advance(const ProcessEnvironment &environment,
                        Eigen::VectorXd commands, Eigen::VectorXd momentum);
  unsigned flags;
  Eigen::Matrix3d inertia, inverse_bus;
  Eigen::MatrixXd wheel_axes;
  Eigen::VectorXd wheel_inertias;
  Eigen::MatrixXd mtq_axes;
  Eigen::VectorXd control_variance;
  Eigen::MatrixXd normals, arms;
  Eigen::VectorXd areas, drag_coefficients;
  Eigen::MatrixXd optical_coefficients;
  Eigen::Vector3d dipole;
  double mu;

private:
  bool has_memory_ = false;
  ProcessEnvironment memory_environment_ = ProcessEnvironment::Zero();
  Eigen::VectorXd memory_momentum_;
};

/// Environment entries [k, k+3) at t0 + fraction dt, linear between the ends.
Eigen::Vector3d interpolate(const ProcessEnvironment &start, const ProcessEnvironment &end, int k,
                            double fraction);
/// Actuator plus modelled disturbance torque [N m] at t0 + fraction dt.
Eigen::Vector3d body_torque(const Eigen::Vector4d &q, const ProcessModel &model,
                            const ProcessInputs &inputs, double fraction);
/// d body_torque / d dtheta (3x3) in the left error q_true = Exp(dtheta) q,
/// from d(R(q) v)/d dtheta = -[R(q) v]x: magnetic -[m]x[B_b]x; gravity
/// gradient k([r_b]x J - [J r_b]x)(-[r_b]x); per drag panel with n.v_b > 0,
/// d f/d v_b = -c (v_b n^T + (n.v_b) I); per SRP panel with n.s_b > 0,
/// d f/d s_b = -P A ((a+d)(s_b n^T + cos I) + (4 s cos + 2d/3) n n^T); each
/// panel torque arm x f. A panel exactly at zero incidence is off, as in
/// body_torque.
Eigen::Matrix3d body_torque_attitude_jacobian(const Eigen::Vector4d &q, const ProcessModel &model,
                                              const ProcessInputs &inputs, double fraction);
/// (wdot, hdot) with wdot = J_bus^-1 (tau - w x (J w + sum a_i h_i)) and
/// hdot_i = -u_i - J_r,i a_i . wdot, as the truth dynamics.
std::pair<Eigen::Vector3d, Eigen::VectorXd>
rates(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
      const Eigen::VectorXd &h, const ProcessModel &model,
      const ProcessInputs &inputs, double fraction);
struct ProcessState {
  Eigen::Vector4d quaternion;
  Eigen::Vector3d rate;
  Eigen::VectorXd momentum;
};
/// Normalized component RK4 of (q, w, h) over dt.
ProcessState rk4_step(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                      const Eigen::VectorXd &h, const ProcessModel &model,
                      const ProcessInputs &inputs, double dt);
/// Rotation [rad] per RK4 substep in propagate().
constexpr double kMaxSubstepAngle = 0.1;
constexpr int kMaxSubsteps = 1000;
/// RK4 substeps so that each turns the body by at most kMaxSubstepAngle.
int substeps(const Eigen::Vector3d &w, double dt);
/// Mean propagation of (q, w) from the start-of-step wheel momentum, in equal
/// RK4 substeps of at most kMaxSubstepAngle rad (or `steps` when positive).
std::pair<Eigen::Vector4d, Eigen::Vector3d>
propagate(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
          const ProcessModel &model, const ProcessInputs &inputs, double dt,
          int steps = 0);
/// Continuous left-error Jacobians F (6x6) and B (6xm) at the step start.
std::pair<Eigen::Matrix<double, 6, 6>, Eigen::MatrixXd>
error_jacobians(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                const ProcessModel &model, const ProcessInputs &inputs);
/// (Phi, Qd) for the 6-state left error: Van Loan of blkdiag(0, psd) plus the
/// held actuator-noise term.
std::pair<Eigen::Matrix<double, 6, 6>, Eigen::Matrix<double, 6, 6>>
discrete_noise(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
               const Eigen::Matrix3d &acceleration_psd,
               const ProcessModel &model, const ProcessInputs &inputs,
               double dt);
} // namespace omni::hardware::estimator
