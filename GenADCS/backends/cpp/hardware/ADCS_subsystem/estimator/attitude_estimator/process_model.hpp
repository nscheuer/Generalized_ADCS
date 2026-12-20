#pragma once
// Estimator-side rigid-body process model for the plain attitude filters.
//
// The plain filters (EKF, MEKF, sequential/batched UKF, SRUKF) propagate their
// mean by default using nominal inertia, the commanded wheel
// torques and magnetorquer dipoles held over the step, onboard wheel
// momentum (ideal or measured speed times assumed rotor inertia), and
// the disturbance torques the estimator is configured with.
// The linearised filters (EKF, MEKF, augmented MEKF) propagate covariance with
// the exact derivative of the RK4 step the mean takes (propagate_sensitivity):
// the transition, the held-command columns and the augmented-parameter
// columns. The angular-acceleration noise is the Van Loan discretization of the
// continuous left-error Jacobian at the prior mean (analytic in every block,
// including the attitude derivative of the disturbance torques); the held
// actuator noise enters through the exact command columns. The UKFs propagate
// sigma points over the state and add the same two terms (discrete_noise):
// the Van Loan noise and the held actuator noise through the exact command
// columns of the prior mean's step (Markley and Crassidis 2014,
// doi:10.1007/978-1-4939-0802-8; Van Loan 1978, doi:10.1109/TAC.1978.1101743).
//
// Environment layout (kEnvironmentSize entries, inertial frame): [0,3)
// position [m], [3,6) velocity relative to the atmosphere [m/s], [6,9)
// magnetic field [T] (NaN without a field model), [9,12) Sun position [m],
// [12] density [kg/m^3], [13] illumination, [14,17) thruster torque in body
// axes [N m]. Position, relative velocity and field are interpolated linearly
// over the step; the rest is held at the end value.
#include "../../../../helpers/earth_constants.hpp"
#include "augmented_layout.hpp"

#include <Eigen/Dense>
#include <array>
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
  /// Start the next step from the wheel momentum predicted at the end of
  /// this one: h_i - u_i dt - J_r,i a_i . (w_end - w_start). Use it where a
  /// step ends without a new wheel reading.
  void carry_momentum(const ProcessInputs &inputs, double dt, const Eigen::Vector3d &rate_change);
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
/// Van Loan Qd (6x6) of Qc = blkdiag(0, acceleration_psd) over dt, with the
/// continuous left-error Jacobian at the prior mean.
Eigen::Matrix<double, 6, 6> acceleration_noise(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                               const Eigen::Matrix3d &acceleration_psd,
                                               const ProcessModel &model,
                                               const ProcessInputs &inputs, double dt);
/// Qd (6x6) of the sigma-point filters, whose points cover the state only:
/// acceleration_noise plus the held actuator-noise term Gamma Q_u Gamma^T
/// (held_command_noise). Gamma is the exact derivative of the RK4 step with
/// respect to the held commands, at the prior mean and with its substep
/// count (error_transition), as in the EKF and the MEKFs; the central sigma
/// point takes that step. Without actuator noise the chain is not evaluated.
Eigen::Matrix<double, 6, 6> discrete_noise(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                           const Eigen::Matrix3d &acceleration_psd,
                                           const ProcessModel &model, const ProcessInputs &inputs,
                                           double dt);
/// Gamma diag(control variance) Gamma^T: command noise held over the step;
/// gamma holds d(propagated state)/d(command), one column per wheel then per
/// magnetorquer.
Eigen::MatrixXd held_command_noise(const Eigen::MatrixXd &gamma, const ProcessModel &model);

/// G(q) (4x3) with Exp(dtheta) q = q + G(q) dtheta to first order,
/// G = 0.5 [-q_v^T; q_0 I - [q_v]x]. For a unit q, 4 G^T G = I and
/// dtheta = 4 G(q)^T dq for a change dq tangent to the unit sphere.
Eigen::Matrix<double, 4, 3> quaternion_error_basis(const Eigen::Vector4d &q);
/// d wdot / d p (3 x count) at t0 + fraction dt, for a model and inputs that
/// already hold the parameters (AugmentedProcess) and the acceleration wdot
/// there. With wdot = M (tau - w x (J w + sum a_i h_i)), M the inverse of the
/// bus inertia J - sum J_i a_i a_i^T (rebuilt from the estimated J, so
/// dM^-1/dp_k = E_k), E_k = dJ/dp_k: inertia M(-E_k wdot - w x E_k w +
/// k r_b x E_k r_b), the last term only with gravity gradient (k = 3 mu /
/// r^3); residual dipole -M [B_b]x when the field is defined; external
/// torque M; sensor biases zero.
Eigen::MatrixXd parameter_rate_jacobian(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                        const Eigen::Vector3d &wdot, const ProcessModel &model,
                                        const ProcessInputs &inputs, double fraction,
                                        const AugmentedLayout &layout, Eigen::Index count);
/// propagate() and the exact derivative of its result.
struct Sensitivity {
  Eigen::Vector4d quaternion;
  Eigen::Vector3d rate;
  /// d[q+, w+] / d[seed directions, commands, parameters] (7 x c).
  Eigen::MatrixXd jacobian;
};
/// The columns are the `seed` directions of the raw [q, w] (7 x s), then the
/// held commands (wheels, then magnetorquers), then the `count` parameters of
/// `layout`. The derivative follows every RK4 stage of every substep (the
/// count chosen from w unless `steps` is positive), with the stage fractions
/// of the interpolated inputs, the renormalisation of each stage quaternion
/// and the internal wheel momentum h, which is not a filter state but feeds
/// wdot. The mean is bit-for-bit propagate().
Sensitivity propagate_sensitivity(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                  const Eigen::MatrixXd &seed, const ProcessModel &model,
                                  const ProcessInputs &inputs, double dt, int steps = 0,
                                  const AugmentedLayout &layout = {}, Eigen::Index count = 0);
/// propagate() and its exact derivative in the left error [dtheta, dw],
/// q_true = Exp(dtheta) q: dq = G(q) dtheta at the start,
/// dtheta+ = 4 G(q+)^T dq+ at the end.
struct ErrorTransition {
  Eigen::Vector4d quaternion;
  Eigen::Vector3d rate;
  Eigen::Matrix<double, 6, 6> phi;
  /// d x+ / d commands (6 x m).
  Eigen::MatrixXd gamma;
  /// d x+ / d parameters (6 x count), zero for sensor biases.
  Eigen::MatrixXd parameters;
};
ErrorTransition error_transition(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                 const ProcessModel &model, const ProcessInputs &inputs, double dt,
                                 const AugmentedLayout &layout = {}, Eigen::Index count = 0);
} // namespace omni::hardware::estimator
