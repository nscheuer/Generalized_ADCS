#include "attitude_controller.hpp"

#include "allocator/l2allocator.hpp"
#include "allocator/linftyallocator.hpp"
#include "allocator/lpallocator.hpp"
#include "allocator/qpallocator.hpp"
#include "allocator/qpgallocator.hpp"
#include "allocator/qpwallocator.hpp"
#include "desaturation/hoganschaubdesaturation.hpp"
#include "feedback/mrpfeedbacklinearization.hpp"
#include "feedback/quaternionpd.hpp"
#include "feedforward/passthrough.hpp"

#include <Eigen/Geometry>
#include <stdexcept>
#include <utility>

namespace omni::hardware::controllers {

std::tuple<Eigen::Vector3d, Eigen::Vector4d, Eigen::Vector3d, Eigen::Vector3d>
attitude_controller_step(
    const Eigen::Vector4d &q, const Eigen::Vector3d &omega,
    const Eigen::Vector4d &q_goal, const Eigen::Vector3d &w_goal,
    const Eigen::Ref<const Eigen::VectorXd> &wheel_momenta,
    const Eigen::Matrix3d &total_inertia, const Eigen::Matrix3d &bus_inertia,
    const Eigen::Ref<const Eigen::MatrixXd> &wheel_axes,
    const Eigen::Ref<const Eigen::VectorXd> &wheel_max_torque,
    const Eigen::Ref<const Eigen::MatrixXd> &a_pinv,
    const Eigen::Ref<const Eigen::MatrixXd> &null_basis,
    const Eigen::Ref<const Eigen::MatrixXd> &null_proj, int ff_kind,
    int fb_kind, int alloc_kind, int desat_kind, const Eigen::Matrix3d &kp,
    const Eigen::Matrix3d &kd, double desat_gain, double desat_target,
    double desat_mtq_gain, const Eigen::Ref<const Eigen::VectorXd> &readings,
    const SensorConfig &sensor_config,
    const Eigen::Ref<const Eigen::MatrixXd> &mtq_axes,
    const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    Eigen::Ref<Eigen::VectorXd> wheel_commands,
    Eigen::Ref<Eigen::VectorXd> dipole_commands, double alloc_param) {
  // 1. Feedforward
  Eigen::Vector4d q_d;
  Eigen::Vector3d w_d;
  Eigen::Vector3d w_d_dot;
  Eigen::Vector3d ff_torque;
  if (ff_kind == FF_PASSTHROUGH) {
    std::tie(q_d, w_d, w_d_dot, ff_torque) =
        passthrough_step(q_goal, w_goal, q);
  } else {
    q_d = q;
    w_d.setZero();
    w_d_dot.setZero();
    ff_torque.setZero();
  }

  // 2. Feedback
  Eigen::Vector3d tau_c;
  if (fb_kind == FB_MRP_FEEDBACK_LINEARIZED) {
    tau_c = mrp_feedback_linearized_step(
        q, omega, q_d, w_d, w_d_dot, ff_torque, wheel_momenta, total_inertia,
        bus_inertia, wheel_axes, kp, kd);
  } else if (fb_kind == FB_QUATERNION_PD) {
    tau_c = quaternion_pd_step(q, omega, q_d, w_d, ff_torque, wheel_momenta,
                               total_inertia, wheel_axes, kp, kd);
  } else {
    tau_c = ff_torque;
  }

  if (!is_combined_allocator(alloc_kind) &&
      (wheel_commands.size() == 0 ||
       (wheel_max_torque.array() <= 0.0).all())) {
    wheel_commands.setZero();
    dipole_commands.setZero();
    return {ff_torque, q_d, w_d, tau_c};
  }

  // 3. Desaturation nullspace vector u_0 + optional magnetorquer momentum dump
  Eigen::VectorXd u_0;
  if (desat_kind == DESAT_HOGAN_SCHAUB) {
    u_0 = hogan_schaub_u0(wheel_momenta, desat_gain, desat_target);
    hogan_schaub_mtq_dump(wheel_momenta, wheel_axes, desat_mtq_gain,
                          desat_target, readings, sensor_config, mtq_pinv,
                          mtq_max_dipole, dipole_commands);
  } else {
    u_0 = Eigen::VectorXd::Zero(wheel_commands.size());
    dipole_commands.setZero();
  }

  // 4. Compensate for known magnetic dumping torque, then allocate
  const bool mtq_dump_active =
      (desat_kind == DESAT_HOGAN_SCHAUB) && (desat_mtq_gain > 0.0) &&
      (dipole_commands.size() > 0);
  bool ok_mag = false;
  Eigen::Vector3d b_body = Eigen::Vector3d::Zero();
  if (is_combined_allocator(alloc_kind) || mtq_dump_active) {
    std::tie(ok_mag, b_body) =
        read_first_sensor_body(1, readings, sensor_config);
    if (!ok_mag) {
      b_body.setZero();
    }
  }

  Eigen::Vector3d tau_rw_req = tau_c;
  if (mtq_dump_active && ok_mag) {
    Eigen::Vector3d m_cmd_body = Eigen::Vector3d::Zero();
    for (Eigen::Index i = 0; i < dipole_commands.size(); ++i) {
      m_cmd_body += mtq_axes.row(i).transpose() * dipole_commands[i];
    }
    tau_rw_req = tau_c - m_cmd_body.cross(b_body);
  }

  if (is_combined_allocator(alloc_kind)) {
    const Eigen::MatrixXd empty_mtq_axes = Eigen::MatrixXd::Zero(3, 0);
    const Eigen::VectorXd empty_mtq_max = Eigen::VectorXd::Zero(0);
    const Eigen::MatrixXd a_mtq_alloc =
        mtq_dump_active ? empty_mtq_axes : mtq_axes.transpose();
    const Eigen::Ref<const Eigen::VectorXd> mtq_max_alloc =
        mtq_dump_active ? Eigen::Ref<const Eigen::VectorXd>(empty_mtq_max)
                        : Eigen::Ref<const Eigen::VectorXd>(mtq_max_dipole);
    std::pair<Eigen::VectorXd, Eigen::VectorXd> alloc_out;
    if (alloc_kind == ALLOC_LP) {
      alloc_out = allocate_lp(tau_rw_req, wheel_axes.transpose(), a_mtq_alloc,
                              b_body, wheel_max_torque, mtq_max_alloc);
    } else if (alloc_kind == ALLOC_QPW) {
      alloc_out = allocate_qpw(tau_rw_req, wheel_axes.transpose(),
                               a_mtq_alloc, b_body, wheel_max_torque,
                               mtq_max_alloc, 1.0, alloc_param);
    } else if (alloc_kind == ALLOC_QPG) {
      alloc_out = allocate_qpg(tau_rw_req, wheel_axes.transpose(),
                               a_mtq_alloc, b_body, wheel_max_torque,
                               mtq_max_alloc, omega, alloc_param);
    } else {
      alloc_out = allocate_qp(tau_rw_req, wheel_axes.transpose(), a_mtq_alloc,
                              b_body, wheel_max_torque, mtq_max_alloc);
    }
    const auto &[u_rw_raw, u_mtq] = alloc_out;
    wheel_commands =
        (desat_kind == DESAT_HOGAN_SCHAUB)
            ? desaturate_nullspace(u_rw_raw, null_basis, null_proj, u_0,
                                   wheel_max_torque)
            : u_rw_raw;
    if (!mtq_dump_active) {
      dipole_commands = u_mtq;
    }
  } else if (alloc_kind == ALLOC_L2) {
    wheel_commands =
        allocate_l2(tau_rw_req, a_pinv, null_proj, u_0, wheel_max_torque);
  } else {
    wheel_commands = allocate_linfinity(tau_rw_req, a_pinv, null_basis,
                                        null_proj, u_0, wheel_max_torque);
  }
  return {ff_torque, q_d, w_d, tau_c};
}

AttitudeController::AttitudeController(
    std::shared_ptr<Feedback> feedback,
    std::shared_ptr<Feedforward> feedforward,
    std::shared_ptr<Allocator> allocator,
    std::shared_ptr<Desaturation> desaturation)
    : feedback_(std::move(feedback)), feedforward_(std::move(feedforward)),
      allocator_(std::move(allocator)),
      desaturation_(std::move(desaturation)) {
  if (!feedback_) {
    throw std::invalid_argument("feedback must be a Feedback instance");
  }
  if (!feedforward_) {
    feedforward_ = std::make_shared<Passthrough>();
  }
  if (!allocator_) {
    allocator_ = std::make_shared<L2Allocator>();
  }
  if (!desaturation_) {
    desaturation_ = std::make_shared<NoDesaturation>();
  }
}

Eigen::VectorXd AttitudeController::to_params() const {
  const Eigen::VectorXd desat_p = desaturation_->to_params();
  Eigen::VectorXd p(8);
  p << static_cast<double>(feedforward_->kind()),
      static_cast<double>(feedback_->kind()),
      static_cast<double>(allocator_->kind()),
      static_cast<double>(desaturation_->kind()), desat_p[0], desat_p[1],
      desat_p[2], allocator_->to_params()[0];
  return p;
}

} // namespace omni::hardware::controllers
