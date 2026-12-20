#include "runtime.hpp"

#include "attitude_controller.hpp"
#include "bcross.hpp"
#include "bdot.hpp"
#include "lovera.hpp"
#include "magspin.hpp"
#include "wisniewski.hpp"
#include "wisniewski_pd.hpp"

#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace omni::hardware::controllers {

namespace {

// The LP and QP allocators and a HoganSchaub magnetic dump (mtq_gain > 0)
// need the measured field. Without it they would silently command no dipole.
void require_magnetometer_for_magnetorquers(const ControllerTable &tbl,
                                            const std::vector<std::string> &sensor_types,
                                            Eigen::Index n_mtq) {
  if (n_mtq == 0 ||
      std::find(sensor_types.begin(), sensor_types.end(), "Magnetometer") != sensor_types.end()) {
    return;
  }
  for (std::size_t i = 0; i < tbl.kinds.size(); ++i) {
    if (tbl.kinds[i] != CTRL_ATTITUDE) {
      continue;
    }
    const auto &p = tbl.params[i];
    const int alloc_kind = static_cast<int>(p[2]);
    const bool uses_allocator = alloc_kind == ALLOC_LP || alloc_kind == ALLOC_QP;
    const bool uses_dump = static_cast<int>(p[3]) == DESAT_HOGAN_SCHAUB && p[6] > 0.0;
    if (uses_allocator || uses_dump) {
      throw std::invalid_argument(
          "AttitudeController commands the magnetorquers (LP or QP allocator, or "
          "HoganSchaubDesaturation with mtq_gain > 0) and requires a Magnetometer "
          "onboard the satellite");
    }
  }
}

Eigen::MatrixXd compute_pinv_3xm(const Eigen::MatrixXd &mat) {
  const Eigen::Index m = mat.cols();
  if (m == 0) {
    return Eigen::MatrixXd::Zero(0, 3);
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
      mat, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::VectorXd &s = svd.singularValues();
  const double tol =
      (s.size() > 0)
          ? 1e-15 * static_cast<double>(std::max<Eigen::Index>(3, m)) * s[0]
          : 0.0;
  Eigen::MatrixXd s_pinv = Eigen::MatrixXd::Zero(m, 3);
  for (Eigen::Index i = 0; i < s.size(); ++i) {
    if (s[i] > tol) {
      s_pinv(i, i) = 1.0 / s[i];
    }
  }
  return svd.matrixV() * s_pinv * svd.matrixU().transpose();
}

void compute_allocation_matrices(
    const Eigen::MatrixXd &a_mat, Eigen::MatrixXd &a_pinv,
    Eigen::MatrixXd &null_proj, Eigen::MatrixXd &null_basis,
    Eigen::Index &null_dim) {
  const Eigen::Index k = a_mat.cols();
  if (k == 0) {
    a_pinv = Eigen::MatrixXd::Zero(0, 3);
    null_proj = Eigen::MatrixXd::Zero(0, 0);
    null_basis = Eigen::MatrixXd::Zero(0, 0);
    null_dim = 0;
    return;
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
      a_mat, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::VectorXd &s = svd.singularValues();
  const double tol_pinv =
      (s.size() > 0)
          ? 1e-15 * static_cast<double>(std::max<Eigen::Index>(3, k)) * s[0]
          : 0.0;
  Eigen::MatrixXd s_pinv = Eigen::MatrixXd::Zero(k, 3);
  Eigen::Index rank = 0;
  for (Eigen::Index i = 0; i < s.size(); ++i) {
    if (s[i] > tol_pinv) {
      s_pinv(i, i) = 1.0 / s[i];
    }
    if (s[i] > 1e-12) {
      ++rank;
    }
  }
  a_pinv = svd.matrixV() * s_pinv * svd.matrixU().transpose();
  null_proj = Eigen::MatrixXd::Identity(k, k) - a_pinv * a_mat;
  null_dim = k - rank;
  null_basis = svd.matrixV().rightCols(null_dim);
}

} // namespace

ControllerTable::ControllerTable() {
  kinds.push_back(CTRL_NONE);
  params.push_back(Eigen::Matrix<double, CTRL_PARAM_WIDTH, 1>::Zero());
  kp.push_back(Eigen::Matrix3d::Zero());
  kd.push_back(Eigen::Matrix3d::Zero());
  objects.push_back(std::make_shared<NoController>());
}

std::size_t ControllerTable::register_controller(
    const std::shared_ptr<Controller> &controller) {
  if (!controller || controller->kind() == CTRL_NONE) {
    return 0;
  }
  Eigen::Matrix<double, CTRL_PARAM_WIDTH, 1> p =
      Eigen::Matrix<double, CTRL_PARAM_WIDTH, 1>::Zero();
  const Eigen::VectorXd raw = controller->to_params();
  const Eigen::Index copy_len =
      std::min<Eigen::Index>(raw.size(), CTRL_PARAM_WIDTH);
  p.head(copy_len) = raw.head(copy_len);

  Eigen::Matrix3d kp_mat = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d kd_mat = Eigen::Matrix3d::Zero();
  if (const auto *att =
          dynamic_cast<const AttitudeController *>(controller.get())) {
    std::tie(kp_mat, kd_mat) = att->feedback()->to_matrices();
  } else if (const auto *lov =
                 dynamic_cast<const Lovera *>(controller.get())) {
    kp_mat = lov->kp();
    kd_mat = lov->kd();
  } else if (const auto *wis =
                 dynamic_cast<const Wisniewski *>(controller.get())) {
    // The table keeps lambda_s in the kp slot and lambda_q in the kd slot.
    kp_mat = wis->lambda_s();
    kd_mat = wis->lambda_q();
  } else if (const auto *wpd = dynamic_cast<const WisniewskiPD *>(controller.get())) {
    kp_mat = wpd->kp();
    kd_mat = wpd->kd();
  }

  const std::size_t idx = kinds.size();
  kinds.push_back(controller->kind());
  params.push_back(p);
  kp.push_back(kp_mat);
  kd.push_back(kd_mat);
  objects.push_back(controller);
  return idx;
}

ControllerRuntime prepare_controllers(
    const std::vector<std::shared_ptr<Controller>> &controllers,
    const std::vector<std::string> &sensor_types,
    const Eigen::Ref<const Eigen::MatrixXd> &mtq_axes,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    ControllerTable *table, const Eigen::MatrixXd *wheel_axes,
    const Eigen::VectorXd *wheel_max_torque,
    const Eigen::Matrix3d *total_inertia, const Eigen::Matrix3d *bus_inertia) {
  ControllerTable local_table;
  ControllerTable &tbl = (table != nullptr) ? *table : local_table;

  for (const auto &ctrl : controllers) {
    tbl.register_controller(ctrl);
  }
  for (const auto &ctrl : tbl.objects) {
    ctrl->validate_sensors(sensor_types);
  }
  require_magnetometer_for_magnetorquers(tbl, sensor_types, mtq_axes.rows());

  ControllerRuntime rt;
  rt.enabled = std::any_of(tbl.kinds.begin(), tbl.kinds.end(),
                           [](int k) { return k != CTRL_NONE; });
  rt.kinds = tbl.kinds;
  rt.params.resize(static_cast<Eigen::Index>(tbl.params.size()),
                   CTRL_PARAM_WIDTH);
  for (std::size_t i = 0; i < tbl.params.size(); ++i) {
    rt.params.row(static_cast<Eigen::Index>(i)) = tbl.params[i].transpose();
  }
  rt.kp = tbl.kp;
  rt.kd = tbl.kd;
  rt.mtq_axes = mtq_axes;
  rt.mtq_max_dipole = mtq_max_dipole;
  rt.mtq_pinv = compute_pinv_3xm(rt.mtq_axes.transpose());

  if (wheel_axes != nullptr) {
    rt.wheel_axes = *wheel_axes;
  } else {
    rt.wheel_axes = Eigen::MatrixXd::Zero(0, 3);
  }
  if (wheel_max_torque != nullptr) {
    rt.wheel_max_torque = *wheel_max_torque;
  } else {
    rt.wheel_max_torque = Eigen::VectorXd::Zero(0);
  }

  const Eigen::Index n_w = rt.wheel_axes.rows();
  rt.null_basis = Eigen::MatrixXd::Zero(n_w, n_w);
  rt.null_dim = 0;
  if (n_w > 0) {
    Eigen::MatrixXd active_nb;
    compute_allocation_matrices(rt.wheel_axes.transpose(), rt.a_pinv,
                                rt.null_proj, active_nb, rt.null_dim);
    if (rt.null_dim > 0) {
      rt.null_basis.leftCols(rt.null_dim) = active_nb;
    }
  } else {
    rt.a_pinv = Eigen::MatrixXd::Zero(0, 3);
    rt.null_proj = Eigen::MatrixXd::Zero(0, 0);
  }

  rt.total_inertia = (total_inertia != nullptr) ? *total_inertia
                                                : Eigen::Matrix3d::Identity();
  rt.bus_inertia =
      (bus_inertia != nullptr) ? *bus_inertia : rt.total_inertia;

  rt.desat_targets.setZero(static_cast<Eigen::Index>(tbl.objects.size()), n_w);
  for (std::size_t i = 0; i < tbl.objects.size(); ++i) {
    if (const auto *att =
            dynamic_cast<const AttitudeController *>(tbl.objects[i].get())) {
      rt.desat_targets.row(static_cast<Eigen::Index>(i)) =
          att->desaturation()->target_vector(n_w).transpose();
    }
  }
  return rt;
}

void validate_desaturation_targets(
    const ControllerRuntime &ctrl_rt,
    const Eigen::Ref<const Eigen::VectorXd> &wheel_max_momentum) {
  if (ctrl_rt.desat_targets.cols() != wheel_max_momentum.size()) {
    throw std::invalid_argument(
        "desaturation targets have " +
        std::to_string(ctrl_rt.desat_targets.cols()) + " entries but " +
        std::to_string(wheel_max_momentum.size()) +
        " wheel momentum limits were given");
  }
  for (Eigen::Index i = 0; i < ctrl_rt.desat_targets.rows(); ++i) {
    for (Eigen::Index w = 0; w < wheel_max_momentum.size(); ++w) {
      if (std::abs(ctrl_rt.desat_targets(i, w)) > wheel_max_momentum[w]) {
        throw std::invalid_argument(
            "desaturation target " +
            std::to_string(ctrl_rt.desat_targets(i, w)) + " for wheel " +
            std::to_string(w) + " exceeds its max_momentum " +
            std::to_string(wheel_max_momentum[w]));
      }
    }
  }
}

Eigen::VectorXd init_controller_work() { return Eigen::VectorXd::Zero(BDotMemory::width); }

void sync_actuator_enable(const std::vector<bool> &rw_enabled,
                          const std::vector<bool> &mtq_enabled,
                          const Eigen::Ref<const Eigen::VectorXd> &base_wheel_max,
                          const Eigen::Ref<const Eigen::VectorXd> &base_mtq_max,
                          ControllerRuntime &ctrl_rt,
                          Eigen::Ref<Eigen::VectorXd> wheel_commands,
                          Eigen::Ref<Eigen::VectorXd> dipole_commands) {
  const std::size_t n_m = mtq_enabled.size();
  if (n_m > 0) {
    std::size_t active_mtqs = 0;
    for (std::size_t i = 0; i < n_m; ++i) {
      const auto idx = static_cast<Eigen::Index>(i);
      if (mtq_enabled[i]) {
        ctrl_rt.mtq_max_dipole[idx] = base_mtq_max[idx];
        ++active_mtqs;
      } else {
        ctrl_rt.mtq_max_dipole[idx] = 0.0;
        dipole_commands[idx] = 0.0;
      }
    }
    ctrl_rt.mtq_pinv.setZero();
    if (active_mtqs > 0) {
      Eigen::MatrixXd m_active(3, static_cast<Eigen::Index>(active_mtqs));
      std::vector<Eigen::Index> active_m_idx(active_mtqs);
      Eigen::Index col = 0;
      for (std::size_t i = 0; i < n_m; ++i) {
        if (mtq_enabled[i]) {
          const auto idx = static_cast<Eigen::Index>(i);
          m_active.col(col) = ctrl_rt.mtq_axes.row(idx).transpose();
          active_m_idx[static_cast<std::size_t>(col)] = idx;
          ++col;
        }
      }
      const Eigen::MatrixXd m_pinv_active = compute_pinv_3xm(m_active);
      for (Eigen::Index c = 0; c < static_cast<Eigen::Index>(active_mtqs); ++c) {
        ctrl_rt.mtq_pinv.row(active_m_idx[static_cast<std::size_t>(c)]) =
            m_pinv_active.row(c);
      }
    }
  }

  const std::size_t n_w = rw_enabled.size();
  if (n_w == 0) {
    return;
  }
  std::size_t active_wheels = 0;
  for (std::size_t i = 0; i < n_w; ++i) {
    const auto idx = static_cast<Eigen::Index>(i);
    if (rw_enabled[i]) {
      ctrl_rt.wheel_max_torque[idx] = base_wheel_max[idx];
      ++active_wheels;
    } else {
      ctrl_rt.wheel_max_torque[idx] = 0.0;
      wheel_commands[idx] = 0.0;
    }
  }

  ctrl_rt.a_pinv.setZero();
  ctrl_rt.null_proj.setZero();
  ctrl_rt.null_basis.setZero();
  if (active_wheels == 0) {
    ctrl_rt.null_dim = 0;
    return;
  }

  Eigen::MatrixXd a_active(3, static_cast<Eigen::Index>(active_wheels));
  std::vector<Eigen::Index> active_w_idx(active_wheels);
  Eigen::Index col = 0;
  for (std::size_t i = 0; i < n_w; ++i) {
    if (rw_enabled[i]) {
      const auto idx = static_cast<Eigen::Index>(i);
      a_active.col(col) = ctrl_rt.wheel_axes.row(idx).transpose();
      active_w_idx[static_cast<std::size_t>(col)] = idx;
      ++col;
    }
  }

  Eigen::MatrixXd a_pinv_act;
  Eigen::MatrixXd null_proj_act;
  Eigen::MatrixXd null_basis_act;
  compute_allocation_matrices(a_active, a_pinv_act, null_proj_act,
                              null_basis_act, ctrl_rt.null_dim);
  for (std::size_t j = 0; j < active_wheels; ++j) {
    const Eigen::Index r = active_w_idx[j];
    const auto j_idx = static_cast<Eigen::Index>(j);
    ctrl_rt.a_pinv.row(r) = a_pinv_act.row(j_idx);
    for (std::size_t j2 = 0; j2 < active_wheels; ++j2) {
      ctrl_rt.null_proj(r, active_w_idx[j2]) =
          null_proj_act(j_idx, static_cast<Eigen::Index>(j2));
    }
    for (Eigen::Index c = 0; c < ctrl_rt.null_dim; ++c) {
      ctrl_rt.null_basis(r, c) = null_basis_act(j_idx, c);
    }
  }
}

ControllerOutput
step_controller(std::size_t ctrl_idx, double dt_ctrl, const Eigen::Vector4d &q,
                const Eigen::Vector3d &omega, const Eigen::Vector4d &q_goal,
                const Eigen::Vector3d &w_goal,
                const Eigen::Ref<const Eigen::VectorXd> &wheel_momenta,
                const Eigen::Ref<const Eigen::VectorXd> &readings,
                const SensorConfig &sensor_config, const ControllerRuntime &ctrl_rt,
                Eigen::Ref<Eigen::VectorXd> ctrl_work, Eigen::Ref<Eigen::VectorXd> wheel_commands,
                Eigen::Ref<Eigen::VectorXd> dipole_commands, const Eigen::Vector3d &goal_axis) {
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const Eigen::Vector4d nan_q = Eigen::Vector4d::Constant(nan_val);
  const Eigen::Vector3d nan_3 = Eigen::Vector3d::Constant(nan_val);

  if (ctrl_idx >= ctrl_rt.kinds.size()) {
    return {nan_3, nan_q, nan_3, nan_3};
  }
  const int kind = ctrl_rt.kinds[ctrl_idx];
  const auto idx = static_cast<Eigen::Index>(ctrl_idx);

  if (kind == CTRL_NONE) {
    dipole_commands.setZero();
    wheel_commands.setZero();
    return {nan_3, nan_q, nan_3, nan_3};
  }

  if (kind == CTRL_BDOT) {
    wheel_commands.setZero();
    if (dipole_commands.size() > 0) {
      bdot_step(ctrl_rt.params(idx, 0), dt_ctrl, readings, sensor_config,
                ctrl_rt.mtq_pinv, ctrl_rt.mtq_max_dipole, ctrl_work,
                dipole_commands);
    }
    return {nan_3, nan_q, nan_3, nan_3};
  }

  if (kind == CTRL_BCROSS) {
    wheel_commands.setZero();
    if (dipole_commands.size() > 0) {
      bcross_step(ctrl_rt.params(idx, 0), readings, sensor_config,
                  ctrl_rt.mtq_pinv, ctrl_rt.mtq_max_dipole, dipole_commands);
    }
    return {nan_3, nan_q, nan_3, nan_3};
  }

  const bool compensate =
      (kind == CTRL_LOVERA || kind == CTRL_WISNIEWSKI || kind == CTRL_WISNIEWSKI_PD) &&
      ctrl_rt.params(idx, 1) != 0.0;
  Eigen::Vector3d gyro_torque = Eigen::Vector3d::Zero();
  if (compensate) {
    Eigen::Vector3d momentum = ctrl_rt.total_inertia * omega;
    for (Eigen::Index w = 0; w < ctrl_rt.wheel_axes.rows(); ++w) {
      momentum += ctrl_rt.wheel_axes.row(w).transpose() * wheel_momenta[w];
    }
    gyro_torque = omega.cross(momentum);
  }

  if (kind == CTRL_LOVERA) {
    wheel_commands.setZero();
    if (dipole_commands.size() > 0) {
      const Eigen::Vector3d tau_des =
          lovera_step(q, omega, q_goal, w_goal, ctrl_rt.kp[ctrl_idx], ctrl_rt.kd[ctrl_idx],
                      ctrl_rt.params(idx, 0), readings, sensor_config, ctrl_rt.mtq_pinv,
                      ctrl_rt.mtq_max_dipole, dipole_commands, compensate ? &gyro_torque : nullptr);
      return {nan_3, q_goal, w_goal, tau_des};
    }
    return {nan_3, q_goal, w_goal, nan_3};
  }

  if (kind == CTRL_WISNIEWSKI) {
    wheel_commands.setZero();
    if (dipole_commands.size() > 0) {
      const Eigen::Vector3d tau_des = wisniewski_step(
          q, omega, q_goal, w_goal, ctrl_rt.kp[ctrl_idx], ctrl_rt.kd[ctrl_idx],
          ctrl_rt.total_inertia, readings, sensor_config, ctrl_rt.mtq_pinv, ctrl_rt.mtq_max_dipole,
          dipole_commands, compensate ? &gyro_torque : nullptr);
      return {nan_3, q_goal, w_goal, tau_des};
    }
    return {nan_3, q_goal, w_goal, nan_3};
  }

  if (kind == CTRL_WISNIEWSKI_PD) {
    wheel_commands.setZero();
    if (dipole_commands.size() > 0) {
      const Eigen::Vector3d tau_des =
          wisniewski_pd_step(q, omega, q_goal, w_goal, ctrl_rt.kp[ctrl_idx], ctrl_rt.kd[ctrl_idx],
                             readings, sensor_config, ctrl_rt.mtq_pinv, ctrl_rt.mtq_max_dipole,
                             dipole_commands, compensate ? &gyro_torque : nullptr);
      return {nan_3, q_goal, w_goal, tau_des};
    }
    return {nan_3, q_goal, w_goal, nan_3};
  }

  if (kind == CTRL_MAGSPIN) {
    wheel_commands.setZero();
    if (dipole_commands.size() > 0) {
      const Eigen::Vector3d axis = ctrl_rt.params.block<1, 3>(idx, 0).transpose();
      const Eigen::Vector3d tau_des =
          magspin_step(q, omega, q_goal, ctrl_rt.total_inertia, axis, ctrl_rt.params(idx, 3),
                       ctrl_rt.params(idx, 4), ctrl_rt.params(idx, 5), ctrl_rt.params(idx, 6),
                       ctrl_rt.params(idx, 7), readings, sensor_config, ctrl_rt.mtq_pinv,
                       ctrl_rt.mtq_max_dipole, dipole_commands, goal_axis);
      return {nan_3, q_goal, w_goal, tau_des};
    }
    return {nan_3, q_goal, w_goal, nan_3};
  }

  if (kind == CTRL_ATTITUDE) {
    return attitude_controller_step(
        q, omega, q_goal, w_goal, wheel_momenta, ctrl_rt.total_inertia,
        ctrl_rt.bus_inertia, ctrl_rt.wheel_axes, ctrl_rt.wheel_max_torque,
        ctrl_rt.a_pinv, ctrl_rt.null_basis.leftCols(ctrl_rt.null_dim),
        ctrl_rt.null_proj,
        static_cast<int>(ctrl_rt.params(idx, 0)),
        static_cast<int>(ctrl_rt.params(idx, 1)),
        static_cast<int>(ctrl_rt.params(idx, 2)),
        static_cast<int>(ctrl_rt.params(idx, 3)), ctrl_rt.kp[ctrl_idx],
        ctrl_rt.kd[ctrl_idx], ctrl_rt.params(idx, 4),
        ctrl_rt.desat_targets.row(idx).transpose(), ctrl_rt.params(idx, 6),
        readings, sensor_config, ctrl_rt.mtq_axes,
        ctrl_rt.mtq_pinv, ctrl_rt.mtq_max_dipole, wheel_commands,
        dipole_commands);
  }

  throw std::invalid_argument("unknown controller code");
}

} // namespace omni::hardware::controllers
