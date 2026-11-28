#include "check.hpp"
#include "hardware/ADCS_subsystem/controllers/magspin.hpp"
#include "hardware/ADCS_subsystem/controllers/runtime.hpp"
#include "hardware/ADCS_subsystem/goals/quaternion_goal.hpp"
#include "hardware/ADCS_subsystem/state_machine.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <memory>
#include <stdexcept>

using namespace omni::hardware;
using namespace omni::hardware::controllers;

namespace {
Eigen::Vector4d quat_mul(const Eigen::Vector4d &a, const Eigen::Vector4d &b) {
  return Eigen::Vector4d(
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]);
}
} // namespace

int main() {
  // Validation checks
  bool threw_axis = false;
  try {
    MagSpin bad(Eigen::Vector3d::Zero(), 1e-3);
  } catch (const std::invalid_argument &) {
    threw_axis = true;
  }
  CHECK(threw_axis);

  bool threw_mom = false;
  try {
    MagSpin bad(Eigen::Vector3d(0.0, 0.0, 1.0), 0.0);
  } catch (const std::invalid_argument &) {
    threw_mom = true;
  }
  CHECK(threw_mom);

  bool threw_tol_ss = false;
  try {
    MagSpin bad(Eigen::Vector3d(0.0, 0.0, 1.0), 1e-3, 0.0);
  } catch (const std::invalid_argument &) {
    threw_tol_ss = true;
  }
  CHECK(threw_tol_ss);

  bool threw_tol_p = false;
  try {
    MagSpin bad(Eigen::Vector3d(0.0, 0.0, 1.0), 1e-3, 0.26, 0.0);
  } catch (const std::invalid_argument &) {
    threw_tol_p = true;
  }
  CHECK(threw_tol_p);

  bool threw_k = false;
  try {
    MagSpin bad(Eigen::Vector3d(0.0, 0.0, 1.0), 1e-3, 0.26, 0.15, 0.0);
  } catch (const std::invalid_argument &) {
    threw_k = true;
  }
  CHECK(threw_k);

  bool threw_max_dip = false;
  try {
    MagSpin bad(Eigen::Vector3d(0.0, 0.0, 1.0), 1e-3, 0.26, 0.15, 1e5, 0.0);
  } catch (const std::invalid_argument &) {
    threw_max_dip = true;
  }
  CHECK(threw_max_dip);

  auto magspin = std::make_shared<MagSpin>(Eigen::Vector3d(0.0, 0.0, 1.0),
                                           7e-4, 0.26, 0.15, 1e5);
  CHECK(magspin->kind() == CTRL_MAGSPIN);
  CHECK((magspin->axis() - Eigen::Vector3d(0.0, 0.0, 1.0)).norm() < 1e-12);

  // QuaternionGoal rejection in ADCSMode
  bool threw_qgoal = false;
  try {
    ADCSMode bad_mode(
        "bad",
        std::make_shared<goals::QuaternionGoal>(
            Eigen::Vector4d(1.0, 0.0, 0.0, 0.0)),
        magspin);
  } catch (const std::invalid_argument &) {
    threw_qgoal = true;
  }
  CHECK(threw_qgoal);

  // Magnetometer requirement
  bool threw_sensor = false;
  try {
    magspin->validate_sensors({"Gyroscope"});
  } catch (const std::invalid_argument &) {
    threw_sensor = true;
  }
  CHECK(threw_sensor);
  magspin->validate_sensors({"Magnetometer"});

  Eigen::MatrixXd mtq_axes = Eigen::Matrix3d::Identity();
  Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 0.2);

  bool threw_prepare = false;
  try {
    prepare_controllers({magspin}, {}, mtq_axes, mtq_max);
  } catch (const std::invalid_argument &) {
    threw_prepare = true;
  }
  CHECK(threw_prepare);

  const Eigen::Matrix3d inertia =
      Eigen::Vector3d(8.3e-3, 8.3e-3, 3.3e-3).asDiagonal();
  ControllerTable table;
  const std::size_t idx = table.register_controller(magspin);
  const ControllerRuntime rt = prepare_controllers(
      {}, {"Magnetometer"}, mtq_axes, mtq_max, &table, nullptr, nullptr,
      &inertia, &inertia);

  SensorConfig sc;
  sc.push_back(SensorEntry{1, Eigen::Vector4d(1.0, 0.0, 0.0, 0.0), true, 0});

  Eigen::VectorXd ctrl_work = init_controller_work();
  Eigen::VectorXd wheel_cmd = Eigen::VectorXd::Zero(0);
  Eigen::VectorXd dipole_cmd = Eigen::VectorXd::Zero(3);

  // Zero B-field handling
  Eigen::VectorXd zero_readings = Eigen::VectorXd::Zero(3);
  const auto [ff_t0, ff_q0, ff_w0, ref_t0] = step_controller(
      idx, 0.25, Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
      Eigen::Vector3d(0.1, 0.1, 0.1), Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
      Eigen::Vector3d::Zero(), Eigen::VectorXd::Zero(0), zero_readings, sc,
      rt, ctrl_work, wheel_cmd, dipole_cmd);
  CHECK(dipole_cmd.isZero(1e-15));
  CHECK(ref_t0.array().isNaN().all());

  // Closed-loop spin stabilization and pointing
  Eigen::Vector4d q(1.0, 0.0, 0.0, 0.0);
  Eigen::Vector3d omega(0.15, -0.15, 0.15);
  const Eigen::Vector4d q_goal(1.0, 0.0, 0.0, 0.0);
  const Eigen::Vector3d w_goal = Eigen::Vector3d::Zero();
  const Eigen::Matrix3d inv_inertia = inertia.inverse();
  const double dt = 0.25;

  const Eigen::Vector3d h0 = inertia * omega;
  const double e_ss0 =
      (Eigen::Vector3d(0.0, 0.0, 1.0) - h0 / 7e-4).norm();

  bool any_nonzero_dipole = false;
  for (int step = 0; step < 7200; ++step) {
    const double t = step * dt;
    const double ang = 0.05 * t;
    const Eigen::Vector3d b_inertial(2.5e-5 * std::cos(ang),
                                     2.5e-5 * std::sin(ang),
                                     2.0e-5 * std::cos(0.7 * ang + 0.3));
    const Eigen::Matrix3d r_bi =
        Eigen::Quaterniond(q[0], q[1], q[2], q[3]).toRotationMatrix().transpose();
    const Eigen::Vector3d b_body = r_bi * b_inertial;
    Eigen::VectorXd readings = b_body;
    step_controller(idx, dt, q, omega, q_goal, w_goal, Eigen::VectorXd::Zero(0),
                    readings, sc, rt, ctrl_work, wheel_cmd, dipole_cmd);
    if (dipole_cmd.cwiseAbs().maxCoeff() > 0.0) {
      any_nonzero_dipole = true;
    }
    const Eigen::Vector3d torque = dipole_cmd.head<3>().cross(b_body);
    omega += dt * (inv_inertia * (torque - omega.cross(inertia * omega)));
    const Eigen::Vector4d w_q(0.0, -omega[0], -omega[1], -omega[2]);
    q += 0.5 * dt * quat_mul(w_q, q);
    q.normalize();
  }

  CHECK(any_nonzero_dipole);
  const Eigen::Vector3d h1 = inertia * omega;
  const double e_ss1 =
      (Eigen::Vector3d(0.0, 0.0, 1.0) - h1 / 7e-4).norm();
  CHECK(e_ss1 < e_ss0);

  return 0;
}
