#include "check.hpp"
#include "hardware/ADCS_subsystem/controllers/runtime.hpp"
#include "hardware/ADCS_subsystem/controllers/wisniewski.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

using namespace omni::hardware::controllers;

namespace {
Eigen::Vector4d quat_mul(const Eigen::Vector4d &a, const Eigen::Vector4d &b) {
  return Eigen::Vector4d(a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                         a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                         a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                         a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]);
}
} // namespace

int main() {
  bool threw_gain = false;
  try {
    Wisniewski bad(std::numeric_limits<double>::quiet_NaN(), 1.0);
  } catch (const std::invalid_argument &) {
    threw_gain = true;
  }
  CHECK(threw_gain);

  auto wis = std::make_shared<Wisniewski>(0.01, 0.005);
  CHECK(wis->kind() == CTRL_WISNIEWSKI);
  CHECK(!wis->gyro_compensation());
  CHECK((wis->lambda_s() - 0.01 * Eigen::Matrix3d::Identity()).isZero(0.0));
  CHECK((wis->lambda_q() - 0.005 * Eigen::Matrix3d::Identity()).isZero(0.0));

  bool threw_sensor = false;
  try {
    wis->validate_sensors({"Gyroscope"});
  } catch (const std::invalid_argument &) {
    threw_sensor = true;
  }
  CHECK(threw_sensor);
  wis->validate_sensors({"Magnetometer"});

  const Eigen::Matrix3d inertia = Eigen::Vector3d(0.15, 0.12, 0.08).asDiagonal();
  Eigen::MatrixXd mtq_axes = Eigen::Matrix3d::Identity();
  Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 10.0);
  ControllerTable table;
  const std::size_t idx = table.register_controller(wis);
  const ControllerRuntime rt = prepare_controllers({}, {"Magnetometer"}, mtq_axes, mtq_max, &table,
                                                   nullptr, nullptr, &inertia);

  SensorConfig sc;
  sc.push_back(SensorEntry{1, Eigen::Vector4d(1.0, 0.0, 0.0, 0.0), true, 0});

  Eigen::VectorXd ctrl_work = init_controller_work();
  Eigen::VectorXd wheel_cmd = Eigen::VectorXd::Zero(0);
  Eigen::VectorXd dipole_cmd = Eigen::VectorXd::Zero(3);

  // A zero field gives a NaN torque and a zero dipole.
  Eigen::VectorXd zero_readings = Eigen::VectorXd::Zero(3);
  const auto [ff_t0, ff_q0, ff_w0, ref_t0] = step_controller(
      idx, 0.1, Eigen::Vector4d(1.0, 0.0, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Vector4d(1.0, 0.0, 0.0, 0.0), Eigen::Vector3d::Zero(), Eigen::VectorXd::Zero(0),
      zero_readings, sc, rt, ctrl_work, wheel_cmd, dipole_cmd);
  CHECK(dipole_cmd.isZero(1e-15));
  CHECK(ref_t0.array().isNaN().all());

  // At rest, 60 degrees about x from the goal: e_q = (-1/2, 0, 0), so
  // tau = -lambda_s lambda_q e_q = (2.5e-5, 0, 0) N m.
  {
    const Eigen::Vector4d q(std::sqrt(3.0) / 2.0, 0.5, 0.0, 0.0);
    Eigen::VectorXd readings = Eigen::Vector3d(0.0, 3.0e-5, 4.0e-5);
    const auto [ff_t, ff_q, ff_w, ref_t] =
        step_controller(idx, 0.1, q, Eigen::Vector3d::Zero(), Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
                        Eigen::Vector3d::Zero(), Eigen::VectorXd::Zero(0), readings, sc, rt,
                        ctrl_work, wheel_cmd, dipole_cmd);
    CHECK((ref_t - Eigen::Vector3d(2.5e-5, 0.0, 0.0)).norm() < 1e-18);
    const Eigen::Vector3d b = readings.head<3>();
    const Eigen::Vector3d expected = b.cross(ref_t) / b.squaredNorm();
    CHECK((dipole_cmd - expected).norm() < 1e-12 * expected.norm());
  }

  // Closed loop with a rotating magnetic field.
  Eigen::Vector4d q(std::cos(0.25), std::sin(0.25), 0.0, 0.0);
  Eigen::Vector3d omega(0.0005, -0.0005, 0.0005);
  const Eigen::Vector4d q_goal(1.0, 0.0, 0.0, 0.0);
  const Eigen::Vector3d w_goal = Eigen::Vector3d::Zero();
  const Eigen::Matrix3d inv_inertia = inertia.inverse();
  const double dt = 0.5;
  const double initial_err = 2.0 * std::acos(std::min(1.0, std::abs(q.dot(q_goal))));

  for (int step = 0; step < 7200; ++step) {
    const double t = step * dt;
    const double ang = 0.05 * t;
    const Eigen::Vector3d b_inertial(2.5e-5 * std::cos(ang), 2.5e-5 * std::sin(ang),
                                     2.0e-5 * std::cos(0.7 * ang + 0.3));
    const Eigen::Matrix3d r_bi =
        Eigen::Quaterniond(q[0], q[1], q[2], q[3]).toRotationMatrix().transpose();
    const Eigen::Vector3d b_body = r_bi * b_inertial;
    Eigen::VectorXd readings = b_body;
    step_controller(idx, dt, q, omega, q_goal, w_goal, Eigen::VectorXd::Zero(0), readings, sc, rt,
                    ctrl_work, wheel_cmd, dipole_cmd);
    const Eigen::Vector3d torque = dipole_cmd.head<3>().cross(b_body);
    omega += dt * (inv_inertia * (torque - omega.cross(inertia * omega)));
    const Eigen::Vector4d w_q(0.0, -omega[0], -omega[1], -omega[2]);
    q += 0.5 * dt * quat_mul(w_q, q);
    q.normalize();
  }

  const double final_err = 2.0 * std::acos(std::min(1.0, std::abs(q.dot(q_goal))));
  CHECK(final_err < 0.01 * initial_err);
  return 0;
}
