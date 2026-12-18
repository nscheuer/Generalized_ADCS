#include "check.hpp"
#include "hardware/ADCS_subsystem/controllers/lovera.hpp"
#include "hardware/ADCS_subsystem/controllers/runtime.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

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
  bool threw_eps = false;
  try {
    Lovera bad(1.0, 1.0, 0.0);
  } catch (const std::invalid_argument &) {
    threw_eps = true;
  }
  CHECK(threw_eps);

  bool threw_kp = false;
  try {
    Lovera bad(std::numeric_limits<double>::infinity(), 1.0, 1.0);
  } catch (const std::invalid_argument &) {
    threw_kp = true;
  }
  CHECK(threw_kp);

  auto lovera = std::make_shared<Lovera>(4.0e-4, 2.0e-2, 0.05);
  CHECK(lovera->kind() == CTRL_LOVERA);
  CHECK(std::abs(lovera->epsilon() - 0.05) < 1e-12);

  bool threw_sensor = false;
  try {
    lovera->validate_sensors({"Gyroscope"});
  } catch (const std::invalid_argument &) {
    threw_sensor = true;
  }
  CHECK(threw_sensor);
  lovera->validate_sensors({"Magnetometer"});

  Eigen::MatrixXd mtq_axes = Eigen::Matrix3d::Identity();
  Eigen::VectorXd mtq_max = Eigen::VectorXd::Constant(3, 10.0);
  ControllerTable table;
  const std::size_t idx = table.register_controller(lovera);
  const ControllerRuntime rt =
      prepare_controllers({}, {"Magnetometer"}, mtq_axes, mtq_max, &table);

  SensorConfig sc;
  sc.push_back(SensorEntry{1, Eigen::Vector4d(1.0, 0.0, 0.0, 0.0), true, 0});

  Eigen::VectorXd ctrl_work = init_controller_work();
  Eigen::VectorXd wheel_cmd = Eigen::VectorXd::Zero(0);
  Eigen::VectorXd dipole_cmd = Eigen::VectorXd::Zero(3);

  // Check zero B-field returns NaN torque and zero dipole
  Eigen::VectorXd zero_readings = Eigen::VectorXd::Zero(3);
  const auto [ff_t0, ff_q0, ff_w0, ref_t0] = step_controller(
      idx, 0.1, Eigen::Vector4d(1.0, 0.0, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Vector4d(1.0, 0.0, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::VectorXd::Zero(0), zero_readings, sc, rt, ctrl_work, wheel_cmd,
      dipole_cmd);
  CHECK(dipole_cmd.isZero(1e-15));
  CHECK(ref_t0.array().isNaN().all());

  // Check closed-loop convergence with rotating magnetic field
  Eigen::Vector4d q(std::cos(0.25), std::sin(0.25), 0.0, 0.0);
  Eigen::Vector3d omega(0.0005, -0.0005, 0.0005);
  const Eigen::Vector4d q_goal(1.0, 0.0, 0.0, 0.0);
  const Eigen::Vector3d w_goal = Eigen::Vector3d::Zero();
  const Eigen::Matrix3d inertia = Eigen::Vector3d(0.15, 0.12, 0.08).asDiagonal();
  const Eigen::Matrix3d inv_inertia = inertia.inverse();
  const double dt = 0.5;
  const double initial_err =
      2.0 * std::acos(std::min(1.0, std::abs(q.dot(q_goal))));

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
    const Eigen::Vector3d torque = dipole_cmd.head<3>().cross(b_body);
    omega += dt * (inv_inertia * (torque - omega.cross(inertia * omega)));
    const Eigen::Vector4d w_q(0.0, -omega[0], -omega[1], -omega[2]);
    q += 0.5 * dt * quat_mul(w_q, q);
    q.normalize();
  }

  const double final_err =
      2.0 * std::acos(std::min(1.0, std::abs(q.dot(q_goal))));
  CHECK(final_err < initial_err);
  return 0;
}
