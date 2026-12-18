#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_CONTROLLER_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_CONTROLLER_HPP

#include <Eigen/Core>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace omni::hardware::controllers {

inline constexpr int CTRL_NONE = 0;
inline constexpr int CTRL_BDOT = 1;
inline constexpr int CTRL_BCROSS = 2;
inline constexpr int CTRL_ATTITUDE = 3;
inline constexpr int CTRL_LOVERA = 4;
inline constexpr int CTRL_WISNIEWSKI = 5;
inline constexpr int CTRL_MAGSPIN = 6;
inline constexpr int CTRL_WISNIEWSKI_PD = 8;

// Return target * conjugate(current) for attitude feedback.
Eigen::Vector4d feedback_quaternion(const Eigen::Vector4d &target, const Eigen::Vector4d &current);

// At a half-turn choose the largest component positive, breaking ties X, Y, Z.
inline Eigen::Vector3d half_turn_axis(Eigen::Vector3d axis) {
  int pivot = 0;
  for (int i = 1; i < 3; ++i)
    if (std::abs(axis[i]) > std::abs(axis[pivot]))
      pivot = i;
  if (axis[pivot] < 0.0)
    axis = -axis;
  return axis;
}

struct SensorEntry {
  int code = -1; // 0 = gyroscope, 1 = magnetometer
  Eigen::Vector4d orientation = Eigen::Vector4d(1.0, 0.0, 0.0, 0.0);
  bool enabled = true;
  Eigen::Index offset = 0;
};

using SensorConfig = std::vector<SensorEntry>;

std::pair<Eigen::Vector3d, Eigen::Vector3d>
magnetic_attitude_error(const Eigen::Vector4d &q,
                        const Eigen::Vector3d &omega,
                        const Eigen::Vector4d &q_goal,
                        const Eigen::Vector3d &w_goal);

std::pair<bool, Eigen::Vector3d>
read_first_sensor_body(int target_code,
                       const Eigen::Ref<const Eigen::VectorXd> &readings,
                       const SensorConfig &sensor_config);

void allocate_dipoles(const Eigen::Vector3d &dipole_body,
                      const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
                      const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
                      Eigen::Ref<Eigen::VectorXd> dipole_commands);

class Controller {
public:
  virtual ~Controller() = default;
  virtual int kind() const = 0;
  virtual void
  validate_sensors(const std::vector<std::string> &sensor_types) const = 0;
  virtual Eigen::VectorXd to_params() const = 0;
};

class NoController final : public Controller {
public:
  int kind() const override { return CTRL_NONE; }
  void
  validate_sensors(const std::vector<std::string> & /*sensor_types*/) const override {}
  Eigen::VectorXd to_params() const override { return Eigen::VectorXd::Zero(1); }
};

} // namespace omni::hardware::controllers

#endif
