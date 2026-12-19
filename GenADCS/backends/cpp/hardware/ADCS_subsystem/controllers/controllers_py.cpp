#include "controllers.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace ctrl = omni::hardware::controllers;

namespace {

// Build HoganSchaubManagement from a scalar or per-wheel ``target_momentum``.
std::shared_ptr<ctrl::HoganSchaubManagement>
make_hogan_schaub(double gain, const py::handle &target, double mtq_gain) {
  auto arr =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          target);
  if (!arr) {
    throw std::invalid_argument(
        "target_momentum must be a scalar or a 1-D per-wheel sequence");
  }
  if (arr.ndim() == 0) {
    return std::make_shared<ctrl::HoganSchaubManagement>(gain, *arr.data(),
                                                         mtq_gain);
  }
  if (arr.ndim() != 1 || arr.size() == 0) {
    throw std::invalid_argument(
        "target_momentum must be a scalar or a non-empty 1-D per-wheel "
        "sequence");
  }
  Eigen::VectorXd t(arr.size());
  for (py::ssize_t i = 0; i < arr.size(); ++i) {
    t[i] = arr.data()[i];
  }
  return std::make_shared<ctrl::HoganSchaubManagement>(gain, t, mtq_gain);
}

Eigen::Matrix3d parse_gain_matrix(const py::handle &obj, const std::string &name) {
  using GainArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
  auto arr = GainArray::ensure(obj);
  if (!arr) {
    throw std::invalid_argument(name +
                                " must be a scalar, 3-vector, or 3x3 matrix");
  }
  if (arr.ndim() == 0) {
    return ctrl::to_gain_matrix(*arr.data(), name);
  }
  if (arr.ndim() == 1 && arr.shape(0) == 3) {
    Eigen::Vector3d v(arr.at(0), arr.at(1), arr.at(2));
    return ctrl::to_gain_matrix(v, name);
  }
  if (arr.ndim() == 2 && arr.shape(0) == 3 && arr.shape(1) == 3) {
    Eigen::Matrix3d m;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        m(r, c) = arr.at(r, c);
      }
    }
    return ctrl::to_gain_matrix(m, name);
  }
  throw std::invalid_argument(name +
                              " must be a scalar, 3-vector, or 3x3 matrix");
}

std::vector<std::string> extract_sensor_types(const py::handle &sensors) {
  std::vector<std::string> names;
  for (py::handle item : sensors) {
    names.push_back(
        py::str(py::type::handle_of(item).attr("__name__")).cast<std::string>());
  }
  return names;
}

} // namespace

void bind_controllers(py::module_ &module) {
  py::class_<ctrl::Feedforward, std::shared_ptr<ctrl::Feedforward>>(
      module, "Feedforward", "Base class of the feedforward stage of AttitudeController.")
      .def_property_readonly("kind", &ctrl::Feedforward::kind)
      .def("to_params", &ctrl::Feedforward::to_params,
           "Return the fixed-width float64 parameter vector of this stage for the compiled "
           "control loop.");

  py::class_<ctrl::Passthrough, ctrl::Feedforward, std::shared_ptr<ctrl::Passthrough>>(
      module, "Passthrough",
      "Feedforward stage that passes the goal attitude and rate on as the desired trajectory, "
      "with no slew shaping and no feedforward torque.")
      .def(py::init<>(), "Create the stage. It takes no arguments.");

  py::class_<ctrl::Feedback, std::shared_ptr<ctrl::Feedback>>(
      module, "Feedback", "Base class of the feedback law of AttitudeController.")
      .def_property_readonly("kind", &ctrl::Feedback::kind)
      .def("to_matrices", &ctrl::Feedback::to_matrices,
           "Return the gains (kp, kd) as two 3 x 3 matrices.");

  py::class_<ctrl::MRPFeedbackLinearized, ctrl::Feedback,
             std::shared_ptr<ctrl::MRPFeedbackLinearized>>(
      module, "MRPFeedbackLinearized",
      "Feedback-linearized attitude tracking law on the modified Rodrigues parameter error e, "
      "with closed-loop error dynamics e_ddot + kd e_dot + kp e = 0.")
      .def(py::init([](const py::handle &kp, const py::handle &kd) {
             auto kp_mat = parse_gain_matrix(kp, "kp");
             auto kd_mat = parse_gain_matrix(kd, "kd");
             return std::make_shared<ctrl::MRPFeedbackLinearized>(kp_mat,
                                                                  kd_mat);
           }),
           py::arg("kp"), py::arg("kd"),
           "Create the law from the gains kp (1/s^2) and kd (1/s). Each is a finite scalar, a "
           "3-vector (placed on the diagonal) or a 3 x 3 matrix that is used as given.")
      .def_property_readonly("kp", &ctrl::MRPFeedbackLinearized::kp)
      .def_property_readonly("kd", &ctrl::MRPFeedbackLinearized::kd);

  py::class_<ctrl::QuaternionPD, ctrl::Feedback, std::shared_ptr<ctrl::QuaternionPD>>(
      module, "QuaternionPD",
      "Quaternion PD feedback law with gyroscopic compensation: tau = -kp q_e - kd omega_e + "
      "omega x H, with q_e the vector part of the error quaternion and omega_e the body rate "
      "error.")
      .def(py::init([](const py::handle &kp, const py::handle &kd) {
             auto kp_mat = parse_gain_matrix(kp, "kp");
             auto kd_mat = parse_gain_matrix(kd, "kd");
             return std::make_shared<ctrl::QuaternionPD>(kp_mat, kd_mat);
           }),
           py::arg("kp"), py::arg("kd"),
           "Create the law from the gains kp (N m) and kd (N m per rad/s). Each is a finite "
           "scalar, a 3-vector (placed on the diagonal) or a 3 x 3 matrix that is used as given.")
      .def_property_readonly("kp", &ctrl::QuaternionPD::kp)
      .def_property_readonly("kd", &ctrl::QuaternionPD::kd);

  py::class_<ctrl::Desaturation, std::shared_ptr<ctrl::Desaturation>>(
      module, "Desaturation",
      "Base class of the reaction-wheel momentum management stage of AttitudeController.")
      .def_property_readonly("kind", &ctrl::Desaturation::kind)
      .def("to_params", &ctrl::Desaturation::to_params,
           "Return (gain, target_momentum, mtq_gain) as a float64 vector. The target entry is NaN "
           "when there is one target per wheel.")
      .def("target_vector", &ctrl::Desaturation::target_vector, py::arg("n_wheels"),
           "Return the wheel momentum target in N m s for each of n_wheels wheels. A scalar "
           "target is repeated for every wheel, and a per-wheel target of another length raises "
           "ValueError. Without momentum management the targets are zero.");

  py::class_<ctrl::NoDesaturation, ctrl::Desaturation, std::shared_ptr<ctrl::NoDesaturation>>(
      module, "NoDesaturation",
      "Momentum management stage that does nothing: the null-space wheel command is zero.")
      .def(py::init<>(), "Create the stage. It takes no arguments.");

  py::class_<ctrl::HoganSchaubManagement, ctrl::Desaturation,
             std::shared_ptr<ctrl::HoganSchaubManagement>>(
      module, "HoganSchaubManagement",
      "Continuous reaction-wheel momentum management in the null space of the wheel axes (Hogan "
      "and Schaub), with optional momentum dumping through the magnetorquers.")
      .def(py::init([](double gain, const py::object &target_momentum,
                       double mtq_gain) {
             return make_hogan_schaub(gain, target_momentum, mtq_gain);
           }),
           py::arg("gain"), py::arg("target_momentum") = 0.0, py::arg("mtq_gain") = 0.0,
           "Create the stage with the null-space wheel command u_0 = gain (h - target_momentum), "
           "where h is the wheel momentum. gain is finite and positive. target_momentum is the "
           "wheel momentum target in N m s: one scalar for every wheel (default 0) or one entry "
           "per wheel. mtq_gain (default 0, which turns dumping off) scales the dipole mtq_gain "
           "(H_err x B) / B^2 that dumps the net wheel momentum error H_err, with B the measured "
           "body field.")
      .def_property_readonly("gain", &ctrl::HoganSchaubManagement::gain)
      .def_property_readonly(
          "target_momentum",
          [](const ctrl::HoganSchaubManagement &self) -> py::object {
            if (self.per_wheel()) {
              return py::cast(Eigen::VectorXd(self.target_momenta()));
            }
            return py::float_(self.target_momentum());
          })
      .def_property_readonly("per_wheel",
                             &ctrl::HoganSchaubManagement::per_wheel)
      .def_property_readonly("mtq_gain",
                             &ctrl::HoganSchaubManagement::mtq_gain);

  py::class_<ctrl::Allocator, std::shared_ptr<ctrl::Allocator>>(
      module, "Allocator", "Base class of the torque allocation stage of AttitudeController.")
      .def_property_readonly("kind", &ctrl::Allocator::kind);

  py::class_<ctrl::L2Allocator, ctrl::Allocator, std::shared_ptr<ctrl::L2Allocator>>(
      module, "L2Allocator",
      "Reaction-wheel torque allocator with the smallest 2-norm of the wheel torques "
      "(Moore-Penrose pseudoinverse).")
      .def(py::init<>(), "Create the stage. It takes no arguments.");

  py::class_<ctrl::LInfinityAllocator, ctrl::Allocator, std::shared_ptr<ctrl::LInfinityAllocator>>(
      module, "LInfinityAllocator",
      "Reaction-wheel torque allocator that minimizes the largest wheel torque (smallest infinity "
      "norm).")
      .def(py::init<>(), "Create the stage. It takes no arguments.");

  py::class_<ctrl::LPAllocator, ctrl::Allocator, std::shared_ptr<ctrl::LPAllocator>>(
      module, "LPAllocator",
      "Combined reaction-wheel and magnetorquer torque allocator that solves a linear program.")
      .def(py::init<>(), "Create the stage. It takes no arguments.");

  py::class_<ctrl::QPAllocator, ctrl::Allocator, std::shared_ptr<ctrl::QPAllocator>>(
      module, "QPAllocator",
      "Combined reaction-wheel and magnetorquer torque allocator that solves a box-constrained "
      "quadratic program.")
      .def(py::init<>(), "Create the stage. It takes no arguments.");

  py::class_<ctrl::Controller, std::shared_ptr<ctrl::Controller>>(
      module, "Controller", "Base class of the ADCS control laws.")
      .def_property_readonly("kind", &ctrl::Controller::kind)
      .def(
          "validate_sensors",
          [](const ctrl::Controller &self, const py::handle &sensors) {
            self.validate_sensors(extract_sensor_types(sensors));
          },
          py::arg("sensors"),
          "Raise ValueError when sensors, the sequence of onboard sensor objects, lacks a sensor "
          "type that the control law needs. Sensors are matched by class name.")
      .def("to_params", &ctrl::Controller::to_params,
           "Return the fixed-width float64 parameter vector that the compiled control loop reads "
           "for this controller.");

  py::class_<ctrl::NoController, ctrl::Controller, std::shared_ptr<ctrl::NoController>>(
      module, "NoController", "Controller that commands no actuator.")
      .def(py::init<>(), "Create the controller. It takes no arguments.");

  py::class_<ctrl::BDot, ctrl::Controller, std::shared_ptr<ctrl::BDot>>(
      module, "BDot",
      "B-dot detumbling law for magnetorquers: dipole m = -gain dB/dt, with B the magnetometer "
      "reading in body axes (tesla). It requires a Magnetometer.")
      .def(py::init<double>(), py::arg("gain"),
           "Create the law. gain is finite and positive, in A m^2 s/tesla.")
      .def_property_readonly("gain", &ctrl::BDot::gain);

  py::class_<ctrl::BCross, ctrl::Controller, std::shared_ptr<ctrl::BCross>>(
      module, "BCross",
      "B-cross rate-damping law for magnetorquers: dipole m = gain (omega x B) / B^2, with omega "
      "the gyroscope reading (rad/s) and B the magnetometer reading (tesla), both in body axes. "
      "It requires a Magnetometer and a Gyroscope.")
      .def(py::init<double>(), py::arg("gain"), "Create the law. gain is finite and positive.")
      .def_property_readonly("gain", &ctrl::BCross::gain);

  py::class_<ctrl::Lovera, ctrl::Controller, std::shared_ptr<ctrl::Lovera>>(
      module, "Lovera",
      "Lovera-Astolfi attitude controller for magnetorquers only: dipole m = (B x tau) / B^2 with "
      "the torque request tau = -(epsilon^2 kp e_q + epsilon kd w_e), where e_q is the quaternion "
      "vector error, w_e the body rate error and B the measured body field. It requires a "
      "Magnetometer.")
      .def(py::init([](const py::handle &kp, const py::handle &kd, double epsilon,
                       bool gyro_compensation) {
             auto kp_mat = parse_gain_matrix(kp, "kp");
             auto kd_mat = parse_gain_matrix(kd, "kd");
             return std::make_shared<ctrl::Lovera>(kp_mat, kd_mat, epsilon, gyro_compensation);
           }),
           py::arg("kp"), py::arg("kd"), py::arg("epsilon") = 1.0,
           py::arg("gyro_compensation").noconvert() = false,
           "Create the law from the gains kp (N m) and kd (N m per rad/s), each a finite scalar, "
           "a 3-vector (placed on the diagonal) or a 3 x 3 matrix. epsilon is the finite, "
           "positive time-scale factor (default 1). gyro_compensation (default false) adds the "
           "gyroscopic torque from the controller inertia and the wheel momenta to tau before the "
           "magnetic projection.")
      .def_property_readonly("gyro_compensation", &ctrl::Lovera::gyro_compensation)
      .def_property_readonly("kp", &ctrl::Lovera::kp)
      .def_property_readonly("kd", &ctrl::Lovera::kd)
      .def_property_readonly("epsilon", &ctrl::Lovera::epsilon);

  py::class_<ctrl::Wisniewski, ctrl::Controller, std::shared_ptr<ctrl::Wisniewski>>(
      module, "Wisniewski",
      "Wisniewski sliding-mode attitude controller for magnetorquers only. With the sliding "
      "surface s = J w_e + lambda_q e_q, the torque request is tau = J (w x w_e) - lambda_q "
      "de_q/dt - lambda_s s and the dipole is m = (B x tau) / B^2. J is the controller inertia, "
      "e_q the quaternion vector error, w_e the body rate error and B the measured body field. It "
      "requires a Magnetometer.")
      .def(py::init(
               [](const py::handle &lambda_s, const py::handle &lambda_q, bool gyro_compensation) {
                 auto s_mat = parse_gain_matrix(lambda_s, "lambda_s");
                 auto q_mat = parse_gain_matrix(lambda_q, "lambda_q");
                 return std::make_shared<ctrl::Wisniewski>(s_mat, q_mat, gyro_compensation);
               }),
           py::arg("lambda_s"), py::arg("lambda_q"),
           py::arg("gyro_compensation").noconvert() = false,
           "Create the law from the sliding-surface gain lambda_s (1/s) and the attitude gain "
           "lambda_q (N m s), each a finite scalar, a 3-vector (placed on the diagonal) or a 3 x "
           "3 matrix. gyro_compensation (default false) adds the gyroscopic torque from the "
           "controller inertia and the wheel momenta to tau before the magnetic projection.")
      // Any other call: name the gains, and point the PD gains to WisniewskiPD.
      .def(py::init(
               [](const py::args &, const py::kwargs &kwargs) -> std::shared_ptr<ctrl::Wisniewski> {
                 if (kwargs.contains("kp") || kwargs.contains("kd")) {
                   throw py::type_error(
                       "Wisniewski is the sliding-mode law of GenADCS 0.2.2 and takes lambda_s "
                       "(sliding-surface gain) and lambda_q (attitude gain), not kp and kd. "
                       "The constant-gain PD law with kp and kd is now WisniewskiPD.");
                 }
                 throw py::type_error("Wisniewski takes lambda_s, lambda_q and an optional bool "
                                      "gyro_compensation");
               }),
           "Reject any other call with a TypeError that names the gains lambda_s and lambda_q. "
           "The gains kp and kd belong to WisniewskiPD.")
      .def_property_readonly("gyro_compensation", &ctrl::Wisniewski::gyro_compensation)
      .def_property_readonly("lambda_s", &ctrl::Wisniewski::lambda_s)
      .def_property_readonly("lambda_q", &ctrl::Wisniewski::lambda_q);

  py::class_<ctrl::WisniewskiPD, ctrl::Controller, std::shared_ptr<ctrl::WisniewskiPD>>(
      module, "WisniewskiPD",
      "Constant-gain PD attitude controller for magnetorquers only, on the unit field direction: "
      "dipole m = (B / norm(B)) x u with u = -(kp e_q + kd w_e), where e_q is the quaternion "
      "vector error, w_e the body rate error and B the measured body field. It requires a "
      "Magnetometer.")
      .def(py::init([](const py::handle &kp, const py::handle &kd, bool gyro_compensation) {
             auto kp_mat = parse_gain_matrix(kp, "kp");
             auto kd_mat = parse_gain_matrix(kd, "kd");
             return std::make_shared<ctrl::WisniewskiPD>(kp_mat, kd_mat, gyro_compensation);
           }),
           py::arg("kp"), py::arg("kd"), py::arg("gyro_compensation").noconvert() = false,
           "Create the law from the gains kp (A m^2) and kd (A m^2 per rad/s), each a finite "
           "scalar, a 3-vector (placed on the diagonal) or a 3 x 3 matrix. gyro_compensation "
           "(default false) adds the gyroscopic torque from the controller inertia and the wheel "
           "momenta before the magnetic projection.")
      .def_property_readonly("gyro_compensation", &ctrl::WisniewskiPD::gyro_compensation)
      .def_property_readonly("kp", &ctrl::WisniewskiPD::kp)
      .def_property_readonly("kd", &ctrl::WisniewskiPD::kd);

  py::class_<ctrl::MagSpin, ctrl::Controller, std::shared_ptr<ctrl::MagSpin>>(
      module, "MagSpin",
      "Spin-stabilized vector-pointing controller for magnetorquers only. It first drives the "
      "body angular momentum H = J omega to target_momentum along axis, then steers its direction "
      "to the target of a vector goal. It requires a Magnetometer and does not accept a "
      "QuaternionGoal.")
      .def(py::init([](const Eigen::Vector3d &axis, double target_momentum,
                       double tol_ss, double tol_p, double k,
                       std::optional<double> max_dipole) {
             return std::make_shared<ctrl::MagSpin>(
                 axis, target_momentum, tol_ss, tol_p, k, max_dipole);
           }),
           py::arg("axis") = Eigen::Vector3d(0.0, 0.0, 1.0),
           py::arg("target_momentum") = 7e-4, py::arg("tol_ss") = 0.26,
           py::arg("tol_p") = 0.15, py::arg("k") = 1e5,
           py::arg("max_dipole") = std::nullopt,
           "Create the controller. axis is the body spin axis (finite and nonzero, normalized; "
           "default +Z) and target_momentum the momentum magnitude in N m s. tol_ss and tol_p are "
           "dimensionless thresholds: the controller corrects the spin error norm(axis - H / "
           "target_momentum) while it exceeds tol_ss, then the pointing error while it exceeds "
           "tol_p, and otherwise commands zero. k is the gain of the tanh saturation (positive; "
           "infinity gives full dipole). max_dipole is the commanded dipole magnitude in A m^2; "
           "None uses the largest magnetorquer limit.")
      .def_property_readonly("axis", &ctrl::MagSpin::axis)
      .def_property_readonly("target_momentum",
                             &ctrl::MagSpin::target_momentum)
      .def_property_readonly("tol_ss", &ctrl::MagSpin::tol_ss)
      .def_property_readonly("tol_p", &ctrl::MagSpin::tol_p)
      .def_property_readonly("k", &ctrl::MagSpin::k)
      .def_property_readonly("max_dipole", &ctrl::MagSpin::max_dipole);

  py::class_<ctrl::AttitudeController, ctrl::Controller, std::shared_ptr<ctrl::AttitudeController>>(
      module, "AttitudeController",
      "Reaction-wheel attitude controller in four stages: feedforward, feedback, torque "
      "allocation and momentum management.")
      .def(py::init([](std::shared_ptr<ctrl::Feedback> feedback,
                       std::shared_ptr<ctrl::Feedforward> feedforward,
                       std::shared_ptr<ctrl::Allocator> allocator,
                       std::shared_ptr<ctrl::Desaturation> desaturation) {
             return std::make_shared<ctrl::AttitudeController>(
                 std::move(feedback), std::move(feedforward),
                 std::move(allocator), std::move(desaturation));
           }),
           py::arg("feedback"), py::arg("feedforward") = nullptr, py::arg("allocator") = nullptr,
           py::arg("desaturation") = nullptr,
           "Create the controller from a Feedback law. feedforward defaults to Passthrough, "
           "allocator to L2Allocator and desaturation to NoDesaturation.")
      .def_property_readonly("feedback", &ctrl::AttitudeController::feedback)
      .def_property_readonly("feedforward",
                             &ctrl::AttitudeController::feedforward)
      .def_property_readonly("allocator", &ctrl::AttitudeController::allocator)
      .def_property_readonly("desaturation",
                             &ctrl::AttitudeController::desaturation);

  module.def("passthrough_step", &ctrl::passthrough_step, py::arg("q_goal"), py::arg("w_goal"),
             py::arg("q_current"),
             "Return (q_d, w_d, w_d_dot, ff_torque): the goal attitude q_goal and body rate "
             "w_goal (rad/s) as the desired trajectory, with zero desired angular acceleration "
             "and zero feedforward torque. A NaN q_goal is replaced by q_current and a NaN w_goal "
             "by zero.");
  module.def("mrp_feedback_linearized_step", &ctrl::mrp_feedback_linearized_step, py::arg("q"),
             py::arg("omega"), py::arg("q_d"), py::arg("omega_d"), py::arg("omega_d_dot"),
             py::arg("ff_torque"), py::arg("wheel_momenta"), py::arg("total_inertia"),
             py::arg("bus_inertia"), py::arg("wheel_axes"), py::arg("kp"), py::arg("kd"),
             "Return the body torque command (N m) of the feedback-linearized MRP law: omega x H "
             "+ bus_inertia nu + ff_torque, where H is total_inertia omega plus the wheel momenta "
             "along wheel_axes and nu the commanded angular acceleration. q and q_d are the "
             "current and desired scalar-first quaternions from inertial to body axes. omega, "
             "omega_d (rad/s) and omega_d_dot (rad/s^2) are in body axes, wheel_momenta is in N m "
             "s, the inertias are in kg m^2 and wheel_axes holds one unit axis per row.");
  module.def("quaternion_pd_step", &ctrl::quaternion_pd_step, py::arg("q"), py::arg("omega"),
             py::arg("q_d"), py::arg("omega_d"), py::arg("ff_torque"), py::arg("wheel_momenta"),
             py::arg("total_inertia"), py::arg("wheel_axes"), py::arg("kp"), py::arg("kd"),
             "Return the body torque command (N m) of the quaternion PD law: -kp q_e - kd (omega "
             "- omega_d) + omega x H + ff_torque, where q_e is the vector part of the error "
             "quaternion q_d conj(q) with a non-negative scalar part and H is total_inertia omega "
             "plus the wheel momenta along wheel_axes. q and q_d are scalar-first quaternions "
             "from inertial to body axes, the rates are in body axes (rad/s), wheel_momenta is in "
             "N m s, total_inertia in kg m^2 and wheel_axes holds one unit axis per row.");
  module.def(
      "hogan_schaub_u0",
      [](const Eigen::VectorXd &wheel_momenta, double gain,
         const py::object &target_momentum) {
        auto arr = py::array_t<double, py::array::c_style |
                                           py::array::forcecast>::ensure(
            target_momentum);
        if (!arr || arr.ndim() > 1) {
          throw std::invalid_argument(
              "target_momentum must be a scalar or a 1-D per-wheel sequence");
        }
        Eigen::VectorXd t(wheel_momenta.size());
        if (arr.ndim() == 0) {
          t.setConstant(*arr.data());
        } else {
          if (arr.size() != wheel_momenta.size()) {
            throw std::invalid_argument(
                "target_momentum must have one entry per wheel");
          }
          for (py::ssize_t i = 0; i < arr.size(); ++i) {
            t[i] = arr.data()[i];
          }
        }
        return ctrl::hogan_schaub_u0(wheel_momenta, gain, t);
      },
      py::arg("wheel_momenta"), py::arg("gain"), py::arg("target_momentum"),
      "Return the null-space wheel command u_0 = gain (wheel_momenta - target_momentum), "
      "one entry per wheel. wheel_momenta is in N m s. target_momentum is a scalar or has "
      "one entry per wheel.");
  module.def("allocate_l2", &ctrl::allocate_l2, py::arg("tau_c"), py::arg("a_pinv"),
             py::arg("null_proj"), py::arg("u_0"), py::arg("max_torque"),
             "Return the wheel torque commands (N m) for the body torque tau_c (N m): a_pinv "
             "tau_c plus the largest fraction between 0 and 1 of the null-space term null_proj "
             "u_0 that keeps every wheel within max_torque. a_pinv is the pseudoinverse of the "
             "wheel axis matrix (one row per wheel, 3 columns). If a_pinv tau_c alone exceeds a "
             "limit, it is clipped and the null-space term is dropped.");
  module.def("allocate_linfinity", &ctrl::allocate_linfinity, py::arg("tau_c"), py::arg("a_pinv"),
             py::arg("null_basis"), py::arg("null_proj"), py::arg("u_0"), py::arg("max_torque"),
             "Return the wheel torque commands (N m) for the body torque tau_c (N m) with the "
             "smallest peak wheel torque, plus the null-space term null_proj u_0 within "
             "max_torque. a_pinv is the pseudoinverse of the wheel axis matrix (one row per "
             "wheel, 3 columns) and null_basis spans its null space (one row per wheel).");
  module.def("allocate_lp", &ctrl::allocate_lp, py::arg("tau_ref"), py::arg("a_rw"),
             py::arg("a_mtq"), py::arg("b_body"), py::arg("rw_max_torque"),
             py::arg("mtq_max_dipole"),
             "Return (u_rw, u_mtq): wheel torques (N m) and magnetorquer dipoles (A m^2) that "
             "produce the largest feasible part of the body torque tau_ref (N m) along its "
             "direction, with the least normalized effort at that torque. a_rw and a_mtq hold the "
             "wheel and magnetorquer axes as columns (3 rows), b_body is the magnetic field in "
             "body axes (tesla), and rw_max_torque (N m) and mtq_max_dipole (A m^2) are the "
             "limits. The result is zero for a zero tau_ref.");
  module.def("allocate_qp", &ctrl::allocate_qp, py::arg("tau_ref"), py::arg("a_rw"),
             py::arg("a_mtq"), py::arg("b_body"), py::arg("rw_max_torque"),
             py::arg("mtq_max_dipole"),
             "Return (u_rw, u_mtq): wheel torques (N m) and magnetorquer dipoles (A m^2) within "
             "their limits that minimize the squared error between the produced body torque and "
             "tau_ref (N m). a_rw and a_mtq hold the wheel and magnetorquer axes as columns (3 "
             "rows), b_body is the magnetic field in body axes (tesla), and rw_max_torque (N m) "
             "and mtq_max_dipole (A m^2) are the limits.");
}
