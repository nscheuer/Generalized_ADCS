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
      module, "Feedforward")
      .def_property_readonly("kind", &ctrl::Feedforward::kind)
      .def("to_params", &ctrl::Feedforward::to_params);

  py::class_<ctrl::Passthrough, ctrl::Feedforward,
             std::shared_ptr<ctrl::Passthrough>>(module, "Passthrough")
      .def(py::init<>());

  py::class_<ctrl::Feedback, std::shared_ptr<ctrl::Feedback>>(module,
                                                              "Feedback")
      .def_property_readonly("kind", &ctrl::Feedback::kind)
      .def("to_matrices", &ctrl::Feedback::to_matrices);

  py::class_<ctrl::MRPFeedbackLinearized, ctrl::Feedback,
             std::shared_ptr<ctrl::MRPFeedbackLinearized>>(
      module, "MRPFeedbackLinearized")
      .def(py::init([](const py::handle &kp, const py::handle &kd) {
             auto kp_mat = parse_gain_matrix(kp, "kp");
             auto kd_mat = parse_gain_matrix(kd, "kd");
             return std::make_shared<ctrl::MRPFeedbackLinearized>(kp_mat,
                                                                  kd_mat);
           }),
           py::arg("kp"), py::arg("kd"))
      .def_property_readonly("kp", &ctrl::MRPFeedbackLinearized::kp)
      .def_property_readonly("kd", &ctrl::MRPFeedbackLinearized::kd);

  py::class_<ctrl::QuaternionPD, ctrl::Feedback,
             std::shared_ptr<ctrl::QuaternionPD>>(module, "QuaternionPD")
      .def(py::init([](const py::handle &kp, const py::handle &kd) {
             auto kp_mat = parse_gain_matrix(kp, "kp");
             auto kd_mat = parse_gain_matrix(kd, "kd");
             return std::make_shared<ctrl::QuaternionPD>(kp_mat, kd_mat);
           }),
           py::arg("kp"), py::arg("kd"))
      .def_property_readonly("kp", &ctrl::QuaternionPD::kp)
      .def_property_readonly("kd", &ctrl::QuaternionPD::kd);

  py::class_<ctrl::Desaturation, std::shared_ptr<ctrl::Desaturation>>(
      module, "Desaturation")
      .def_property_readonly("kind", &ctrl::Desaturation::kind)
      .def("to_params", &ctrl::Desaturation::to_params)
      .def("target_vector", &ctrl::Desaturation::target_vector,
           py::arg("n_wheels"));

  py::class_<ctrl::NoDesaturation, ctrl::Desaturation,
             std::shared_ptr<ctrl::NoDesaturation>>(module, "NoDesaturation")
      .def(py::init<>());

  py::class_<ctrl::HoganSchaubManagement, ctrl::Desaturation,
             std::shared_ptr<ctrl::HoganSchaubManagement>>(
      module, "HoganSchaubManagement")
      .def(py::init([](double gain, const py::object &target_momentum,
                       double mtq_gain) {
             return make_hogan_schaub(gain, target_momentum, mtq_gain);
           }),
           py::arg("gain"), py::arg("target_momentum") = 0.0,
           py::arg("mtq_gain") = 0.0)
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

  py::class_<ctrl::Allocator, std::shared_ptr<ctrl::Allocator>>(module,
                                                                "Allocator")
      .def_property_readonly("kind", &ctrl::Allocator::kind);

  py::class_<ctrl::L2Allocator, ctrl::Allocator,
             std::shared_ptr<ctrl::L2Allocator>>(module, "L2Allocator")
      .def(py::init<>());

  py::class_<ctrl::LInfinityAllocator, ctrl::Allocator,
             std::shared_ptr<ctrl::LInfinityAllocator>>(module,
                                                        "LInfinityAllocator")
      .def(py::init<>());

  py::class_<ctrl::LPAllocator, ctrl::Allocator,
             std::shared_ptr<ctrl::LPAllocator>>(module, "LPAllocator")
      .def(py::init<>());

  py::class_<ctrl::QPAllocator, ctrl::Allocator,
             std::shared_ptr<ctrl::QPAllocator>>(module, "QPAllocator")
      .def(py::init<>());

  py::class_<ctrl::Controller, std::shared_ptr<ctrl::Controller>>(module,
                                                                  "Controller")
      .def_property_readonly("kind", &ctrl::Controller::kind)
      .def(
          "validate_sensors",
          [](const ctrl::Controller &self, const py::handle &sensors) {
            self.validate_sensors(extract_sensor_types(sensors));
          },
          py::arg("sensors"))
      .def("to_params", &ctrl::Controller::to_params);

  py::class_<ctrl::NoController, ctrl::Controller,
             std::shared_ptr<ctrl::NoController>>(module, "NoController")
      .def(py::init<>());

  py::class_<ctrl::BDot, ctrl::Controller, std::shared_ptr<ctrl::BDot>>(module,
                                                                        "BDot")
      .def(py::init<double>(), py::arg("gain"))
      .def_property_readonly("gain", &ctrl::BDot::gain);

  py::class_<ctrl::BCross, ctrl::Controller, std::shared_ptr<ctrl::BCross>>(
      module, "BCross")
      .def(py::init<double>(), py::arg("gain"))
      .def_property_readonly("gain", &ctrl::BCross::gain);

  py::class_<ctrl::Lovera, ctrl::Controller, std::shared_ptr<ctrl::Lovera>>(module, "Lovera")
      .def(py::init([](const py::handle &kp, const py::handle &kd, double epsilon,
                       bool gyro_compensation) {
             auto kp_mat = parse_gain_matrix(kp, "kp");
             auto kd_mat = parse_gain_matrix(kd, "kd");
             return std::make_shared<ctrl::Lovera>(kp_mat, kd_mat, epsilon, gyro_compensation);
           }),
           py::arg("kp"), py::arg("kd"), py::arg("epsilon") = 1.0,
           py::arg("gyro_compensation").noconvert() = false)
      .def_property_readonly("gyro_compensation", &ctrl::Lovera::gyro_compensation)
      .def_property_readonly("kp", &ctrl::Lovera::kp)
      .def_property_readonly("kd", &ctrl::Lovera::kd)
      .def_property_readonly("epsilon", &ctrl::Lovera::epsilon);

  py::class_<ctrl::Wisniewski, ctrl::Controller, std::shared_ptr<ctrl::Wisniewski>>(module,
                                                                                    "Wisniewski")
      .def(py::init(
               [](const py::handle &lambda_s, const py::handle &lambda_q, bool gyro_compensation) {
                 auto s_mat = parse_gain_matrix(lambda_s, "lambda_s");
                 auto q_mat = parse_gain_matrix(lambda_q, "lambda_q");
                 return std::make_shared<ctrl::Wisniewski>(s_mat, q_mat, gyro_compensation);
               }),
           py::arg("lambda_s"), py::arg("lambda_q"),
           py::arg("gyro_compensation").noconvert() = false)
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
          }))
      .def_property_readonly("gyro_compensation", &ctrl::Wisniewski::gyro_compensation)
      .def_property_readonly("lambda_s", &ctrl::Wisniewski::lambda_s)
      .def_property_readonly("lambda_q", &ctrl::Wisniewski::lambda_q);

  py::class_<ctrl::WisniewskiPD, ctrl::Controller, std::shared_ptr<ctrl::WisniewskiPD>>(
      module, "WisniewskiPD")
      .def(py::init([](const py::handle &kp, const py::handle &kd, bool gyro_compensation) {
             auto kp_mat = parse_gain_matrix(kp, "kp");
             auto kd_mat = parse_gain_matrix(kd, "kd");
             return std::make_shared<ctrl::WisniewskiPD>(kp_mat, kd_mat, gyro_compensation);
           }),
           py::arg("kp"), py::arg("kd"), py::arg("gyro_compensation").noconvert() = false)
      .def_property_readonly("gyro_compensation", &ctrl::WisniewskiPD::gyro_compensation)
      .def_property_readonly("kp", &ctrl::WisniewskiPD::kp)
      .def_property_readonly("kd", &ctrl::WisniewskiPD::kd);

  py::class_<ctrl::MagSpin, ctrl::Controller, std::shared_ptr<ctrl::MagSpin>>(
      module, "MagSpin")
      .def(py::init([](const Eigen::Vector3d &axis, double target_momentum,
                       double tol_ss, double tol_p, double k,
                       std::optional<double> max_dipole) {
             return std::make_shared<ctrl::MagSpin>(
                 axis, target_momentum, tol_ss, tol_p, k, max_dipole);
           }),
           py::arg("axis") = Eigen::Vector3d(0.0, 0.0, 1.0),
           py::arg("target_momentum") = 7e-4, py::arg("tol_ss") = 0.26,
           py::arg("tol_p") = 0.15, py::arg("k") = 1e5,
           py::arg("max_dipole") = std::nullopt)
      .def_property_readonly("axis", &ctrl::MagSpin::axis)
      .def_property_readonly("target_momentum",
                             &ctrl::MagSpin::target_momentum)
      .def_property_readonly("tol_ss", &ctrl::MagSpin::tol_ss)
      .def_property_readonly("tol_p", &ctrl::MagSpin::tol_p)
      .def_property_readonly("k", &ctrl::MagSpin::k)
      .def_property_readonly("max_dipole", &ctrl::MagSpin::max_dipole);

  py::class_<ctrl::AttitudeController, ctrl::Controller,
             std::shared_ptr<ctrl::AttitudeController>>(module,
                                                        "AttitudeController")
      .def(py::init([](std::shared_ptr<ctrl::Feedback> feedback,
                       std::shared_ptr<ctrl::Feedforward> feedforward,
                       std::shared_ptr<ctrl::Allocator> allocator,
                       std::shared_ptr<ctrl::Desaturation> desaturation) {
             return std::make_shared<ctrl::AttitudeController>(
                 std::move(feedback), std::move(feedforward),
                 std::move(allocator), std::move(desaturation));
           }),
           py::arg("feedback"), py::arg("feedforward") = nullptr,
           py::arg("allocator") = nullptr, py::arg("desaturation") = nullptr)
      .def_property_readonly("feedback", &ctrl::AttitudeController::feedback)
      .def_property_readonly("feedforward",
                             &ctrl::AttitudeController::feedforward)
      .def_property_readonly("allocator", &ctrl::AttitudeController::allocator)
      .def_property_readonly("desaturation",
                             &ctrl::AttitudeController::desaturation);

  module.def("passthrough_step", &ctrl::passthrough_step, py::arg("q_goal"),
             py::arg("w_goal"), py::arg("q_current"));
  module.def("mrp_feedback_linearized_step",
             &ctrl::mrp_feedback_linearized_step, py::arg("q"),
             py::arg("omega"), py::arg("q_d"), py::arg("omega_d"),
             py::arg("omega_d_dot"), py::arg("ff_torque"),
             py::arg("wheel_momenta"), py::arg("total_inertia"),
             py::arg("bus_inertia"), py::arg("wheel_axes"), py::arg("kp"),
             py::arg("kd"));
  module.def("quaternion_pd_step", &ctrl::quaternion_pd_step, py::arg("q"),
             py::arg("omega"), py::arg("q_d"), py::arg("omega_d"),
             py::arg("ff_torque"), py::arg("wheel_momenta"),
             py::arg("total_inertia"), py::arg("wheel_axes"), py::arg("kp"),
             py::arg("kd"));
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
      py::arg("wheel_momenta"), py::arg("gain"), py::arg("target_momentum"));
  module.def("allocate_l2", &ctrl::allocate_l2, py::arg("tau_c"),
             py::arg("a_pinv"), py::arg("null_proj"), py::arg("u_0"),
             py::arg("max_torque"));
  module.def("allocate_linfinity", &ctrl::allocate_linfinity, py::arg("tau_c"),
             py::arg("a_pinv"), py::arg("null_basis"), py::arg("null_proj"),
             py::arg("u_0"), py::arg("max_torque"));
  module.def("allocate_lp", &ctrl::allocate_lp, py::arg("tau_ref"),
             py::arg("a_rw"), py::arg("a_mtq"), py::arg("b_body"),
             py::arg("rw_max_torque"), py::arg("mtq_max_dipole"));
  module.def("allocate_qp", &ctrl::allocate_qp, py::arg("tau_ref"),
             py::arg("a_rw"), py::arg("a_mtq"), py::arg("b_body"),
             py::arg("rw_max_torque"), py::arg("mtq_max_dipole"));
}
