#include "attitude_batched_ukf.hpp"
#include "attitude_ekf.hpp"
#include "attitude_sequential_srukf.hpp"
#include "attitude_sequential_ukf.hpp"
#include "augmented_attitude_mekf.hpp"
#include "augmented_attitude_srukf.hpp"
#include "augmented_attitude_ukf.hpp"
#include "augmented_inputs_py.hpp"
#include "saturation_py.hpp"
#include "skipped_updates_py.hpp"
#include <cmath>
#include <optional>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using namespace omni::hardware::estimator;

namespace {
Eigen::Matrix<double, 6, 1> to_inertia_vec6(py::handle value) {
  auto arr = py::array_t < double, py::array::c_style | py::array::forcecast > ::ensure(value);
  if (!arr) {
    throw std::invalid_argument("inertia must be a 3x3 symmetric matrix or 6-vector");
  }
  if (arr.ndim() == 1 && arr.shape(0) == 6) {
    auto v = arr.unchecked<1>();
    Eigen::Matrix<double, 6, 1> out;
    for (int i = 0; i < 6; ++i) {
      if (!std::isfinite(v(i))) {
        throw std::invalid_argument("inertia 6-vector must be finite");
      }
      out[i] = v(i);
    }
    return out;
  }
  if (arr.ndim() == 2 && arr.shape(0) == 3 && arr.shape(1) == 3) {
    auto m = arr.unchecked<2>();
    Eigen::Matrix3d j;
    for (int i = 0; i < 3; ++i) {
      for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(m(i, k))) {
          throw std::invalid_argument("inertia matrix must be finite");
        }
        j(i, k) = m(i, k);
      }
    }
    if (!j.isApprox(j.transpose(), 1e-8)) {
      throw std::invalid_argument("inertia matrix must be finite and symmetric 3x3");
    }
    Eigen::Matrix<double, 6, 1> out;
    out << j(0, 0), j(1, 1), j(2, 2), j(0, 1), j(0, 2), j(1, 2);
    return out;
  }
  throw std::invalid_argument(
      "inertia must be a 3x3 symmetric matrix or 6-vector [Jxx, Jyy, Jzz, Jxy, Jxz, Jyz]");
}

template <int Size>
Eigen::Matrix<double, Size, 1> to_psd_fixed(py::handle value, const char *name) {
  auto arr = py::array_t < double, py::array::c_style | py::array::forcecast > ::ensure(value);
  if (!arr) {
    throw std::invalid_argument(std::string(name) + " must be a scalar, vector, or matrix");
  }
  if (arr.ndim() == 0) {
    const double v = *arr.data();
    if (!std::isfinite(v) || v < 0.0) {
      throw std::invalid_argument(std::string(name) + " must be finite and nonnegative");
    }
    return Eigen::Matrix<double, Size, 1>::Constant(v);
  }
  if (arr.ndim() == 1 && arr.shape(0) == Size) {
    auto v = arr.unchecked<1>();
    Eigen::Matrix<double, Size, 1> out;
    for (int i = 0; i < Size; ++i) {
      if (!std::isfinite(v(i)) || v(i) < 0.0) {
        throw std::invalid_argument(std::string(name) + " must be finite and nonnegative");
      }
      out[i] = v(i);
    }
    return out;
  }
  if (arr.ndim() == 2 && arr.shape(0) == Size && arr.shape(1) == Size) {
    auto m = arr.unchecked<2>();
    Eigen::Matrix<double, Size, Size> mat;
    for (int i = 0; i < Size; ++i) {
      for (int j = 0; j < Size; ++j) {
        if (!std::isfinite(m(i, j))) {
          throw std::invalid_argument(std::string(name) + " must be finite and symmetric");
        }
        mat(i, j) = m(i, j);
      }
    }
    if (!mat.isApprox(mat.transpose(), 1e-8)) {
      throw std::invalid_argument(std::string(name) + " must be finite and symmetric");
    }
    Eigen::Matrix<double, Size, 1> diag = mat.diagonal();
    if ((diag.array() < 0.0).any()) {
      throw std::invalid_argument(std::string(name) + " must be positive semidefinite");
    }
    return diag;
  }
  throw std::invalid_argument(std::string(name) + " has invalid shape");
}

void parse_bias_psd(py::handle value, bool &is_scalar, double &scalar_val,
                    Eigen::VectorXd &vec_val) {
  auto arr = py::array_t < double, py::array::c_style | py::array::forcecast > ::ensure(value);
  if (!arr) {
    throw std::invalid_argument("sensor_bias_psd must be a scalar, vector, or matrix");
  }
  if (arr.ndim() == 0) {
    is_scalar = true;
    scalar_val = *arr.data();
    vec_val.resize(0);
    return;
  }
  is_scalar = false;
  scalar_val = 0.0;
  if (arr.ndim() == 1) {
    auto v = arr.unchecked<1>();
    vec_val.resize(arr.shape(0));
    for (py::ssize_t i = 0; i < arr.shape(0); ++i) {
      vec_val[i] = v(i);
    }
    return;
  }
  if (arr.ndim() == 2 && arr.shape(0) == arr.shape(1)) {
    auto m = arr.unchecked<2>();
    const py::ssize_t n = arr.shape(0);
    Eigen::MatrixXd mat(n, n);
    for (py::ssize_t i = 0; i < n; ++i) {
      for (py::ssize_t j = 0; j < n; ++j) {
        if (!std::isfinite(m(i, j))) {
          throw std::invalid_argument("sensor_bias_psd must be finite and symmetric");
        }
        mat(i, j) = m(i, j);
      }
    }
    if (!mat.isApprox(mat.transpose(), 1e-8)) {
      throw std::invalid_argument("sensor_bias_psd must be finite and symmetric");
    }
    vec_val = mat.diagonal();
    return;
  }
  throw std::invalid_argument("sensor_bias_psd has invalid shape");
}
} // namespace

void bind_estimator_augmented_mekf(py::module_ &m) {
  py::class_<AugmentedAttitudeMEKF, AttitudeEstimator>(
      m, "AugmentedAttitudeMEKF",
      (std::string("Multiplicative extended Kalman filter with optional augmented states for "
                   "sensor biases, "
                   "inertia, residual magnetic dipole and external torque."
                   "\n\n") +
       saturation_help)
          .c_str())
      .def(
          py::init(
              [](Eigen::Vector4d q, Eigen::Vector3d w, Eigen::MatrixXd p, py::object a,
                 py::object sensor_bias_psd, std::optional<Eigen::VectorXd> initial_sensor_bias,
                 bool estimate_inertia, py::object initial_inertia, py::object inertia_psd,
                 bool estimate_residual_dipole,
                 std::optional<Eigen::Vector3d> initial_residual_dipole,
                 py::object residual_dipole_psd, bool estimate_external_torque,
                 std::optional<Eigen::Vector3d> initial_external_torque,
                 py::object external_torque_psd, std::optional<Eigen::Matrix3d> inertia,
                 py::object record_obj, const std::string &propagation,
                 std::vector<std::string> disturbance_torques,
                 std::optional<Eigen::VectorXd> control_noise, const std::string &saturation_policy,
                 std::optional<double> saturation_inflation) {
                std::set<std::string> record;
                if (!record_obj.is_none()) {
                  for (py::handle item : record_obj) {
                    record.insert(item.cast<std::string>());
                  }
                }
                Eigen::Matrix3d psd;
                if (py::isinstance<py::float_>(a) || py::isinstance<py::int_>(a)) {
                  psd = Eigen::Matrix3d::Identity() * a.cast<double>();
                } else {
                  psd = a.cast<Eigen::Matrix3d>();
                }

                bool bias_is_scalar = true;
                double bias_scalar = 0.0;
                Eigen::VectorXd bias_vec;
                parse_bias_psd(sensor_bias_psd, bias_is_scalar, bias_scalar, bias_vec);

                std::optional<Eigen::Matrix<double, 6, 1>> init_j;
                Eigen::Matrix<double, 6, 1> j_psd = Eigen::Matrix<double, 6, 1>::Zero();
                if (estimate_inertia) {
                  if (initial_inertia.is_none()) {
                    throw std::invalid_argument(
                        "initial_inertia is required when estimate_inertia=True");
                  }
                  init_j = to_inertia_vec6(initial_inertia);
                  j_psd = to_psd_fixed<6>(inertia_psd, "inertia_psd");
                }

                Eigen::Vector3d d_psd = Eigen::Vector3d::Zero();
                if (estimate_residual_dipole) {
                  d_psd = to_psd_fixed<3>(residual_dipole_psd, "residual_dipole_psd");
                }

                Eigen::Vector3d t_psd = Eigen::Vector3d::Zero();
                if (estimate_external_torque) {
                  t_psd = to_psd_fixed<3>(external_torque_psd, "external_torque_psd");
                }

                auto filter = AugmentedAttitudeMEKF(
                    q, w, p, psd, bias_is_scalar, bias_scalar, bias_vec, initial_sensor_bias,
                    estimate_inertia, init_j, j_psd, estimate_residual_dipole,
                    initial_residual_dipole, d_psd, estimate_external_torque,
                    initial_external_torque, t_psd, inertia, record, propagation,
                    std::move(disturbance_torques), std::move(control_noise));
                filter.saturation = SaturationSettings(saturation_policy, saturation_inflation);
                return filter;
              }),
          py::arg("quaternion"), py::arg("rate"), py::arg("covariance"),
          py::arg("acceleration_psd"), py::kw_only(), py::arg("sensor_bias_psd") = 0.0,
          py::arg("initial_sensor_bias") = std::nullopt, py::arg("estimate_inertia") = false,
          py::arg("initial_inertia") = py::none(), py::arg("inertia_psd") = 0.0,
          py::arg("estimate_residual_dipole") = false,
          py::arg("initial_residual_dipole") = std::nullopt, py::arg("residual_dipole_psd") = 0.0,
          py::arg("estimate_external_torque") = false,
          py::arg("initial_external_torque") = std::nullopt, py::arg("external_torque_psd") = 0.0,
          py::arg("inertia") = std::nullopt, py::arg("record") = py::tuple(),
          py::arg("propagation") = "dynamics",
          py::arg("disturbance_torques") = std::vector<std::string>{},
          py::arg("control_noise") = std::optional<Eigen::VectorXd>{},
          py::arg("saturation_policy") = "discard",
          py::arg("saturation_inflation") = std::optional<double>{},
          (std::string(
               "Create the filter. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) "
               "from GCRF to body axes, rate the body angular velocity in body axes (rad/s) and "
               "covariance the N x N error covariance: attitude error (rad^2), rate error "
               "((rad/s)^2), then the enabled blocks in the order sensor biases, inertia (Jxx, "
               "Jyy, "
               "Jzz, Jxy, Jxz, Jyz in kg m^2), residual dipole (A m^2, body axes) and external "
               "torque "
               "(N m, body axes). acceleration_psd is the white angular-acceleration spectral "
               "density "
               "in rad^2/s^3; each block has an estimate switch, an initial value and a "
               "random-walk "
               "spectral density in its squared unit per second. record names the diagnostic "
               "fields "
               "to record. propagation, inertia, disturbance_torques and control_noise set the "
               "process model as in AttitudeEstimator."
               "\n\n") +
           saturation_help)
              .c_str())
      .def_property_readonly("sensor_bias_psd",
                             [](const AugmentedAttitudeMEKF &self) -> py::object {
                               if (self.sensor_bias_psd_is_scalar) {
                                 return py::float_(self.sensor_bias_psd_scalar);
                               }
                               return py::cast(self.sensor_bias_psd_vec);
                             })
      .def_readonly("initial_sensor_bias", &AugmentedAttitudeMEKF::initial_sensor_bias)
      .def_readonly("estimate_inertia", &AugmentedAttitudeMEKF::estimate_inertia)
      .def_readonly("initial_inertia", &AugmentedAttitudeMEKF::initial_inertia)
      .def_readonly("inertia_psd", &AugmentedAttitudeMEKF::inertia_psd)
      .def_readonly("estimate_residual_dipole", &AugmentedAttitudeMEKF::estimate_residual_dipole)
      .def_readonly("initial_residual_dipole", &AugmentedAttitudeMEKF::initial_residual_dipole)
      .def_readonly("residual_dipole_psd", &AugmentedAttitudeMEKF::residual_dipole_psd)
      .def_readonly("estimate_external_torque", &AugmentedAttitudeMEKF::estimate_external_torque)
      .def_readonly("initial_external_torque", &AugmentedAttitudeMEKF::initial_external_torque)
      .def_readonly("external_torque_psd", &AugmentedAttitudeMEKF::external_torque_psd)
      .def_readonly("inertia", &AugmentedAttitudeMEKF::inertia)
      .def(
          "build_augmented_config",
          [](const AugmentedAttitudeMEKF &self, const std::vector<Sensor> &sensors,
             std::optional<Eigen::Matrix3d> satellite_inertia) {
            auto cfg = self.build_augmented_config(sensors, satellite_inertia);
            const auto packed = cfg.aug_meta.packed();
            Eigen::Matrix<Eigen::Index, 8, 1> meta;
            for (int i = 0; i < 8; ++i) {
              meta[i] = packed[static_cast<std::size_t>(i)];
            }
            return py::make_tuple(cfg.aug_state, cfg.aug_psd, meta, cfg.sensor_bias_map,
                                  cfg.nominal_inertia);
          },
          py::arg("sensors") = std::vector<Sensor>{}, py::arg("satellite_inertia") = std::nullopt,
          "Return (aug_state, aug_psd, aug_meta, sensor_bias_map, nominal_inertia) for the given "
          "sensor list. aug_state holds the initial augmented states and aug_psd their "
          "random-walk spectral densities, aug_meta the layout of the blocks and sensor_bias_map "
          "the first bias state and bias width of each sensor (-1 without bias states). "
          "nominal_inertia in kg m^2 is the inertia of the estimator if set, else "
          "satellite_inertia, else the identity.");

  m.def(
      "predict_augmented",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Eigen::VectorXd aug_state, Eigen::MatrixXd p,
         Eigen::Matrix3d acceleration_psd, Eigen::VectorXd aug_psd,
         AugmentedLayout::Packed aug_meta, Eigen::Matrix3d nominal_inertia,
         Eigen::Vector3d applied_torque, Eigen::Vector3d wheel_momentum,
         Eigen::Vector3d mag_field_i, double dt) {
        auto s = AugmentedAttitudeMEKF::predict_augmented(
            q, w, aug_state, p, acceleration_psd, aug_psd, aug_meta, nominal_inertia,
            applied_torque, wheel_momentum, mag_field_i, dt);
        return py::make_tuple(s.quaternion, s.rate, s.aug_state, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("aug_state"), py::arg("p"), py::arg("acceleration_psd"),
      py::arg("aug_psd"), py::arg("aug_meta"), py::arg("nominal_inertia"),
      py::arg("applied_torque"), py::arg("wheel_momentum"), py::arg("mag_field_i"), py::arg("dt"),
      "Propagate an augmented MEKF state over dt seconds and return (q, w, aug_state, p). q is "
      "the scalar-first quaternion from GCRF to body axes, w the body rate in body axes "
      "(rad/s), aug_state the augmented states with random-walk spectral densities aug_psd and "
      "layout aug_meta, and p the covariance of the attitude error, the rate error and "
      "aug_state. The rate follows the rigid-body equations with nominal_inertia (kg m^2), "
      "applied_torque (N m, body axes), wheel_momentum (N m s, body axes) and the inertial "
      "magnetic field mag_field_i (tesla) when inertia, residual dipole or external torque is "
      "estimated; otherwise it is held constant.");

  m.def(
      "correct_augmented",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Eigen::VectorXd aug_state, Eigen::MatrixXd p,
         Eigen::VectorXd residual, Eigen::MatrixXd h, Eigen::MatrixXd r_cov) {
        auto s = AugmentedAttitudeMEKF::correct_augmented(q, w, aug_state, p, residual, h, r_cov);
        return py::make_tuple(s.quaternion, s.rate, s.aug_state, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("aug_state"), py::arg("p"), py::arg("residual"),
      py::arg("h"), py::arg("r_cov"),
      "Apply one Kalman correction to an augmented MEKF state and return (q, w, aug_state, p). "
      "residual is the measurement residual, h its Jacobian with respect to the attitude error, "
      "the rate error and aug_state, and r_cov the measurement noise covariance. The update "
      "uses the Joseph form and resets the attitude error into q.");

  m.def(
      "omega_dot",
      [](const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state,
         const AugmentedLayout::Packed &aug_meta, const Eigen::Matrix3d &nominal_inertia,
         const Eigen::Vector3d &applied_torque, const Eigen::Vector3d &wheel_momentum,
         const Eigen::Vector3d &mag_field_i) {
        return omega_dot(q, w, aug_state, aug_meta, nominal_inertia, applied_torque, wheel_momentum,
                         mag_field_i);
      },
      "Body angular acceleration (rad/s^2) of the standalone augmented MEKF for the scalar-first "
      "quaternion q (GCRF to body), body rate w (rad/s), augmented state and held inputs.",
      py::arg("q"), py::arg("w"), py::arg("aug_state"), py::arg("aug_meta"),
      py::arg("nominal_inertia"), py::arg("applied_torque"), py::arg("wheel_momentum"),
      py::arg("mag_field_i"));
  m.def(
      "omega_dot_jacobian",
      [](const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state,
         const AugmentedLayout::Packed &aug_meta, const Eigen::Matrix3d &nominal_inertia,
         const Eigen::Vector3d &applied_torque, const Eigen::Vector3d &wheel_momentum,
         const Eigen::Vector3d &mag_field_i) {
        return omega_dot_jacobian(q, w, aug_state, aug_meta, nominal_inertia, applied_torque,
                                  wheel_momentum, mag_field_i);
      },
      "Derivative of omega_dot with respect to the attitude error, body rate and augmented "
      "parameters, 3 x (6 + n), in the left attitude error convention.",
      py::arg("q"), py::arg("w"), py::arg("aug_state"), py::arg("aug_meta"),
      py::arg("nominal_inertia"), py::arg("applied_torque"), py::arg("wheel_momentum"),
      py::arg("mag_field_i"));

  // The simulation's process model at the step start with the augmented
  // parameters `state`: (angular acceleration, its Jacobian
  // [d/d dtheta, d/d w, d/d state], 3 x (6 + n)).
  m.def(
      "process_rate",
      [](unsigned flags, const Eigen::Matrix3d &inertia, Eigen::MatrixXd wheel_axes,
         Eigen::VectorXd wheel_inertias, Eigen::MatrixXd mtq_axes, Eigen::MatrixXd normals,
         Eigen::MatrixXd arms, Eigen::VectorXd areas, Eigen::VectorXd drag_coefficients,
         Eigen::MatrixXd optical_coefficients, const Eigen::Vector3d &dipole, double mu,
         Eigen::VectorXd commands, Eigen::VectorXd momentum, const ProcessEnvironment &start,
         const ProcessEnvironment &end, const std::array<Eigen::Index, 8> &meta,
         const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &state) {
        const Eigen::VectorXd noise = Eigen::VectorXd::Zero(wheel_axes.rows() + mtq_axes.rows());
        const ProcessModel model(flags, inertia, std::move(wheel_axes), std::move(wheel_inertias),
                                 std::move(mtq_axes), noise, std::move(normals), std::move(arms),
                                 std::move(areas), std::move(drag_coefficients),
                                 std::move(optical_coefficients), dipole, mu);
        const ProcessInputs inputs{std::move(commands), std::move(momentum), start, end};
        AugmentedProcess augmented(model, inputs, meta);
        const Eigen::Vector3d rate = augmented.acceleration(q, w, state);
        Eigen::MatrixXd jacobian(3, 6 + state.size());
        jacobian.rightCols(state.size()) = augmented.parameter_jacobian(q, w, state);
        jacobian.leftCols<6>() =
            error_jacobians(q, w, augmented.model(), augmented.inputs()).first.bottomRows<3>();
        return py::make_tuple(rate, jacobian);
      },
      "Body angular acceleration (rad/s^2) and its derivative with respect to the augmented "
      "state for the augmented process model at the step start (test hook).",
      py::arg("flags"), py::arg("inertia"), py::arg("wheel_axes"), py::arg("wheel_inertias"),
      py::arg("mtq_axes"), py::arg("normals"), py::arg("arms"), py::arg("areas"),
      py::arg("drag_coefficients"), py::arg("optical_coefficients"), py::arg("dipole"),
      py::arg("mu"), py::arg("commands"), py::arg("momentum"), py::arg("start"), py::arg("end"),
      py::arg("meta"), py::arg("q"), py::arg("w"), py::arg("state"));

  // Test support for the exact RK4 transition (issue #882, part 4). `kind`:
  // "propagate" -> (q+, w+) of propagate() with the parameters `state`
  // substituted and `steps` substeps (0: from w); "transition" -> (q+, w+,
  // Phi, Gamma, parameter columns) of error_transition; "ekf_transition" ->
  // (q+, w+, F, Gamma) of AttitudeEKF::dynamics_transition; "predict_mekf",
  // "predict_ekf", "predict_augmented" -> (q+, w+, P+) of the filters'
  // dynamics predictions with covariance p; "predict_ukf", "predict_srukf",
  // "predict_batched_ukf", "predict_augmented_ukf", "predict_augmented_srukf"
  // -> the same of the unscented filters (default alpha, beta, kappa).
  m.def(
      "process_jacobians",
      [](const std::string &kind, unsigned flags, const Eigen::Matrix3d &inertia,
         Eigen::MatrixXd wheel_axes, Eigen::VectorXd wheel_inertias, Eigen::MatrixXd mtq_axes,
         Eigen::MatrixXd normals, Eigen::MatrixXd arms, Eigen::VectorXd areas,
         Eigen::VectorXd drag_coefficients, Eigen::MatrixXd optical_coefficients,
         const Eigen::Vector3d &dipole, double mu, Eigen::VectorXd commands,
         Eigen::VectorXd momentum, const ProcessEnvironment &start, const ProcessEnvironment &end,
         const std::array<Eigen::Index, 8> &meta, const Eigen::Vector4d &q,
         const Eigen::Vector3d &w, const Eigen::VectorXd &state, double dt, int steps,
         std::optional<Eigen::VectorXd> control_noise, std::optional<Eigen::MatrixXd> p,
         std::optional<Eigen::Matrix3d> acceleration_psd,
         std::optional<Eigen::VectorXd> aug_psd) -> py::tuple {
        const Eigen::VectorXd noise =
            control_noise.value_or(Eigen::VectorXd::Zero(wheel_axes.rows() + mtq_axes.rows()));
        const ProcessModel model(flags, inertia, std::move(wheel_axes), std::move(wheel_inertias),
                                 std::move(mtq_axes), noise, std::move(normals), std::move(arms),
                                 std::move(areas), std::move(drag_coefficients),
                                 std::move(optical_coefficients), dipole, mu);
        const ProcessInputs inputs{std::move(commands), std::move(momentum), start, end};
        AugmentedProcess augmented(model, inputs, meta);
        // Substitute the parameters.
        augmented.acceleration(q, w, state);
        const ProcessModel &local = augmented.model();
        const ProcessInputs &interval = augmented.inputs();
        const Eigen::Matrix3d psd = acceleration_psd.value_or(Eigen::Matrix3d::Zero());
        if (kind == "propagate") {
          const auto [q_next, w_next] = propagate(q, w, local, interval, dt, steps);
          return py::make_tuple(q_next, w_next);
        }
        if (kind == "transition") {
          const ErrorTransition t = error_transition(q, w, local, interval, dt, meta, state.size());
          return py::make_tuple(t.quaternion, t.rate, t.phi, t.gamma, t.parameters);
        }
        if (kind == "ekf_transition") {
          const EKFTransition t = AttitudeEKF::dynamics_transition(q, w, local, interval, dt);
          return py::make_tuple(t.quaternion, t.rate, t.f, t.gamma);
        }
        if (!p) {
          throw std::invalid_argument("the predictions need a covariance p");
        }
        if (kind == "predict_mekf") {
          const State s = AttitudeMEKF::predict_dynamics({q, w, *p}, psd, dt, local, interval);
          return py::make_tuple(s.quaternion, s.rate, s.covariance);
        }
        if (kind == "predict_ekf") {
          const State s = AttitudeEKF::predict_dynamics({q, w, *p}, psd, dt, local, interval);
          return py::make_tuple(s.quaternion, s.rate, s.covariance);
        }
        if (kind == "predict_augmented") {
          const auto linear = augmented.linearise(
              q, w, state, psd, aug_psd.value_or(Eigen::VectorXd::Zero(state.size())), dt);
          const Eigen::MatrixXd next =
              linear.transition * *p * linear.transition.transpose() + linear.noise;
          return py::make_tuple(linear.quaternion, linear.rate, 0.5 * (next + next.transpose()));
        }
        const State prior{q, w, *p};
        if (kind == "predict_ukf") {
          const State s = AttitudeSequentialUKF::predict_dynamics(prior, psd, dt, local, interval);
          return py::make_tuple(s.quaternion, s.rate, s.covariance);
        }
        if (kind == "predict_srukf") {
          const State s =
              AttitudeSequentialSRUKF::predict_dynamics(prior, psd, dt, local, interval);
          return py::make_tuple(s.quaternion, s.rate, s.covariance);
        }
        if (kind == "predict_batched_ukf") {
          const State s = AttitudeBatchedUKF::predict_dynamics(prior, psd, dt, local, interval);
          return py::make_tuple(s.quaternion, s.rate, s.covariance);
        }
        const Eigen::VectorXd walk = aug_psd.value_or(Eigen::VectorXd::Zero(state.size()));
        const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
        if (kind == "predict_augmented_ukf") {
          const AugmentedState s = AugmentedAttitudeUKF::predict_augmented_ukf(
              q, w, state, *p, psd, walk, meta, inertia, zero, zero, zero, dt, 1.0, 2.0,
              std::nullopt, &augmented);
          return py::make_tuple(s.quaternion, s.rate, s.covariance);
        }
        if (kind == "predict_augmented_srukf") {
          const AugmentedState s = AugmentedAttitudeSRUKF::predict_augmented_srukf(
              q, w, state, *p, psd, walk, meta, inertia, zero, zero, zero, dt, 1.0, 2.0,
              std::nullopt, &augmented);
          return py::make_tuple(s.quaternion, s.rate, s.covariance);
        }
        throw std::invalid_argument("unknown kind");
      },
      "Test hook: the analytic process Jacobians, transition and noise of the named prediction "
      "kind for one step of dt seconds, for comparison with finite differences.",
      py::arg("kind"), py::arg("flags"), py::arg("inertia"), py::arg("wheel_axes"),
      py::arg("wheel_inertias"), py::arg("mtq_axes"), py::arg("normals"), py::arg("arms"),
      py::arg("areas"), py::arg("drag_coefficients"), py::arg("optical_coefficients"),
      py::arg("dipole"), py::arg("mu"), py::arg("commands"), py::arg("momentum"), py::arg("start"),
      py::arg("end"), py::arg("meta"), py::arg("q"), py::arg("w"), py::arg("state"), py::arg("dt"),
      py::arg("steps") = 0, py::arg("control_noise") = std::nullopt, py::arg("p") = std::nullopt,
      py::arg("acceleration_psd") = std::nullopt, py::arg("aug_psd") = std::nullopt);

  m.def(
      "standalone_transition",
      [](const Eigen::Vector4d &q, const Eigen::Vector3d &w, const Eigen::VectorXd &aug_state,
         const std::array<Eigen::Index, 8> &aug_meta, const Eigen::Matrix3d &nominal_inertia,
         const Eigen::Vector3d &applied_torque, const Eigen::Vector3d &wheel_momentum,
         const Eigen::Vector3d &mag_field_i, double dt) {
        const StandaloneTransition t =
            rk4_transition_state(q, w, aug_state, aug_meta, nominal_inertia, applied_torque,
                                 wheel_momentum, mag_field_i, dt);
        return py::make_tuple(t.quaternion, t.rate, t.phi);
      },
      "Exact RK4 transition of the standalone augmented MEKF prediction over dt seconds: the "
      "propagated mean and the derivative of the propagated state with respect to the prior one.",
      py::arg("q"), py::arg("w"), py::arg("aug_state"), py::arg("aug_meta"),
      py::arg("nominal_inertia"), py::arg("applied_torque"), py::arg("wheel_momentum"),
      py::arg("mag_field_i"), py::arg("dt"));

  m.def(
      "step_augmented",
      [](Eigen::Vector4d q, Eigen::Vector3d w, Eigen::VectorXd aug_state, Eigen::MatrixXd p,
         Eigen::Matrix3d acceleration_psd, Eigen::VectorXd aug_psd,
         AugmentedLayout::Packed aug_meta,
         Eigen::Matrix<Eigen::Index, Eigen::Dynamic, Eigen::Dynamic> sensor_bias_map,
         Eigen::Matrix3d nominal_inertia, Eigen::Vector3d applied_torque,
         Eigen::Vector3d wheel_momentum, double dt, Eigen::VectorXd readings,
         std::vector<Sensor> sensors, std::optional<Eigen::Vector3d> mag_field_i) {
        check_bias_map(sensor_bias_map, sensors, AugmentedLayout(aug_meta).n_bias);
        const CountedSensors counted(std::move(sensors));
        auto s = AugmentedAttitudeMEKF::step_augmented(
            q, w, aug_state, p, acceleration_psd, aug_psd, aug_meta, sensor_bias_map,
            nominal_inertia, applied_torque, wheel_momentum, dt, readings, counted.sensors(),
            mag_field_i.has_value() ? &(*mag_field_i) : nullptr);
        counted.warn();
        return py::make_tuple(s.quaternion, s.rate, s.aug_state, s.covariance);
      },
      py::arg("q"), py::arg("w"), py::arg("aug_state"), py::arg("p"), py::arg("acceleration_psd"),
      py::arg("aug_psd"), py::arg("aug_meta"), py::arg("sensor_bias_map"),
      py::arg("nominal_inertia"), py::arg("applied_torque"), py::arg("wheel_momentum"),
      py::arg("dt"), py::arg("readings"), py::arg("sensors"), py::arg("mag_field_i") = std::nullopt,
      "Predict an augmented MEKF state over dt seconds as predict_augmented, then apply each "
      "valid reading in sensor order, and return (q, w, aug_state, p). sensor_bias_map gives "
      "the first bias state and bias width of each sensor, readings is the flat reading vector "
      "and sensors the list of Sensor entries. mag_field_i is the inertial magnetic field in "
      "tesla; None uses the reference of the first magnetometer.");

  m.def("sample_augmented_mekf", counted_sample(&AugmentedAttitudeMEKF::sample_augmented_mekf),
        py::arg("estimator"), py::arg("times"), py::arg("truth"), py::arg("readings"),
        py::arg("sensors"), py::arg("interval"), py::arg("fields"),
        py::arg("satellite_inertia") = std::nullopt, py::arg("applied_torques") = Eigen::MatrixXd(),
        py::arg("wheel_momenta") = Eigen::MatrixXd(), py::arg("mag_fields_i") = Eigen::MatrixXd(),
        "Run the augmented MEKF over a recorded trajectory and return a dict of the requested "
        "diagnostic fields with one row per time. times are elapsed seconds in nondecreasing "
        "order, truth rows start with the true quaternion and body rate, readings rows hold the "
        "flat sensor readings and sensors is the list of Sensor entries; the filter updates at "
        "rows whose time is a multiple of interval (s). satellite_inertia is the nominal inertia "
        "in kg m^2 when the estimator has none. applied_torques (N m, body axes), wheel_momenta "
        "(N m s, body axes) and mag_fields_i (tesla, inertial) hold one row per time; without "
        "them the torque and momentum are zero and the field is the reference of the first "
        "magnetometer.");
}
