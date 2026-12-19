#include "goals.hpp"

#include "../runtime_codes.hpp"
#include "environment/native_models.hpp"
#include "hardware/renamed_alt_py.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace py = pybind11;
namespace goals = omni::hardware::goals;

namespace {

Eigen::VectorXd to_state_vector(const py::handle &state) {
  auto arr =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          state);
  if (!arr || arr.ndim() != 1) {
    throw std::invalid_argument(
        "goal state must have a finite 13-element spacecraft-state prefix");
  }
  return Eigen::Map<const Eigen::VectorXd>(arr.data(), arr.size());
}

Eigen::Vector4d to_vec4(const py::handle &value, const char *err_msg) {
  auto arr =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          value);
  if (!arr || arr.ndim() != 1 || arr.shape(0) != 4) {
    throw std::invalid_argument(err_msg);
  }
  return Eigen::Map<const Eigen::Vector4d>(arr.data());
}

Eigen::Vector3d to_vec3(const py::handle &value, const char *err_msg) {
  auto arr =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          value);
  if (!arr || arr.ndim() != 1 || arr.shape(0) != 3) {
    throw std::invalid_argument(err_msg);
  }
  return Eigen::Map<const Eigen::Vector3d>(arr.data());
}

Eigen::Matrix<double, 2, 3> to_mat2x3(const py::handle &value,
                                      const char *err_msg) {
  auto arr =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          value);
  if (!arr || arr.ndim() != 2 || arr.shape(0) != 2 || arr.shape(1) != 3) {
    throw std::invalid_argument(err_msg);
  }
  Eigen::Matrix<double, 2, 3> mat;
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 3; ++c) {
      mat(r, c) = arr.at(r, c);
    }
  }
  return mat;
}

bool to_constrain_roll(const py::handle &value) {
  if (!PyBool_Check(value.ptr())) {
    throw py::type_error("constrain_roll must be a bool");
  }
  return value.ptr() == Py_True;
}

double fmc_number(const py::handle &value) {
  if (PyBool_Check(value.ptr()) ||
      py::isinstance(value, py::module_::import("numpy").attr("bool_"))) {
    throw std::invalid_argument("FMC parameters cannot be booleans");
  }
  const double result = PyFloat_AsDouble(value.ptr());
  if (PyErr_Occurred()) {
    throw py::error_already_set();
  }
  return result;
}

goals::GoalRuntime to_runtime(const py::handle &runtime) {
  goals::GoalRuntime rt;
  if (!runtime.is_none()) {
    rt.mu = runtime.attr("mu").cast<double>();
  }
  return rt;
}

// Shared field models for standalone magnetic-field goal references, built
// once per process from the runtime's magnetic_kind (1 IGRF14, 2 CHAOS8,
// 3 WMM).
std::shared_ptr<const omni::environment::MagneticFieldModel>
shared_field_model(int kind, bool include_static) {
  static std::mutex lock;
  static std::shared_ptr<const omni::environment::MagneticFieldModel> igrf;
  static std::shared_ptr<const omni::environment::MagneticFieldModel> chaos[2];
  static std::shared_ptr<const omni::environment::MagneticFieldModel> wmm;
  const std::lock_guard<std::mutex> guard(lock);
  if (kind == omni::hardware::MAGNETIC_IGRF14) {
    if (!igrf) {
      igrf = std::make_shared<omni::environment::IGRF14>();
    }
    return igrf;
  }
  if (kind == omni::hardware::MAGNETIC_CHAOS8) {
    auto &model = chaos[include_static ? 1 : 0];
    if (!model) {
      model = std::make_shared<omni::environment::CHAOS8>(include_static);
    }
    return model;
  }
  if (kind == omni::hardware::MAGNETIC_WMM) {
    if (!wmm) {
      wmm = std::make_shared<omni::environment::WMM>();
    }
    return wmm;
  }
  return nullptr;
}

void attach_field_model(const goals::Goal &goal, const py::handle &runtime,
                        goals::GoalRuntime &rt) {
  if (dynamic_cast<const goals::MagneticFieldGoal *>(&goal) == nullptr ||
      runtime.is_none() || !py::hasattr(runtime, "magnetic_kind")) {
    return;
  }
  const int kind = runtime.attr("magnetic_kind").cast<int>();
  const bool include_static =
      py::hasattr(runtime, "magnetic_include_static") &&
      runtime.attr("magnetic_include_static").cast<bool>();
  rt.magnetic = shared_field_model(kind, include_static);
}

py::tuple call_reference(const goals::Goal &goal, const py::handle &state,
                         double epoch_jd, const py::handle &runtime) {
  const Eigen::VectorXd state_vec = to_state_vector(state);
  goals::GoalRuntime rt = to_runtime(runtime);
  attach_field_model(goal, runtime, rt);
  const goals::GoalReference ref = goal.reference(state_vec, epoch_jd, rt);

  py::object q_obj = py::none();
  if (ref.first.has_value()) {
    q_obj = py::array_t<double>(4, ref.first->data());
  }
  py::object w_obj = py::none();
  if (ref.second.has_value()) {
    w_obj = py::array_t<double>(3, ref.second->data());
  }
  return py::make_tuple(std::move(q_obj), std::move(w_obj));
}

template <typename Vec> py::array_t<double> to_numpy(const Vec &v) {
  return py::array_t<double>(v.size(), v.data());
}

} // namespace

void bind_goals(py::module_ &module) {
  py::class_<goals::Goal, std::shared_ptr<goals::Goal>>(
      module, "Goal",
      "Base class of the attitude goals. A goal turns the spacecraft state and the time into a "
      "reference attitude and a reference body rate.")
      .def(
          "reference",
          [](const goals::Goal &self, py::object state, double epoch_jd,
             py::object runtime) {
            return call_reference(self, state, epoch_jd, runtime);
          },
          py::arg("state"), py::arg("epoch_jd"), py::arg("runtime") = py::none(),
          "Return (q_ref, w_ref) for a spacecraft state and time. state starts with the attitude "
          "quaternion (scalar-first, GCRF to body axes), the body angular velocity (rad/s), the "
          "GCRF position (m) and the GCRF velocity (m/s). epoch_jd is the Julian date (UTC). "
          "runtime, when given, supplies mu, the gravitational parameter in m^3/s^2; the "
          "magnetic-field goals also read magnetic_kind from it (1 IGRF14, 2 CHAOS8, 3 WMM). "
          "q_ref is the scalar-first reference quaternion from GCRF to body axes and w_ref the "
          "reference body rate in body axes (rad/s); a part that the goal does not set is None.")
      .def(
          "__call__",
          [](const goals::Goal &self, py::object state, double epoch_jd,
             py::object runtime) {
            return call_reference(self, state, epoch_jd, runtime);
          },
          py::arg("state"), py::arg("epoch_jd"),
          py::arg("runtime") = py::none());

  py::class_<goals::NoGoal, goals::Goal, std::shared_ptr<goals::NoGoal>>(
      module, "NoGoal", "Goal that sets no reference attitude and no reference rate.")
      .def(py::init<>(), "Create the goal. It takes no arguments.");

  py::class_<goals::QuaternionGoal, goals::Goal, std::shared_ptr<goals::QuaternionGoal>>(
      module, "QuaternionGoal",
      "Goal that holds a fixed attitude quaternion with an optional body rate.")
      .def(py::init([](py::object quaternion, py::object rate) {
             const Eigen::Vector4d q = to_vec4(
                 quaternion, "quaternion must be a finite 4-element vector");
             std::optional<Eigen::Vector3d> r;
             if (!rate.is_none()) {
               r = to_vec3(rate, "rate must be a finite 3-element vector");
             }
             return goals::QuaternionGoal(q, r);
           }),
           py::arg("quaternion"), py::arg("rate") = py::none(),
           "Create the goal. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) from "
           "GCRF to body axes; it is normalized. rate is the reference body rate in body axes "
           "(rad/s, default zero).")
      .def_property_readonly(
          "quaternion",
          [](const goals::QuaternionGoal &self) {
            return to_numpy(self.quaternion());
          })
      .def_property_readonly("rate", [](const goals::QuaternionGoal &self) {
        return to_numpy(self.rate());
      });

  py::class_<goals::AngularRateGoal, goals::Goal, std::shared_ptr<goals::AngularRateGoal>>(
      module, "AngularRateGoal",
      "Goal that tracks a constant body rate and sets no reference attitude.")
      .def(py::init([](py::object rate) {
             return goals::AngularRateGoal(
                 to_vec3(rate, "rate must be a finite 3-element vector"));
           }),
           py::arg("rate"),
           "Create the goal. rate is the reference body angular velocity in body axes (rad/s).")
      .def_property_readonly("rate", [](const goals::AngularRateGoal &self) {
        return to_numpy(self.rate());
      });

  py::class_<goals::VectorGoal, goals::Goal, std::shared_ptr<goals::VectorGoal>>(
      module, "VectorGoal", "Goal that points a body axis along a fixed inertial direction.")
      .def(py::init([](py::object inertial_vector, py::object body_axis, py::object inertial_roll,
                       py::object body_roll, bool constrain_roll) {
             std::optional<goals::Vector3> ir = std::nullopt;
             if (!inertial_roll.is_none()) {
               ir = to_vec3(inertial_roll,
                            "inertial_roll must be a finite 3-element vector");
             }
             std::optional<goals::Vector3> br = std::nullopt;
             if (!body_roll.is_none()) {
               br = to_vec3(body_roll,
                            "body_roll must be a finite 3-element vector");
             }
             return goals::VectorGoal(
                 to_vec3(inertial_vector,
                         "inertial_vector must be a finite 3-element vector"),
                 to_vec3(body_axis,
                         "body_axis must be a finite 3-element vector"),
                 ir, br, constrain_roll);
           }),
           py::arg("inertial_vector"),
           py::arg("body_axis") = py::make_tuple(0.0, 0.0, 1.0), py::kw_only(),
           py::arg("inertial_roll") = py::none(),
           py::arg("body_roll") = py::none(),
           py::arg("constrain_roll") = false,
           "Create the goal. inertial_vector is the target direction in GCRF and body_axis the "
           "body axis to align with it (default +Z); both are normalized. With constrain_roll "
           "false (default) the shortest rotation from the current attitude is used and roll is "
           "free. With constrain_roll true, inertial_roll and body_roll (default +X in each "
           "frame) fix the roll.")
      .def_property_readonly("inertial_vector",
                             [](const goals::VectorGoal &self) {
                               return to_numpy(self.inertial_vector());
                             })
      .def_property_readonly("body_axis",
                             [](const goals::VectorGoal &self) {
                               return to_numpy(self.body_axis());
                             })
      .def_property_readonly(
          "inertial_roll",
          [](const goals::VectorGoal &self) -> py::object {
            if (!self.inertial_roll().has_value()) {
              return py::none();
            }
            return to_numpy(*self.inertial_roll());
          })
      .def_property_readonly(
          "body_roll",
          [](const goals::VectorGoal &self) -> py::object {
            if (!self.body_roll().has_value()) {
              return py::none();
            }
            return to_numpy(*self.body_roll());
          })
      .def_property_readonly("constrain_roll",
                             &goals::VectorGoal::constrain_roll);

  py::class_<goals::TwoVectorGoal, goals::Goal, std::shared_ptr<goals::TwoVectorGoal>>(
      module, "TwoVectorGoal",
      "Goal that aligns two body vectors with two inertial directions, which fixes the full "
      "attitude.")
      .def(py::init([](py::object inertial_vectors, py::object body_vectors) {
             const char *msg =
                 "inertial_vectors and body_vectors must each have shape (2, 3)";
             return goals::TwoVectorGoal(to_mat2x3(inertial_vectors, msg),
                                         to_mat2x3(body_vectors, msg));
           }),
           py::arg("inertial_vectors"), py::arg("body_vectors"),
           "Create the goal. inertial_vectors (GCRF) and body_vectors (body axes) each have shape "
           "(2, 3). Row 0 is the primary pair and row 1 fixes the rotation about it. The two "
           "vectors of a set must not be parallel. The reference rate is zero.")
      .def_property_readonly("inertial_first",
                             [](const goals::TwoVectorGoal &self) {
                               return to_numpy(self.inertial_first());
                             })
      .def_property_readonly("inertial_second",
                             [](const goals::TwoVectorGoal &self) {
                               return to_numpy(self.inertial_second());
                             })
      .def_property_readonly("body_first",
                             [](const goals::TwoVectorGoal &self) {
                               return to_numpy(self.body_first());
                             })
      .def_property_readonly("body_second",
                             [](const goals::TwoVectorGoal &self) {
                               return to_numpy(self.body_second());
                             });

  py::class_<goals::OrbitGoal, goals::Goal, std::shared_ptr<goals::OrbitGoal>>(
      module, "OrbitGoal",
      "Base class of the goals that point the boresight along a direction of the orbit geometry.")
      .def_property_readonly("_boresight",
                             [](const goals::OrbitGoal &self) {
                               return to_numpy(self.boresight());
                             })
      .def_property_readonly("constrain_roll",
                             &goals::OrbitGoal::constrain_roll);

  py::class_<goals::NadirGoal, goals::OrbitGoal, std::shared_ptr<goals::NadirGoal>>(
      module, "NadirGoal",
      "Goal that points the boresight (default body +Z) toward the central body. With "
      "constrain_roll, body +X follows the along-track direction.")
      .def(py::init<std::optional<Eigen::Vector3d>, bool>(),
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = false,
           "Create the goal. boresight is the body axis to point (default +Z; normalized). With "
           "constrain_roll false (default) the shortest rotation from the current attitude is "
           "used and roll is free. With constrain_roll true the roll is fixed by a second orbit "
           "direction.");

  py::class_<goals::ZenithGoal, goals::OrbitGoal, std::shared_ptr<goals::ZenithGoal>>(
      module, "ZenithGoal",
      "Goal that points the boresight (default body +Z) away from the central body. With "
      "constrain_roll, body +X follows the along-track direction.")
      .def(py::init<std::optional<Eigen::Vector3d>, bool>(),
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = false,
           "Create the goal. boresight is the body axis to point (default +Z; normalized). With "
           "constrain_roll false (default) the shortest rotation from the current attitude is "
           "used and roll is free. With constrain_roll true the roll is fixed by a second orbit "
           "direction.");

  py::class_<goals::AlongTrackGoal, goals::OrbitGoal, std::shared_ptr<goals::AlongTrackGoal>>(
      module, "AlongTrackGoal",
      "Goal that points the boresight (default body +Z) along the along-track direction. With "
      "constrain_roll, body +X follows the radial direction.")
      .def(py::init<std::optional<Eigen::Vector3d>, bool>(),
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = false,
           "Create the goal. boresight is the body axis to point (default +Z; normalized). With "
           "constrain_roll false (default) the shortest rotation from the current attitude is "
           "used and roll is free. With constrain_roll true the roll is fixed by a second orbit "
           "direction.");

  py::class_<goals::CrossTrackGoal, goals::OrbitGoal, std::shared_ptr<goals::CrossTrackGoal>>(
      module, "CrossTrackGoal",
      "Goal that points the boresight (default body +Z) along the orbit normal (position x "
      "velocity). With constrain_roll, body +X follows the radial direction.")
      .def(py::init<std::optional<Eigen::Vector3d>, bool>(),
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = false,
           "Create the goal. boresight is the body axis to point (default +Z; normalized). With "
           "constrain_roll false (default) the shortest rotation from the current attitude is "
           "used and roll is free. With constrain_roll true the roll is fixed by a second orbit "
           "direction.");

  py::class_<goals::VelocityGoal, goals::OrbitGoal, std::shared_ptr<goals::VelocityGoal>>(
      module, "VelocityGoal",
      "Goal that points the boresight (default body +Z) along the GCRF velocity. With "
      "constrain_roll, body +X follows the radial direction.")
      .def(py::init<std::optional<Eigen::Vector3d>, bool>(),
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = false,
           "Create the goal. boresight is the body axis to point (default +Z; normalized). With "
           "constrain_roll false (default) the shortest rotation from the current attitude is "
           "used and roll is free. With constrain_roll true the roll is fixed by a second orbit "
           "direction.");

  py::class_<goals::SunGoal, goals::OrbitGoal, std::shared_ptr<goals::SunGoal>>(
      module, "SunGoal", "Goal that points the boresight (default body +Z) toward the Sun.")
      .def(py::init<std::optional<Eigen::Vector3d>, bool, std::string_view>(),
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = false, py::kw_only(),
           py::arg("roll_reference") = "along_track",
           "Create the goal. boresight is the body axis to point (default +Z; normalized). With "
           "constrain_roll true, body +X follows roll_reference projected normal to the Sun line: "
           "along_track (default) or orbit_normal. orbit_normal requires constrain_roll true. "
           "With constrain_roll false (default) roll is free.")
      .def_property_readonly("roll_reference", &goals::SunGoal::roll_reference);

  py::class_<goals::MagneticFieldGoal, goals::Goal, std::shared_ptr<goals::MagneticFieldGoal>>(
      module, "MagneticFieldGoal",
      "Base class of the goals that point the boresight along a direction built from the local "
      "magnetic field.")
      .def_property_readonly("_boresight",
                             [](const goals::MagneticFieldGoal &self) {
                               return to_numpy(self.boresight());
                             })
      .def_property_readonly("constrain_roll",
                             &goals::MagneticFieldGoal::constrain_roll);

  py::class_<goals::BFieldGoal, goals::MagneticFieldGoal, std::shared_ptr<goals::BFieldGoal>>(
      module, "BFieldGoal",
      "Goal that points the boresight (default body +Z) along the local magnetic field of the "
      "field model.")
      .def(py::init<std::optional<Eigen::Vector3d>, bool>(),
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = false,
           "Create the goal. boresight is the body axis to point (default +Z; normalized). With "
           "constrain_roll false (default) the shortest rotation from the current attitude is "
           "used and roll is free. With constrain_roll true, body +X follows the along-track "
           "direction projected normal to the pointing direction.");

  py::class_<goals::AntiBFieldGoal, goals::MagneticFieldGoal,
             std::shared_ptr<goals::AntiBFieldGoal>>(
      module, "AntiBFieldGoal",
      "Goal that points the boresight (default body +Z) against the local magnetic field of the "
      "field model.")
      .def(py::init<std::optional<Eigen::Vector3d>, bool>(),
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = false,
           "Create the goal. boresight is the body axis to point (default +Z; normalized). With "
           "constrain_roll false (default) the shortest rotation from the current attitude is "
           "used and roll is free. With constrain_roll true, body +X follows the along-track "
           "direction projected normal to the pointing direction.");

  py::class_<goals::PerpBFieldGoal, goals::MagneticFieldGoal,
             std::shared_ptr<goals::PerpBFieldGoal>>(
      module, "PerpBFieldGoal",
      "Goal that points the boresight (default body +Z) perpendicular to the local magnetic field "
      "and to the velocity (along B x v).")
      .def(py::init<std::optional<Eigen::Vector3d>, bool>(),
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = false,
           "Create the goal. boresight is the body axis to point (default +Z; normalized). With "
           "constrain_roll false (default) the shortest rotation from the current attitude is "
           "used and roll is free. With constrain_roll true, body +X follows the along-track "
           "direction projected normal to the pointing direction.");

  py::class_<goals::CoordinateGoal, goals::Goal, std::shared_ptr<goals::CoordinateGoal>>(
      module, "CoordinateGoal",
      "Goal that points the boresight at a fixed point given by WGS84 latitude, longitude and "
      "altitude.")
      .def(py::init([](double lat, double lon, double alt_km,
                       std::optional<Eigen::Vector3d> boresight,
                       py::object constrain_roll) {
             return goals::CoordinateGoal(lat, lon, alt_km, boresight,
                                          to_constrain_roll(constrain_roll));
           }),
           py::arg("lat"), py::arg("lon"), py::arg("alt_km") = 0.0,
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = goals::CoordinateGoal::kDefaultConstrainRoll,
           "Create the goal. lat and lon are the WGS84 geodetic latitude and longitude in degrees "
           "and alt_km is the height above the ellipsoid in kilometres. boresight is the body "
           "axis to point (default +Z; normalized). With constrain_roll false (default) roll is "
           "free; with true, body +X follows the velocity projected normal to the line of sight.")
      .def(py::init([](double lat, double lon, double alt,
                       std::optional<Eigen::Vector3d> boresight,
                       py::object constrain_roll) {
             return goals::CoordinateGoal(
                 lat, lon, omni::hardware::renamed_alt(alt), boresight,
                 to_constrain_roll(constrain_roll));
           }),
           py::arg("lat"), py::arg("lon"), py::kw_only(), py::arg("alt"),
           py::arg("boresight") = std::nullopt,
           py::arg("constrain_roll") = goals::CoordinateGoal::kDefaultConstrainRoll,
           "Accept the keyword alt, the old name of alt_km (kilometres), with a "
           "DeprecationWarning.")
      .def_property_readonly("constrain_roll",
                             &goals::CoordinateGoal::constrain_roll)
      .def_property_readonly("_boresight",
                             [](const goals::CoordinateGoal &self) {
                               return to_numpy(self.boresight());
                             })
      .def_property_readonly("lat_deg", &goals::CoordinateGoal::lat_deg)
      .def_property_readonly("lon_deg", &goals::CoordinateGoal::lon_deg)
      .def_property_readonly("alt_km", &goals::CoordinateGoal::alt_km)
      .def_property_readonly("target_ecef_m",
                             [](const goals::CoordinateGoal &self) {
                               return to_numpy(self.target_ecef_m());
                             });

  py::class_<goals::CoordinateFMCGoal, goals::CoordinateGoal,
             std::shared_ptr<goals::CoordinateFMCGoal>>(
      module, "CoordinateFMCGoal",
      "Goal that tracks a ground point with forward-motion compensation: the footprint follows "
      "the ground track at 1 / fmc_level of the ground speed and crosses the target at closest "
      "approach.")
      .def(py::init([](double lat, double lon, double alt_km,
                       py::object fmc_level, py::object max_off_nadir_deg,
                       py::object constrain_roll) {
             return goals::CoordinateFMCGoal(
                 lat, lon, alt_km, fmc_number(fmc_level),
                 fmc_number(max_off_nadir_deg),
                 to_constrain_roll(constrain_roll));
           }),
           py::arg("lat"), py::arg("lon"), py::arg("alt_km") = 0.0, py::arg("fmc_level") = 1.0,
           py::arg("max_off_nadir_deg") = 45.0,
           py::arg("constrain_roll") = goals::CoordinateFMCGoal::kDefaultConstrainRoll,
           "Create the goal. lat and lon are the WGS84 geodetic latitude and longitude in degrees "
           "and alt_km is the height above the ellipsoid in kilometres. fmc_level is the "
           "slow-down factor (at least 1) and max_off_nadir_deg the off-nadir limit in degrees "
           "(above 0 and below 90); outside the pass window the reference is nadir pointing. With "
           "constrain_roll true (default), body +X follows the velocity projected normal to the "
           "line of sight.")
      .def(py::init([](double lat, double lon, double alt, py::object fmc_level,
                       py::object max_off_nadir_deg,
                       py::object constrain_roll) {
             return goals::CoordinateFMCGoal(
                 lat, lon, omni::hardware::renamed_alt(alt),
                 fmc_number(fmc_level), fmc_number(max_off_nadir_deg),
                 to_constrain_roll(constrain_roll));
           }),
           py::arg("lat"), py::arg("lon"), py::kw_only(), py::arg("alt"),
           py::arg("fmc_level") = 1.0, py::arg("max_off_nadir_deg") = 45.0,
           py::arg("constrain_roll") = goals::CoordinateFMCGoal::kDefaultConstrainRoll,
           "Accept the keyword alt, the old name of alt_km (kilometres), with a "
           "DeprecationWarning.")
      .def_property_readonly("fmc_level",
                             &goals::CoordinateFMCGoal::fmc_level)
      .def_property_readonly("max_off_nadir_deg",
                             &goals::CoordinateFMCGoal::max_off_nadir_deg);
}
