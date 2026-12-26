#include "../hardware/ADCS_subsystem/controllers/allocator/l2allocator.hpp"
#include "../hardware/ADCS_subsystem/controllers/allocator/linftyallocator.hpp"
#include "../hardware/ADCS_subsystem/controllers/allocator/lpallocator.hpp"
#include "../hardware/ADCS_subsystem/controllers/allocator/qpallocator.hpp"
#include "../hardware/ADCS_subsystem/controllers/attitude_controller.hpp"
#include "../hardware/ADCS_subsystem/controllers/bcross.hpp"
#include "../hardware/ADCS_subsystem/controllers/bdot.hpp"
#include "../hardware/ADCS_subsystem/controllers/desaturation/hoganschaubdesaturation.hpp"
#include "../hardware/ADCS_subsystem/controllers/feedback/mrpfeedbacklinearization.hpp"
#include "../hardware/ADCS_subsystem/controllers/feedback/quaternionpd.hpp"
#include "../hardware/ADCS_subsystem/controllers/feedforward/passthrough.hpp"
#include "../hardware/ADCS_subsystem/controllers/lovera.hpp"
#include "../hardware/ADCS_subsystem/controllers/magspin.hpp"
#include "../hardware/ADCS_subsystem/controllers/wisniewski.hpp"
#include "../hardware/ADCS_subsystem/controllers/wisniewski_pd.hpp"
#include "../hardware/ADCS_subsystem/goals/along_track_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/angular_rate_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/anti_bfield_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/bfield_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/coordinate_fmc_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/coordinate_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/cross_track_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/nadir_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/no_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/perp_bfield_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/quaternion_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/sun_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/two_vector_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/vector_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/velocity_goal.hpp"
#include "../hardware/ADCS_subsystem/goals/zenith_goal.hpp"
#include "../helpers/math/time/time_grid.hpp"
#include "attitude_propagators/simulation_sampling.hpp"
#include "control_loop.hpp"
#include "coupled_propagators/runtime_python_py.hpp"
#include "orbital_propagators/tle.hpp"
#include "uncoupled.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace py = pybind11;

namespace {
namespace hardware = omni::hardware;

// Emit the first-skipped-measurement warning recorded natively during the
// loop, once Python is back in control.
void warn_first_skip(const omni::propagation::Runtime &runtime) {
  if (runtime.first_skip)
    py::module_::import("GenADCS.backends.shared.skipped_updates")
        .attr("warn_first_skip")(runtime.first_skip->first, runtime.first_skip->second);
}

// Run the loop with the GIL released, then warn. Warn before rethrowing too,
// so a run that fails or is interrupted still reports its first skip; ignore
// errors from the warning itself (e.g. -W error) so the real failure escapes.
void warn_first_skip_best_effort(const omni::propagation::Runtime &runtime) {
  try {
    warn_first_skip(runtime);
  } catch (const py::error_already_set &) {
    // Discard the warning failure (e.g. UserWarning turned into an exception).
  } catch (...) {
  }
}

template <typename Run>
auto run_warned(const omni::propagation::Runtime &runtime, Run &&run) {
  try {
    auto result = run();
    warn_first_skip(runtime);
    return result;
  } catch (...) {
    warn_first_skip_best_effort(runtime);
    throw;
  }
}
hardware::Sensor as_sensor(py::handle value) {
  namespace sensors = hardware::sensors;
  // Check the derived sensor before its base to preserve its concrete type.
  if (py::isinstance<sensors::FineEarthSensor>(value)) {
    return hardware::Sensor(std::in_place_type<sensors::FineEarthSensor>,
                            value.cast<const sensors::FineEarthSensor &>());
  }
  if (py::isinstance<sensors::FineSunSensor>(value)) {
    return hardware::Sensor(std::in_place_type<sensors::FineSunSensor>,
                            value.cast<const sensors::FineSunSensor &>());
  }
  if (py::isinstance<sensors::Gyroscope>(value)) {
    return hardware::Sensor(std::in_place_type<sensors::Gyroscope>,
                            value.cast<const sensors::Gyroscope &>());
  }
  if (py::isinstance<sensors::Magnetometer>(value)) {
    return hardware::Sensor(std::in_place_type<sensors::Magnetometer>,
                            value.cast<const sensors::Magnetometer &>());
  }
  if (py::isinstance<sensors::Accelerometer>(value)) {
    return hardware::Sensor(std::in_place_type<sensors::Accelerometer>,
                            value.cast<const sensors::Accelerometer &>());
  }
  if (py::isinstance<sensors::CoarseSunSensor>(value)) {
    return hardware::Sensor(std::in_place_type<sensors::CoarseSunSensor>,
                            value.cast<const sensors::CoarseSunSensor &>());
  }
  if (py::isinstance<sensors::GNSS>(value)) {
    return hardware::Sensor(std::in_place_type<sensors::GNSS>,
                            value.cast<const sensors::GNSS &>());
  }
  if (py::isinstance<sensors::AutonomousStarTracker>(value)) {
    return hardware::Sensor(
        std::in_place_type<sensors::AutonomousStarTracker>,
        value.cast<const sensors::AutonomousStarTracker &>());
  }
  throw py::type_error("sensors must contain native C++ sensor objects");
}

std::shared_ptr<hardware::goals::Goal> extract_goal(const py::handle &goal) {
  namespace g = hardware::goals;
  // This runs once per goal at setup. All backends read the same snapshot.
  const auto record =
      py::module_::import("GenADCS.backends.shared.goal_records").attr("lower_goal")(goal);
  const int kind = record.attr("kind").cast<int>();
  const auto boresight = [&]() { return record.attr("boresight").cast<Eigen::Vector3d>(); };
  const auto constrain_roll = [&]() { return record.attr("constrain_roll").cast<bool>(); };
  if (kind == hardware::GOAL_NONE)
    return std::make_shared<g::NoGoal>();
  if (kind == hardware::GOAL_NADIR)
    return std::make_shared<g::NadirGoal>(boresight(), constrain_roll());
  if (kind == hardware::GOAL_ZENITH)
    return std::make_shared<g::ZenithGoal>(boresight(), constrain_roll());
  if (kind == hardware::GOAL_ALONG_TRACK)
    return std::make_shared<g::AlongTrackGoal>(boresight(), constrain_roll());
  if (kind == hardware::GOAL_CROSS_TRACK)
    return std::make_shared<g::CrossTrackGoal>(boresight(), constrain_roll());
  if (kind == hardware::GOAL_VELOCITY)
    return std::make_shared<g::VelocityGoal>(boresight(), constrain_roll());
  if (kind == hardware::GOAL_SUN)
    return std::make_shared<g::SunGoal>(boresight(), constrain_roll(),
                                        record.attr("roll_reference").cast<std::string>());
  if (kind == hardware::GOAL_BFIELD)
    return std::make_shared<g::BFieldGoal>(boresight(), constrain_roll());
  if (kind == hardware::GOAL_ANTI_BFIELD)
    return std::make_shared<g::AntiBFieldGoal>(boresight(), constrain_roll());
  if (kind == hardware::GOAL_PERP_BFIELD)
    return std::make_shared<g::PerpBFieldGoal>(boresight(), constrain_roll());
  if (kind == hardware::GOAL_QUATERNION) {
    return std::make_shared<g::QuaternionGoal>(record.attr("quaternion").cast<Eigen::Vector4d>(),
                                               record.attr("rate").cast<Eigen::Vector3d>());
  }
  if (kind == hardware::GOAL_ANGULAR_RATE) {
    return std::make_shared<g::AngularRateGoal>(record.attr("rate").cast<Eigen::Vector3d>());
  }
  if (kind == hardware::GOAL_VECTOR) {
    std::optional<g::Vector3> ir = std::nullopt;
    py::object ir_obj = record.attr("inertial_roll");
    if (!ir_obj.is_none()) {
      ir = ir_obj.cast<Eigen::Vector3d>();
    }
    std::optional<g::Vector3> br = std::nullopt;
    py::object br_obj = record.attr("body_roll");
    if (!br_obj.is_none()) {
      br = br_obj.cast<Eigen::Vector3d>();
    }
    return std::make_shared<g::VectorGoal>(record.attr("inertial_vector").cast<Eigen::Vector3d>(),
                                           record.attr("body_axis").cast<Eigen::Vector3d>(), ir, br,
                                           constrain_roll());
  }
  if (kind == hardware::GOAL_TWO_VECTOR) {
    Eigen::Matrix<double, 2, 3> iv;
    iv.row(0) = record.attr("inertial_first").cast<Eigen::Vector3d>();
    iv.row(1) = record.attr("inertial_second").cast<Eigen::Vector3d>();
    Eigen::Matrix<double, 2, 3> bv;
    bv.row(0) = record.attr("body_first").cast<Eigen::Vector3d>();
    bv.row(1) = record.attr("body_second").cast<Eigen::Vector3d>();
    return std::make_shared<g::TwoVectorGoal>(iv, bv);
  }
  if (kind == hardware::GOAL_COORDINATE) {
    return std::make_shared<g::CoordinateGoal>(record.attr("lat_deg").cast<double>(),
                                               record.attr("lon_deg").cast<double>(),
                                               record.attr("alt_km").cast<double>(), boresight(),
                                               record.attr("constrain_roll").cast<bool>());
  }
  if (kind == hardware::GOAL_COORDINATE_FMC) {
    return std::make_shared<g::CoordinateFMCGoal>(
        record.attr("lat_deg").cast<double>(), record.attr("lon_deg").cast<double>(),
        record.attr("alt_km").cast<double>(), record.attr("fmc_level").cast<double>(),
        record.attr("max_off_nadir_deg").cast<double>(),
        record.attr("constrain_roll").cast<bool>());
  }
  throw py::value_error("unsupported goal kind " + std::to_string(kind));
}

// Field model for magnetic-field goals: the runtime's own model when the
// dynamics built one (MTQs or a residual dipole), else a new one of the same
// kind. Null when no such goal is compiled.
std::shared_ptr<const omni::environment::MagneticFieldModel>
goal_field_model(const std::vector<int> &goal_kinds,
                 const omni::propagation::Runtime &runtime) {
  bool needed = false;
  for (int k : goal_kinds) {
    if (k >= hardware::GOAL_BFIELD && k <= hardware::GOAL_PERP_BFIELD) {
      needed = true;
      break;
    }
  }
  if (!needed) {
    return nullptr;
  }
  using Model = const omni::environment::MagneticFieldModel;
  if (runtime.igrf) {
    return std::shared_ptr<Model>(std::shared_ptr<Model>(), runtime.igrf.get());
  }
  if (runtime.chaos) {
    return std::shared_ptr<Model>(std::shared_ptr<Model>(), runtime.chaos.get());
  }
  if (runtime.wmm) {
    return std::shared_ptr<Model>(std::shared_ptr<Model>(), runtime.wmm.get());
  }
  if (runtime.magnetic_kind == hardware::MAGNETIC_IGRF14) {
    return std::make_shared<omni::environment::IGRF14>();
  }
  if (runtime.magnetic_kind == hardware::MAGNETIC_CHAOS8) {
    return std::make_shared<omni::environment::CHAOS8>(
        runtime.magnetic_include_static);
  }
  if (runtime.magnetic_kind == hardware::MAGNETIC_WMM) {
    return std::make_shared<omni::environment::WMM>();
  }
  throw py::value_error("BFieldGoal, AntiBFieldGoal and PerpBFieldGoal require "
                        "environment.magnetic_field (IGRF14, CHAOS8 or WMM)");
}

std::shared_ptr<hardware::controllers::Controller>
extract_controller(const py::handle &input) {
  namespace c = hardware::controllers;
  if (input.is_none())
    return std::make_shared<c::NoController>();
  const auto obj = py::module_::import("GenADCS.backends.shared.controller_records")
                       .attr("lower_controller")(input, "C");
  const auto tname = obj.attr("kind").cast<std::string>();
  if (tname == "NoController")
    return std::make_shared<c::NoController>();
  if (tname == "BDot")
    return std::make_shared<c::BDot>(obj.attr("gain").cast<double>());
  if (tname == "BCross")
    return std::make_shared<c::BCross>(obj.attr("gain").cast<double>());
  if (tname == "Lovera")
    return std::make_shared<c::Lovera>(
        obj.attr("kp").cast<Eigen::Matrix3d>(), obj.attr("kd").cast<Eigen::Matrix3d>(),
        obj.attr("epsilon").cast<double>(), obj.attr("gyro_compensation").cast<bool>());
  if (tname == "Wisniewski")
    return std::make_shared<c::Wisniewski>(obj.attr("lambda_s").cast<Eigen::Matrix3d>(),
                                           obj.attr("lambda_q").cast<Eigen::Matrix3d>(),
                                           obj.attr("gyro_compensation").cast<bool>());
  if (tname == "WisniewskiPD")
    return std::make_shared<c::WisniewskiPD>(obj.attr("kp").cast<Eigen::Matrix3d>(),
                                             obj.attr("kd").cast<Eigen::Matrix3d>(),
                                             obj.attr("gyro_compensation").cast<bool>());
  if (tname == "MagSpin") {
    std::optional<double> max_dip;
    if (!obj.attr("max_dipole").is_none()) {
      max_dip = obj.attr("max_dipole").cast<double>();
    }
    return std::make_shared<c::MagSpin>(
        obj.attr("axis").cast<Eigen::Vector3d>(),
        obj.attr("target_momentum").cast<double>(),
        obj.attr("tol_ss").cast<double>(), obj.attr("tol_p").cast<double>(),
        obj.attr("k").cast<double>(), max_dip);
  }
  if (tname == "AttitudeController") {
    const auto kp = obj.attr("kp").cast<Eigen::Matrix3d>();
    const auto kd = obj.attr("kd").cast<Eigen::Matrix3d>();
    const auto fb_name = obj.attr("feedback").cast<std::string>();
    std::shared_ptr<c::Feedback> fb;
    if (fb_name == "MRPFeedbackLinearized")
      fb = std::make_shared<c::MRPFeedbackLinearized>(kp, kd);
    else if (fb_name == "QuaternionPD")
      fb = std::make_shared<c::QuaternionPD>(kp, kd);
    else
      throw py::type_error("unsupported Feedback: " + fb_name);

    const auto ff_name = obj.attr("feedforward").cast<std::string>();
    if (ff_name != "Passthrough")
      throw py::type_error("unsupported Feedforward: " + ff_name);
    auto ff = std::make_shared<c::Passthrough>();

    const auto alloc_name = obj.attr("allocator").cast<std::string>();
    std::shared_ptr<c::Allocator> alloc;
    if (alloc_name == "L2Allocator")
      alloc = std::make_shared<c::L2Allocator>();
    else if (alloc_name == "LInfinityAllocator")
      alloc = std::make_shared<c::LInfinityAllocator>();
    else if (alloc_name == "LPAllocator")
      alloc = std::make_shared<c::LPAllocator>();
    else if (alloc_name == "QPAllocator")
      alloc = std::make_shared<c::QPAllocator>();
    else
      throw py::type_error("unsupported Allocator: " + alloc_name);

    const auto desat_name = obj.attr("desaturation").cast<std::string>();
    std::shared_ptr<c::Desaturation> desat;
    if (desat_name == "NoDesaturation") {
      desat = std::make_shared<c::NoDesaturation>();
    } else if (desat_name == "HoganSchaubManagement") {
      const double gain = obj.attr("gain").cast<double>();
      const double mtq_gain = obj.attr("mtq_gain").cast<double>();
      const auto target = obj.attr("target_momentum");
      if (py::isinstance<py::tuple>(target)) {
        desat = std::make_shared<c::HoganSchaubManagement>(
            gain, target.cast<Eigen::VectorXd>(), mtq_gain);
      } else {
        desat = std::make_shared<c::HoganSchaubManagement>(
            gain, target.cast<double>(), mtq_gain);
      }
    } else {
      throw py::type_error("unsupported Desaturation: " + desat_name);
    }
    return std::make_shared<c::AttitudeController>(
        std::move(fb), std::move(ff), std::move(alloc), std::move(desat));
  }
  throw py::type_error("unsupported Controller: " + tname);
}

hardware::DeviceMaskSpec extract_device_mask(const py::handle &obj) {
  hardware::DeviceMaskSpec spec;
  if (obj.is_none())
    return spec;
  for (auto item : obj.cast<py::dict>()) {
    spec[py::str(item.first).cast<std::string>()] = item.second.cast<bool>();
  }
  return spec;
}

std::vector<hardware::ADCSTimelineEntry>
extract_adcs_timeline(const py::handle &obj) {
  std::vector<hardware::ADCSTimelineEntry> out;
  if (obj.is_none())
    return out;
  for (py::handle item : obj) {
    py::tuple tup = item.cast<py::tuple>();
    if (tup.size() != 2) {
      throw py::value_error(
          "ADCS timeline entries must be (time, mode_or_goal)");
    }
    const double t = tup[0].cast<double>();
    if (py::isinstance<py::str>(tup[1])) {
      out.emplace_back(t, tup[1].cast<std::string>());
    } else {
      out.emplace_back(t, extract_goal(tup[1]));
    }
  }
  return out;
}

std::vector<hardware::obc::TimelineEntry>
extract_obc_timeline(const py::handle &obj) {
  std::vector<hardware::obc::TimelineEntry> out;
  if (obj.is_none())
    return out;
  for (py::handle item : obj) {
    py::tuple tup = item.cast<py::tuple>();
    const double t = tup[0].cast<double>();
    const std::string cmd = tup[1].cast<std::string>();
    std::shared_ptr<hardware::goals::Goal> g = nullptr;
    if (tup.size() == 3 && !tup[2].is_none()) {
      g = extract_goal(tup[2]);
    }
    out.emplace_back(t, cmd, std::move(g));
  }
  return out;
}

// `masks` is the shared GenADCS.backends.shared.device_masks.DeviceMaskResolver:
// it resolves every kind of device key and returns the mask keyed by one
// canonical name per device, which the native state machines match exactly.
hardware::obc::Mode extract_obc_mode(const py::handle &obj,
                                     const py::object &masks) {
  const std::string name = obj.attr("name").cast<std::string>();
  std::vector<hardware::obc::Mode> submodes;
  for (py::handle sub : obj.attr("submodes")) {
    submodes.push_back(extract_obc_mode(sub, masks));
  }
  std::optional<std::string> initial_submode;
  if (!obj.attr("initial_submode").is_none())
    initial_submode = obj.attr("initial_submode").cast<std::string>();
  std::optional<double> duration;
  if (!obj.attr("duration").is_none())
    duration = obj.attr("duration").cast<double>();
  std::optional<std::string> auto_target;
  if (!obj.attr("auto_target").is_none())
    auto_target = obj.attr("auto_target").cast<std::string>();
  hardware::obc::ModeBindings bindings;
  const py::object b_obj = obj.attr("bindings");
  if (!b_obj.is_none()) {
    py::dict d = b_obj.cast<py::dict>();
    if (d.contains("adcs") && !d["adcs"].is_none()) {
      py::object val = d["adcs"];
      if (py::isinstance<py::str>(val)) {
        bindings.adcs = val.cast<std::string>();
      } else if (py::isinstance<py::tuple>(val)) {
        py::tuple tup = val.cast<py::tuple>();
        bindings.adcs = std::make_pair(tup[0].cast<std::string>(),
                                       extract_goal(tup[1]));
      } else {
        bindings.adcs = extract_goal(val);
      }
    }
    if (d.contains("sensors") && !d["sensors"].is_none())
      bindings.sensors =
          extract_device_mask(masks.attr("sensors")(d["sensors"]));
    if (d.contains("actuators") && !d["actuators"].is_none())
      bindings.actuators =
          extract_device_mask(masks.attr("actuators")(d["actuators"]));
  }
  return hardware::obc::Mode(name, std::move(submodes), initial_submode,
                             duration, auto_target, std::move(bindings));
}

/// Hardware a model satellite describes, read from its prepared runtime and
/// its ADCS; empty when no model satellite is given.
std::optional<omni::propagation::ModelSatellite>
model_from_python(const py::object &model_runtime, const py::object &model_adcs) {
  if (model_runtime.is_none() != model_adcs.is_none())
    throw py::value_error("model_runtime and model_adcs must be given together");
  if (model_runtime.is_none())
    return std::nullopt;
  omni::propagation::ModelSatellite model;
  for (py::handle sensor : model_adcs.attr("sensors"))
    model.sensors.push_back(as_sensor(sensor));
  model.inertia = model_runtime.attr("inertia").cast<Eigen::Matrix3d>();
  model.wheel_axes = model_runtime.attr("wheel_axes").cast<Eigen::MatrixXd>();
  model.wheel_inertias =
      model_runtime.attr("wheel_inertias").cast<Eigen::VectorXd>();
  model.wheel_max_momentum = model_runtime.attr("wheel_max_momentum").cast<Eigen::VectorXd>();
  std::vector<double> max_torque;
  for (py::handle rw : model_adcs.attr("reaction_wheels"))
    max_torque.push_back(rw.attr("max_torque").cast<double>());
  model.wheel_max_torque = Eigen::Map<const Eigen::VectorXd>(
      max_torque.data(), static_cast<Eigen::Index>(max_torque.size()));
  model.mtq_axes = model_runtime.attr("mtq_axes").cast<Eigen::MatrixXd>();
  model.mtq_max_dipole =
      model_runtime.attr("mtq_max_dipole").cast<Eigen::VectorXd>();
  model.normals = model_runtime.attr("normals").cast<Eigen::MatrixXd>();
  model.arms = model_runtime.attr("arms").cast<Eigen::MatrixXd>();
  model.areas = model_runtime.attr("areas").cast<Eigen::VectorXd>();
  model.drag_coefficients = model_runtime.attr("drag_coefficients").cast<Eigen::VectorXd>();
  model.optical_coefficients = model_runtime.attr("optical_coefficients").cast<Eigen::MatrixXd>();
  const auto dipole = py::getattr(model_runtime, "model_residual_dipole", py::none());
  if (!dipole.is_none())
    model.residual_dipole.emplace(dipole.cast<Eigen::Vector3d>());
  model.thruster_axes = model_runtime.attr("thruster_axes").cast<Eigen::MatrixXd>();
  model.thruster_arms = model_runtime.attr("thruster_arms").cast<Eigen::MatrixXd>();
  model.thruster_thrust = model_runtime.attr("thruster_thrust").cast<Eigen::VectorXd>();
  return model;
}

/// The model satellite of each estimator, from ``(estimator, model runtime,
/// model ADCS)`` triples; an estimator that is not listed assumes the plant.
omni::propagation::EstimatorModels
estimator_models_from_python(const py::object &entries) {
  omni::propagation::EstimatorModels models;
  if (entries.is_none())
    return models;
  for (py::handle item : entries) {
    const py::tuple entry(py::reinterpret_borrow<py::object>(item));
    if (entry.size() != 3)
      throw py::value_error(
          "estimator_models entries are (estimator, model runtime, model adcs)");
    const auto *estimator =
        entry[0].cast<const hardware::estimator::AttitudeEstimator *>();
    auto model = model_from_python(
        py::reinterpret_borrow<py::object>(entry[1]),
        py::reinterpret_borrow<py::object>(entry[2]));
    if (model)
      models[estimator] = std::move(*model);
  }
  return models;
}

void attach_command_session(hardware::obc::OBCRuntime &runtime, std::size_t member) {
  const py::object session = py::module_::import("GenADCS.backends.shared.session")
                                 .attr("_claim_session")(member);
  if (session.is_none()) return;

  // The owning control context outlives the scoped GIL release in each
  // binding. Only a requested pause or a live command needs to acquire it.
  auto &hooks = runtime.session.emplace();
  hooks.pause = [session](double time, const Eigen::VectorXd &y, int mode) {
    py::gil_scoped_acquire acquire;
    const std::vector<double> state(y.data(), y.data() + y.size());
    return session.attr("_pause")(time, state, mode)
        .cast<hardware::obc::CommandSession::Update>();
  };
  hooks.handled = [session](int sequence, double time, bool matched) {
    py::gil_scoped_acquire acquire;
    session.attr("_handled")(sequence, time, matched);
  };
}

// The estimator of an ADCS mode, or null when the mode names none. Python owns
// the estimator, so the pointer does not delete it.
std::shared_ptr<hardware::estimator::AttitudeEstimator>
extract_mode_estimator(const py::handle &m) {
  std::shared_ptr<hardware::estimator::AttitudeEstimator> mode_est;
  if (py::hasattr(m, "estimator") && !m.attr("estimator").is_none()) {
    const py::object est_obj = m.attr("estimator");
    if (!py::isinstance<hardware::estimator::AttitudeEstimator>(est_obj)) {
      throw py::type_error("ADCSMode estimator must be an AttitudeEstimator instance");
    }
    auto *ptr = est_obj.cast<hardware::estimator::AttitudeEstimator *>();
    mode_est = std::shared_ptr<hardware::estimator::AttitudeEstimator>(
        ptr, [](hardware::estimator::AttitudeEstimator *) {});
  }
  return mode_est;
}

// The estimator of the ADCS itself, or null. Python owns it, as above.
std::shared_ptr<hardware::estimator::AttitudeEstimator>
extract_default_estimator(const py::object &adcs) {
  std::shared_ptr<hardware::estimator::AttitudeEstimator> default_est;
  if (py::hasattr(adcs, "estimator") && !adcs.attr("estimator").is_none()) {
    const py::object est_obj = adcs.attr("estimator");
    if (py::isinstance<hardware::estimator::AttitudeEstimator>(est_obj)) {
      auto *ptr = est_obj.cast<hardware::estimator::AttitudeEstimator *>();
      default_est = std::shared_ptr<hardware::estimator::AttitudeEstimator>(
          ptr, [](hardware::estimator::AttitudeEstimator *) {});
    }
  }
  return default_est;
}

// The ADCS state machine with its modes and timeline. `masks` is the device
// mask resolver described at extract_obc_mode.
std::shared_ptr<hardware::ADCSStateMachine> extract_adcs_sm(const py::object &adcs_sm_obj,
                                                            const py::object &masks) {
  std::vector<hardware::ADCSMode> modes;
  for (py::handle m : adcs_sm_obj.attr("modes")) {
    auto mode_est = extract_mode_estimator(m);
    const bool reset_est =
        py::hasattr(m, "reset_estimator") ? m.attr("reset_estimator").cast<bool>() : false;
    modes.emplace_back(m.attr("name").cast<std::string>(), extract_goal(m.attr("goal")),
                       extract_controller(m.attr("controller")),
                       extract_device_mask(masks.attr("sensors")(m.attr("sensors"))),
                       extract_device_mask(masks.attr("actuators")(m.attr("actuators"))),
                       std::move(mode_est), reset_est);
  }
  return std::make_shared<hardware::ADCSStateMachine>(
      adcs_sm_obj.attr("initial").cast<std::string>(), std::move(modes),
      extract_adcs_timeline(adcs_sm_obj.attr("timeline")));
}

// The trigger of one OBC transition. And, Or, Not and HoldFor hold further
// triggers, which are read the same way.
std::shared_ptr<hardware::obc::Trigger> extract_obc_trigger(const py::handle &obj,
                                                            const py::object &masks) {
  const auto trigger_kind = py::module_::import("GenADCS.backends.shared.mission")
                                .attr("trigger_kind");
  const std::string tname = trigger_kind(obj).cast<std::string>();
  if (tname == "Telecommand") {
    return std::make_shared<hardware::obc::Telecommand>(
        obj.attr("command").cast<std::string>(),
        obj.attr("goal").is_none() ? nullptr : extract_goal(obj.attr("goal")),
        obj.attr("sensors").is_none()
            ? std::nullopt
            : std::make_optional(extract_device_mask(masks.attr("sensors")(obj.attr("sensors")))),
        obj.attr("actuators").is_none() ? std::nullopt
                                        : std::make_optional(extract_device_mask(
                                              masks.attr("actuators")(obj.attr("actuators")))));
  }
  if (tname == "InFOV") {
    return std::make_shared<hardware::obc::InFOV>(
        obj.attr("lat").cast<double>(), obj.attr("lon").cast<double>(),
        obj.attr("alt_km").cast<double>(), obj.attr("max_off_nadir_deg").cast<double>(),
        obj.attr("negate").cast<bool>(),
        obj.attr("goal").is_none() ? nullptr : extract_goal(obj.attr("goal")));
  }
  if (tname == "Completion") {
    return std::make_shared<hardware::obc::Completion>();
  }
  if (tname == "After") {
    return std::make_shared<hardware::obc::After>(obj.attr("duration").cast<double>());
  }
  if (tname == "FDIRTriggered") {
    std::optional<std::string> mon;
    if (!obj.attr("monitor").is_none())
      mon = obj.attr("monitor").cast<std::string>();
    return std::make_shared<hardware::obc::FDIRTriggered>(mon);
  }
  if (tname == "And") {
    std::vector<std::shared_ptr<hardware::obc::Trigger>> items;
    for (py::handle sub : obj.attr("triggers"))
      items.push_back(extract_obc_trigger(sub, masks));
    return std::make_shared<hardware::obc::And>(std::move(items));
  }
  if (tname == "Or") {
    std::vector<std::shared_ptr<hardware::obc::Trigger>> items;
    for (py::handle sub : obj.attr("triggers"))
      items.push_back(extract_obc_trigger(sub, masks));
    return std::make_shared<hardware::obc::Or>(std::move(items));
  }
  if (tname == "Unavailable") {
    return std::make_shared<hardware::obc::Unavailable>(
        extract_obc_trigger(obj.attr("trigger"), masks));
  }
  if (tname == "Not") {
    return std::make_shared<hardware::obc::Not>(extract_obc_trigger(obj.attr("trigger"), masks));
  }
  if (tname == "RateBelow") {
    return std::make_shared<hardware::obc::RateBelow>(obj.attr("threshold").cast<double>());
  }
  if (tname == "RateAbove") {
    return std::make_shared<hardware::obc::RateAbove>(obj.attr("threshold").cast<double>());
  }
  if (tname == "ACEBelow") {
    return std::make_shared<hardware::obc::ACEBelow>(obj.attr("threshold").cast<double>());
  }
  if (tname == "ACEAbove") {
    return std::make_shared<hardware::obc::ACEAbove>(obj.attr("threshold").cast<double>());
  }
  if (tname == "WheelAbove") {
    return std::make_shared<hardware::obc::WheelAbove>(obj.attr("threshold").cast<double>());
  }
  if (tname == "WheelBelow") {
    return std::make_shared<hardware::obc::WheelBelow>(obj.attr("threshold").cast<double>());
  }
  if (tname == "CovarianceAbove") {
    return std::make_shared<hardware::obc::CovarianceAbove>(obj.attr("threshold").cast<double>());
  }
  if (tname == "CovarianceBelow") {
    return std::make_shared<hardware::obc::CovarianceBelow>(obj.attr("threshold").cast<double>());
  }
  if (tname == "InEclipse") {
    return std::make_shared<hardware::obc::InEclipse>(obj.attr("negate").cast<bool>());
  }
  if (tname == "HoldFor") {
    return std::make_shared<hardware::obc::HoldFor>(extract_obc_trigger(obj.attr("trigger"), masks),
                                                    obj.attr("duration").cast<double>());
  }
  if (tname == "MissionTimeAfter") {
    return std::make_shared<hardware::obc::MissionTimeAfter>(obj.attr("time_s").cast<double>());
  }
  if (tname == "GroundStationElevationAbove") {
    return std::make_shared<hardware::obc::GroundStationElevationAbove>(
        obj.attr("lat").cast<double>(), obj.attr("lon").cast<double>(),
        obj.attr("alt_km").cast<double>(), obj.attr("min_el_deg").cast<double>(),
        obj.attr("negate").cast<bool>());
  }
  if (tname == "SunAngleBelow") {
    return std::make_shared<hardware::obc::SunAngleBelow>(
        obj.attr("boresight").cast<std::array<double, 3>>(), obj.attr("max_deg").cast<double>());
  }
  if (tname == "SunAngleAbove") {
    return std::make_shared<hardware::obc::SunAngleAbove>(
        obj.attr("boresight").cast<std::array<double, 3>>(), obj.attr("min_deg").cast<double>());
  }
  if (tname == "AltitudeBelow") {
    return std::make_shared<hardware::obc::AltitudeBelow>(obj.attr("alt_m").cast<double>());
  }
  if (tname == "AltitudeAbove") {
    return std::make_shared<hardware::obc::AltitudeAbove>(obj.attr("alt_m").cast<double>());
  }
  if (tname == "WheelSaturationBelow") {
    return std::make_shared<hardware::obc::WheelSaturationBelow>(
        obj.attr("fraction").cast<double>());
  }
  if (tname == "WheelSaturationAbove") {
    return std::make_shared<hardware::obc::WheelSaturationAbove>(
        obj.attr("fraction").cast<double>());
  }
  if (tname == "RateErrorBelow") {
    return std::make_shared<hardware::obc::RateErrorBelow>(obj.attr("threshold").cast<double>());
  }
  if (tname == "RateErrorAbove") {
    return std::make_shared<hardware::obc::RateErrorAbove>(obj.attr("threshold").cast<double>());
  }
  if (tname == "EstimatorValid") {
    return std::make_shared<hardware::obc::EstimatorValid>(obj.attr("negate").cast<bool>());
  }
  if (tname == "EstimatorFailed") {
    return std::make_shared<hardware::obc::EstimatorFailed>(obj.attr("negate").cast<bool>());
  }
  throw py::type_error("unsupported Trigger: " + tname);
}

// The OBC state machine with its modes, transitions and timeline.
std::shared_ptr<hardware::obc::StateMachine> extract_obc_sm(const py::object &obc_sm_obj,
                                                            const py::object &masks) {
  std::vector<hardware::obc::Mode> obc_modes;
  for (py::handle m : obc_sm_obj.attr("modes")) {
    obc_modes.push_back(extract_obc_mode(m, masks));
  }
  std::vector<hardware::obc::Transition> obc_trans;
  for (py::handle tr : obc_sm_obj.attr("transitions")) {
    const py::object trig_obj = tr.attr("trigger");
    const std::string tname =
        py::str(py::type::handle_of(trig_obj).attr("__name__")).cast<std::string>();
    std::shared_ptr<hardware::obc::Trigger> trig = extract_obc_trigger(trig_obj, masks);
    obc_trans.emplace_back(tr.attr("source").cast<std::string>(),
                           tr.attr("target").cast<std::string>(), std::move(trig),
                           tr.attr("priority").cast<int>());
  }
  return std::make_shared<hardware::obc::StateMachine>(
      obc_sm_obj.attr("initial").cast<std::string>(), std::move(obc_modes), std::move(obc_trans),
      extract_obc_timeline(obc_sm_obj.attr("timeline")));
}

// The fault monitors and safe mode of the OBC, or null when it has no FDIR.
std::shared_ptr<hardware::obc::FDIR> extract_fdir(const py::object &fdir_obj) {
  std::shared_ptr<hardware::obc::FDIR> native_fdir;
  if (!fdir_obj.is_none()) {
    std::vector<std::shared_ptr<hardware::obc::FDIRMonitor>> mons;
    for (py::handle mon : fdir_obj.attr("monitors")) {
      const std::string mname = py::str(py::type::of(mon).attr("__name__")).cast<std::string>();
      std::optional<std::string> tm;
      if (!mon.attr("target_mode").is_none())
        tm = mon.attr("target_mode").cast<std::string>();
      if (mname == "AngularRateMonitor") {
        mons.push_back(std::make_shared<hardware::obc::AngularRateMonitor>(
            mon.attr("max_rate").cast<double>(), mon.attr("name").cast<std::string>(), tm));
      } else if (mname == "WheelSaturationMonitor") {
        mons.push_back(std::make_shared<hardware::obc::WheelSaturationMonitor>(
            mon.attr("max_fraction").cast<double>(), mon.attr("name").cast<std::string>(), tm));
      } else if (mname == "ACEMonitor") {
        std::optional<std::vector<std::string>> modes;
        if (!mon.attr("modes").is_none())
          modes = mon.attr("modes").cast<std::vector<std::string>>();
        mons.push_back(std::make_shared<hardware::obc::ACEMonitor>(
            mon.attr("max_ace").cast<double>(), mon.attr("name").cast<std::string>(), tm,
            mon.attr("duration").cast<double>(), std::move(modes)));
      } else if (mname == "CovarianceMonitor") {
        mons.push_back(std::make_shared<hardware::obc::CovarianceMonitor>(
            mon.attr("max_trace").cast<double>(), mon.attr("name").cast<std::string>(), tm));
      } else {
        throw py::type_error("unsupported FDIRMonitor: " + mname);
      }
    }
    native_fdir = std::make_shared<hardware::obc::FDIR>(
        std::move(mons), fdir_obj.attr("safe_mode").cast<std::string>(),
        fdir_obj.attr("inhibit_adcs_timeline").cast<bool>());
  }
  return native_fdir;
}

// The whole OBC: state machine, FDIR, timeline and estimator failure policy.
std::shared_ptr<hardware::obc::OBCSubsystem> extract_obc_subsystem(const py::object &obc_obj,
                                                                   const py::object &masks) {
  const py::object obc_sm_obj = obc_obj.attr("state_machine");
  auto native_obc_sm = extract_obc_sm(obc_sm_obj, masks);
  const py::object fdir_obj = obc_obj.attr("fdir");
  auto native_fdir = extract_fdir(fdir_obj);
  return std::make_shared<hardware::obc::OBCSubsystem>(
      std::move(native_obc_sm), std::move(native_fdir), obc_obj.attr("N").cast<int>(),
      extract_obc_timeline(obc_obj.attr("timeline")),
      py::getattr(obc_obj, "estimator_failure", py::str("raise")).cast<std::string>(),
      py::getattr(obc_obj, "estimator_hold_ticks", py::int_(0)).cast<int>());
}

// Throw unless the model satellite lists the same devices as the satellite.
void check_model_devices(const omni::propagation::ModelSatellite *model,
                         const omni::propagation::Runtime &runtime,
                         const std::vector<hardware::Sensor> &sensors) {
  if (model &&
      !std::equal(model->sensors.begin(), model->sensors.end(), sensors.begin(), sensors.end(),
                  [](const auto &a, const auto &b) { return a.index() == b.index(); }))
    throw py::value_error("model satellite must list the same sensors as the satellite");
  if (model && (model->wheel_axes.rows() != runtime.wheel_axes.rows() ||
                model->wheel_inertias.size() != runtime.wheel_axes.rows() ||
                model->wheel_max_torque.size() != runtime.wheel_axes.rows() ||
                model->wheel_max_momentum.size() != runtime.wheel_axes.rows() ||
                model->mtq_axes.rows() != runtime.mtq_axes.rows() ||
                model->mtq_max_dipole.size() != runtime.mtq_axes.rows()))
    throw py::value_error("model satellite must list the same actuators as the satellite");
}

// Set the enable flag of each sensor. Returns the sensor type names.
std::vector<std::string> set_sensor_enabled(const std::vector<hardware::Sensor> &sensors,
                                            omni::propagation::ControlLoopContext &ctx) {
  std::vector<std::string> sensor_names;
  ctx.sensor_enabled.reserve(sensors.size());
  for (std::size_t i = 0; i < sensors.size(); ++i) {
    int code = -1;
    Eigen::Vector4d ori(1, 0, 0, 0);
    bool en = true;
    std::string tname;
    std::visit(
        [&](const auto &dev) {
          using T = std::decay_t<decltype(dev)>;
          en = dev.enabled;
          if constexpr (std::is_same_v<T, hardware::sensors::Gyroscope>) {
            code = hardware::SENSOR_GYROSCOPE;
            tname = "Gyroscope";
          } else if constexpr (std::is_same_v<T, hardware::sensors::Magnetometer>) {
            code = hardware::SENSOR_MAGNETOMETER;
            tname = "Magnetometer";
          } else if constexpr (std::is_same_v<T, hardware::sensors::AutonomousStarTracker>) {
            tname = "AutonomousStarTracker";
          } else if constexpr (std::is_same_v<T, hardware::sensors::CoarseSunSensor>) {
            tname = "CoarseSunSensor";
          } else if constexpr (std::is_same_v<T, hardware::sensors::FineSunSensor>) {
            tname = "FineSunSensor";
          } else if constexpr (std::is_same_v<T, hardware::sensors::FineEarthSensor>) {
            tname = "FineEarthSensor";
          } else if constexpr (std::is_same_v<T, hardware::sensors::GNSS>) {
            tname = "GNSS";
          } else if constexpr (std::is_same_v<T, hardware::sensors::Accelerometer>) {
            tname = "Accelerometer";
          }
          if constexpr (!std::is_same_v<T, hardware::sensors::GNSS> &&
                        !std::is_same_v<T, hardware::sensors::Accelerometer>) {
            for (int k = 0; k < 4; ++k)
              ori[k] = dev.orientation[k];
          }
        },
        sensors[i]);
    ctx.sensor_enabled.push_back(en);
    sensor_names.push_back(tname);
    if (code == hardware::SENSOR_GYROSCOPE || code == hardware::SENSOR_MAGNETOMETER) {
      // offset will be matched below
    }
  }
  return sensor_names;
}

// Set where each gyroscope and magnetometer reading is and how it is mounted.
// The mountings are those of the model satellite when there is one.
void set_sensor_config(const std::vector<hardware::Sensor> &sensors,
                       const omni::propagation::ModelSatellite *model,
                       omni::propagation::ControlLoopContext &ctx) {
  // Build ctrl_sensor_config matching SimulationSampler reading_layout_ offsets.
  // Masks index the whole plant sensor list. Keep a default (code -1)
  // entry for sensors the controller does not read.
  ctx.ctrl_sensor_config.resize(sensors.size());
  int total_off = 0;
  std::size_t sensor_i = 0;
  for (const auto &s : model ? model->sensors : sensors) {
    std::visit(
        [&](const auto &dev) {
          using T = std::decay_t<decltype(dev)>;
          int code = -1;
          int width = 0;
          if constexpr (std::is_same_v<T, hardware::sensors::Gyroscope>) {
            code = hardware::SENSOR_GYROSCOPE;
            width = hardware::sensor_width(code);
          } else if constexpr (std::is_same_v<T, hardware::sensors::Magnetometer>) {
            code = hardware::SENSOR_MAGNETOMETER;
            width = hardware::sensor_width(code);
          } else if constexpr (std::is_same_v<T, hardware::sensors::AutonomousStarTracker>) {
            width = hardware::sensor_width(hardware::SENSOR_AUTONOMOUS_STAR_TRACKER);
          } else if constexpr (std::is_same_v<T, hardware::sensors::CoarseSunSensor>) {
            width = hardware::sensor_width(hardware::SENSOR_COARSE_SUN_SENSOR);
          } else if constexpr (std::is_same_v<T, hardware::sensors::FineSunSensor>) {
            width = hardware::sensor_width(hardware::SENSOR_FINE_SUN_SENSOR);
          } else if constexpr (std::is_same_v<T, hardware::sensors::FineEarthSensor>) {
            width = hardware::sensor_width(hardware::SENSOR_FINE_EARTH_SENSOR);
          }
          if (width > 0) {
            if (code == hardware::SENSOR_GYROSCOPE || code == hardware::SENSOR_MAGNETOMETER) {
              auto &entry = ctx.ctrl_sensor_config[sensor_i];
              entry.code = code;
              entry.enabled = ctx.sensor_enabled[sensor_i];
              entry.offset = total_off;
              if constexpr (!std::is_same_v<T, hardware::sensors::GNSS> &&
                            !std::is_same_v<T, hardware::sensors::Accelerometer>) {
                for (int k = 0; k < 4; ++k)
                  entry.orientation[k] = dev.orientation[k];
              }
            }
            total_off += width;
          }
        },
        s);
    ++sensor_i;
  }
}

// Set the enable flags and limits of the wheels, magnetorquers and thrusters.
// Return the capacity assumed by the OBC. Physical saturation stays in runtime.
std::vector<double> set_actuators(const py::object &adcs, const omni::propagation::Runtime &runtime,
                                  const omni::propagation::ModelSatellite *model,
                                  omni::propagation::ControlLoopContext &ctx) {
  const auto &capacity = model ? model->wheel_max_momentum : runtime.wheel_max_momentum;
  std::vector<double> rw_max_momentum;
  for (Eigen::Index i = 0; i < capacity.size(); ++i)
    rw_max_momentum.push_back(capacity[i]);
  std::vector<double> rw_max_t;
  for (py::handle rw : adcs.attr("reaction_wheels")) {
    rw_max_t.push_back(rw.attr("max_torque").cast<double>());
    ctx.rw_enabled.push_back(py::hasattr(rw, "enabled") ? rw.attr("enabled").cast<bool>() : true);
  }
  ctx.base_wheel_max = Eigen::Map<const Eigen::VectorXd>(
      rw_max_t.data(), static_cast<Eigen::Index>(rw_max_t.size()));

  for (py::handle mtq : adcs.attr("magnetorquers")) {
    ctx.mtq_enabled.push_back(py::hasattr(mtq, "enabled") ? mtq.attr("enabled").cast<bool>()
                                                          : true);
  }
  if (model) {
    if ((model->wheel_max_torque.array() > ctx.base_wheel_max.array()).any())
      ctx.plant_wheel_max = ctx.base_wheel_max;
    if ((model->mtq_max_dipole.array() > runtime.mtq_max_dipole.array()).any())
      ctx.plant_mtq_max = runtime.mtq_max_dipole;
    ctx.base_wheel_max = model->wheel_max_torque;
  }
  ctx.base_mtq_max = model ? model->mtq_max_dipole : runtime.mtq_max_dipole;

  if (py::hasattr(adcs, "thrusters")) {
    for (py::handle thr : adcs.attr("thrusters")) {
      ctx.thruster_enabled.push_back(py::hasattr(thr, "enabled") &&
                                     thr.attr("enabled").cast<bool>());
    }
  }
  return rw_max_momentum;
}

// The canonical device names that the compiled masks are ordered by.
struct DeviceNames {
  std::vector<std::string> sensors;
  std::vector<std::string> wheels;
  std::vector<std::string> mtqs;
  std::vector<std::string> thrusters;
};

// Read the device names from the shared device mask resolver.
DeviceNames device_names(const py::object &masks) {
  auto mask_sensor_names = masks.attr("sensor_names").cast<std::vector<std::string>>();
  auto rw_names = masks.attr("reaction_wheel_names").cast<std::vector<std::string>>();
  auto mtq_names = masks.attr("magnetorquer_names").cast<std::vector<std::string>>();
  auto thruster_names = masks.attr("thruster_names").cast<std::vector<std::string>>();
  return {std::move(mask_sensor_names), std::move(rw_names), std::move(mtq_names),
          std::move(thruster_names)};
}

// Add the OBC goals to the ADCS goal table, which evaluates them, and renumber
// the goals in the OBC runtime to match.
void merge_obc_goals(const hardware::obc::GoalTable &obc_gt, hardware::GoalTable &goal_table,
                     hardware::obc::OBCRuntime &obc_rt) {
  if (obc_gt.objects.size() > 1) {
    std::vector<int> remap(obc_gt.objects.size(), 0);
    for (std::size_t i = 1; i < obc_gt.objects.size(); ++i) {
      remap[i] = goal_table.register_goal(obc_gt.objects[i]);
    }
    for (auto &g : obc_rt.state_adcs_goal)
      if (g >= 0)
        g = remap[static_cast<std::size_t>(g)];
    for (auto &g : obc_rt.tc_trans_goal)
      if (g >= 0)
        g = remap[static_cast<std::size_t>(g)];
    for (auto &g : obc_rt.fov_goal)
      if (g >= 0)
        g = remap[static_cast<std::size_t>(g)];
    for (auto &g : obc_rt.tc_goals)
      if (g >= 0)
        g = remap[static_cast<std::size_t>(g)];
  }
}

// Set up the OBC runtime and its work array, and add its goals to the ADCS.
void set_obc(const hardware::obc::OBCSubsystem &obc, const DeviceNames &devices,
             const std::vector<double> &rw_max_momentum, std::size_t member,
             hardware::GoalTable &goal_table, omni::propagation::ControlLoopContext &ctx) {

  std::map<std::string, int> adcs_mode_to_id;
  for (std::size_t i = 0; i < ctx.adcs_sm_rt.mode_names.size(); ++i) {
    adcs_mode_to_id[ctx.adcs_sm_rt.mode_names[i]] = static_cast<int>(i);
  }
  // Map OBC goals through ADCS GoalTable so ADCSSMRuntime can evaluate them!
  hardware::obc::GoalTable obc_gt;
  ctx.obc_rt =
      hardware::obc::prepare_obc(&obc, adcs_mode_to_id, &obc_gt, devices.sensors, devices.wheels,
                                 devices.mtqs, devices.thrusters, rw_max_momentum);
  merge_obc_goals(obc_gt, goal_table, ctx.obc_rt);
  ctx.adcs_sm_rt.goal_kinds = goal_table.kinds;
  ctx.adcs_sm_rt.goal_params = goal_table.params;
  ctx.adcs_sm_rt.goal_objects = goal_table.objects;
  ctx.adcs_sm_rt.goal_names = goal_table.names;

  attach_command_session(ctx.obc_rt, member);
  ctx.obc_work = hardware::obc::init_obc_work(ctx.obc_rt);
  ctx.obc_every = obc.N;
  ctx.recover_estimator = obc.estimator_failure != "raise";
  ctx.estimator_hold_ticks = obc.estimator_hold_ticks;
}

// Set up the control laws of the ADCS modes and the default controller.
void set_controllers(const py::object &adcs_ctrl_obj, const std::vector<std::string> &sensor_names,
                     const omni::propagation::Runtime &runtime,
                     const omni::propagation::ModelSatellite *model,
                     hardware::controllers::ControllerTable &ctrl_table,
                     omni::propagation::ControlLoopContext &ctx) {
  auto default_ctrl = extract_controller(adcs_ctrl_obj);
  ctx.default_ctrl_idx = ctrl_table.register_controller(default_ctrl);
  // The controllers assume the model satellite's inertia and actuators.
  omni::propagation::ModelSatellite assumed;
  if (model) {
    assumed = *model;
  } else {
    assumed.inertia = runtime.inertia;
    assumed.wheel_axes = runtime.wheel_axes;
    assumed.wheel_inertias = runtime.wheel_inertias;
    assumed.mtq_axes = runtime.mtq_axes;
    assumed.mtq_max_dipole = runtime.mtq_max_dipole;
  }
  if (!runtime.wheel_speed_sensors.empty())
    ctx.wheel_inertias = assumed.wheel_inertias;
  ctx.ctrl_rt = hardware::controllers::prepare_controllers(
      {}, sensor_names, assumed.mtq_axes, assumed.mtq_max_dipole, &ctrl_table,
      &assumed.wheel_axes, &ctx.base_wheel_max, &assumed.inertia,
      &assumed.inertia);
  hardware::controllers::validate_desaturation_targets(
      ctx.ctrl_rt, model ? model->wheel_max_momentum : runtime.wheel_max_momentum);
  // bus_inertia = inertia - sum(J_w * a_w a_w^T) for AttitudeController.
  ctx.ctrl_rt.bus_inertia = assumed.bus_inertia();
  ctx.ctrl_work = hardware::controllers::init_controller_work();
}

// Set what the goals need at run time: mu, the ephemeris and the field model.
// Loads an ephemeris into the runtime when a Sun goal or an OBC condition
// needs one and the environment has none.
void set_goal_runtime(double mu, omni::propagation::Runtime &runtime,
                      omni::propagation::ControlLoopContext &ctx) {
  ctx.goal_runtime.mu = mu;
  if (runtime.ephemeris) {
    ctx.goal_runtime.ephemeris = runtime.ephemeris.get();
  } else {
    bool need_eph = ctx.obc_rt.has_eclipse_cond || ctx.obc_rt.has_sun_cond;
    for (int k : ctx.adcs_sm_rt.goal_kinds) {
      if (k == hardware::GOAL_SUN) {
        need_eph = true;
        break;
      }
    }
    if (need_eph) {
      runtime.ephemeris = runtime.load_ephemeris();
      ctx.goal_runtime.ephemeris = runtime.ephemeris.get();
    }
  }
  ctx.goal_runtime.magnetic = goal_field_model(ctx.adcs_sm_rt.goal_kinds, runtime);
}

// Decode the shared wheel-speed configuration once, before releasing the GIL.
void set_wheel_sensors(const py::handle &prepared, omni::propagation::Runtime &runtime) {
  const auto source = py::getattr(prepared, "wheel_speed_config", py::none());
  if (source.is_none()) {
    const auto policy = py::getattr(prepared, "onboard_inputs", py::none());
    if (!policy.is_none() &&
        py::getattr(policy, "wheel_momentum", py::none()).equal(py::str("measured")) &&
        runtime.wheel_inertias.size())
      throw py::value_error("measured wheel momentum requires wheel speed sensors");
    return;
  }
  const auto rows = source.cast<Eigen::MatrixXd>();
  if (rows.cols() != 10 || rows.rows() != runtime.wheel_inertias.size())
    throw py::value_error("expected one wheel speed sensor per reaction wheel");
  for (Eigen::Index i = 0; i < rows.rows(); ++i) {
    const auto config = rows.row(i);
    if (config[0] != runtime.wheel_inertias[i])
      throw py::value_error("wheel speed sensor does not match its rotor inertia");
    runtime.wheel_speed_sensors.push_back({config[1] != 0.0, config[2], config[3], config[4],
                                           config[5], config[6], config[7], config[8], config[9]});
  }
}

// Build everything the control loop needs from the Python ADCS and OBC objects.
// The context stays inactive when there is nothing to control with.
omni::propagation::ControlLoopContext build_control_context(
    const py::object &adcs, const py::object &obc_obj, double mu,
    omni::propagation::Runtime &runtime, const std::vector<hardware::Sensor> &sensors,
    const omni::propagation::ModelSatellite *model = nullptr, std::size_t member = 0) {
  check_model_devices(model, runtime, sensors);
  omni::propagation::ControlLoopContext ctx;
  if (model) {
    for (const auto &sensor : model->sensors) {
      if (const auto *receiver = std::get_if<hardware::sensors::GNSS>(&sensor))
        ctx.gnss_model.push_back(receiver->noise_cholesky);
    }
  }
  const py::object adcs_sm_obj = adcs.attr("state_machine");
  const py::object adcs_ctrl_obj = adcs.attr("controller");
  const bool has_obc = !obc_obj.is_none() && !obc_obj.attr("state_machine").is_none();
  const bool has_sm = !adcs_sm_obj.is_none();
  const bool has_ctrl = !adcs_ctrl_obj.is_none();
  if (!has_obc && !has_sm && !has_ctrl) {
    return ctx;
  }
  ctx.active = true;

  const std::vector<std::string> sensor_names = set_sensor_enabled(sensors, ctx);
  set_sensor_config(sensors, model, ctx);
  const std::vector<double> rw_max_momentum = set_actuators(adcs, runtime, model, ctx);

  // Device keys in ADCS modes, OBC bindings and telecommands are resolved by
  // the shared Python layer, the same for every backend. An unknown key raises
  // there, before anything is integrated.
  const py::object masks =
      py::module_::import("GenADCS.backends.shared.device_masks").attr("DeviceMaskResolver")(adcs);
  const DeviceNames devices = device_names(masks);

  hardware::GoalTable goal_table;
  hardware::controllers::ControllerTable ctrl_table;

  std::shared_ptr<hardware::ADCSStateMachine> native_adcs_sm;
  if (has_sm) {
    native_adcs_sm = extract_adcs_sm(adcs_sm_obj, masks);
  }
  auto default_est = extract_default_estimator(adcs);
  ctx.adcs_sm_rt = hardware::prepare_adcs_sm(native_adcs_sm.get(), &goal_table, &ctrl_table,
                                             devices.sensors, devices.wheels, devices.mtqs,
                                             devices.thrusters, std::move(default_est));
  ctx.adcs_work = hardware::init_adcs_work(ctx.adcs_sm_rt);
  ctx.adcs_sm_every = (has_sm || has_obc) ? adcs.attr("N").cast<int>() : 0;

  if (has_obc) {
    const auto native_obc = extract_obc_subsystem(obc_obj, masks);
    set_obc(*native_obc, devices, rw_max_momentum, member, goal_table, ctx);
    ctx.obc_rt.reference_radius_m = runtime.radius;
  }
  set_controllers(adcs_ctrl_obj, sensor_names, runtime, model, ctrl_table, ctx);
  set_goal_runtime(mu, runtime, ctx);
  return ctx;
}

// The ADCS object's optional orbit estimator (a native C++ OrbitEstimator)
// and whether its estimate replaces the true orbit in the references.
std::pair<const hardware::estimator::orbit::OrbitEstimator *, bool>
orbit_option(const py::object &adcs) {
  if (!py::hasattr(adcs, "orbit_estimator"))
    return {nullptr, true};
  const py::object value = adcs.attr("orbit_estimator");
  const bool use = py::hasattr(adcs, "use_estimated_orbit")
                       ? adcs.attr("use_estimated_orbit").cast<bool>()
                       : true;
  if (value.is_none())
    return {nullptr, use};
  return {value.cast<const hardware::estimator::orbit::OrbitEstimator *>(), use};
}

/// Write progress text to Python's sys.stderr. The caller may have released the GIL.
/// A failed write must not stop the run; Ctrl-C during the write is raised at the next check.
void write_to_python_stderr(const std::string &text) {
  py::gil_scoped_acquire acquire;
  try {
    const py::object stream = py::module_::import("sys").attr("stderr");
    if (!stream.is_none()) {
      stream.attr("write")(text);
      stream.attr("flush")();
    }
  } catch (py::error_already_set &error) {
    if (error.matches(PyExc_KeyboardInterrupt)) {
      PyErr_SetInterrupt();
    }
  }
}

} // namespace

void bind_uncoupled(py::module_ &module) {
  omni::propagation::set_progress_writer(&write_to_python_stderr);
  const auto check_interrupted = omni::propagation::python_signal_check();
  module.def("set_interrupted", &omni::propagation::set_interrupted,
             py::arg("value"),
             "Set the stop flag checked by the native integration loops.");
  module.def(
      "simulate_uncoupled",
      [check_interrupted](
          const Eigen::VectorXd &initial, double mu, double initial_julian_date, double dt,
          double tf, int record_every, py::object runtime, py::object adcs, std::uint64_t seed,
          std::set<std::string> fields, const std::string &attitude_mode, bool progress,
          std::size_t progress_chunk_steps, py::object obc, bool ignore_thruster_force,
          py::object sgp4_tle, double sgp4_residual_s, py::object model_runtime,
          py::object model_adcs, py::object estimator_models) {
        if (progress_chunk_steps == 0)
          throw py::value_error("progress_chunk_steps must be positive");
        std::optional<omni::propagation::Sgp4Record> sgp4;
        if (!sgp4_tle.is_none()) {
          const auto lines = sgp4_tle.cast<std::pair<std::string, std::string>>();
          sgp4 = omni::propagation::tle_record(lines.first, lines.second);
          omni::propagation::throw_if_sgp4_error(sgp4->init_error);
        }
        auto native_runtime = omni::propagation::runtime_from_python(runtime);
        set_wheel_sensors(runtime, native_runtime);
        native_runtime.disturbance_seed = seed;
        std::vector<hardware::Sensor> sensors;
        for (py::handle sensor : adcs.attr("sensors"))
          sensors.push_back(as_sensor(sensor));
        const py::object estimator_object = adcs.attr("estimator");
        const auto *estimator = estimator_object.is_none() ? nullptr :
            estimator_object.cast<const hardware::estimator::AttitudeEstimator *>();
        const int sensor_every = adcs.attr("N").cast<int>();
        const auto orbit = orbit_option(adcs);
        const auto *orbit_estimator = orbit.first;
        const bool use_estimated_orbit = orbit.second;
        const auto model = model_from_python(model_runtime, model_adcs);
        auto ctrl_ctx = build_control_context(adcs, obc, mu, native_runtime,
                                              sensors,
                                              model ? &*model : nullptr);
        ctrl_ctx.estimator_models = estimator_models_from_python(estimator_models);
        return run_warned(native_runtime, [&] {
          py::gil_scoped_release release;
          return omni::propagation::simulate_uncoupled(initial, mu, initial_julian_date,
              dt, tf, record_every, native_runtime, std::move(sensors), estimator,
              sensor_every, seed, std::move(fields), attitude_mode,
              progress, progress_chunk_steps, &ctrl_ctx, ignore_thruster_force,
              sgp4 ? &*sgp4 : nullptr, orbit_estimator, use_estimated_orbit,
              check_interrupted, sgp4_residual_s);
        });
      }, py::arg("initial"), py::arg("mu"), py::arg("initial_julian_date"),
      py::arg("dt"), py::arg("tf"), py::arg("record_every"), py::arg("runtime"),
      py::arg("adcs"), py::arg("seed"), py::arg("fields"),
      py::arg("attitude_mode"),
      py::arg("progress") = false, py::arg("progress_chunk_steps") = 500,
      py::arg("obc") = py::none(), py::arg("ignore_thruster_force") = false,
      py::arg("sgp4_tle") = py::none(), py::arg("sgp4_residual_s") = 0.0,
      py::arg("model_runtime") = py::none(), py::arg("model_adcs") = py::none(),
      py::arg("estimator_models") = py::none(),
      "Run separate orbit and attitude propagation from UTC Julian date for tf seconds.");
  module.def(
      "simulate_coupled",
      [check_interrupted](const Eigen::VectorXd &initial, double initial_julian_date, double dt,
                          double tf, int record_every, py::object runtime, py::object adcs,
                          std::uint64_t seed, std::set<std::string> fields, bool adaptive,
                          double rtol, Eigen::VectorXd atol, double max_step, double min_step,
                          bool progress, std::size_t progress_chunk_steps, py::object obc,
                          py::object model_runtime, py::object model_adcs,
                          py::object estimator_models) {
        if (progress_chunk_steps == 0)
          throw py::value_error("progress_chunk_steps must be positive");
        auto native_runtime = omni::propagation::runtime_from_python(runtime);
        set_wheel_sensors(runtime, native_runtime);
        native_runtime.disturbance_seed = seed;
        std::vector<hardware::Sensor> sensors;
        for (py::handle sensor : adcs.attr("sensors"))
          sensors.push_back(as_sensor(sensor));
        const py::object estimator_object = adcs.attr("estimator");
        const auto *estimator = estimator_object.is_none() ? nullptr :
            estimator_object.cast<const hardware::estimator::AttitudeEstimator *>();
        const auto model = model_from_python(model_runtime, model_adcs);
        auto ctrl_ctx = build_control_context(adcs, obc, native_runtime.mu,
                                              native_runtime, sensors,
                                              model ? &*model : nullptr);
        ctrl_ctx.estimator_models = estimator_models_from_python(estimator_models);
        const int sensor_every = (sensors.empty() && native_runtime.wheel_speed_sensors.empty() &&
                                  estimator == nullptr && !ctrl_ctx.active)
                                     ? 0
                                     : adcs.attr("N").cast<int>();
        const auto orbit = orbit_option(adcs);
        const auto *orbit_estimator = orbit.first;
        const bool use_estimated_orbit = orbit.second;
        return run_warned(native_runtime, [&] {
          py::gil_scoped_release release;
          return omni::propagation::simulate_coupled(
              initial, initial_julian_date, dt, tf, record_every, native_runtime,
              std::move(sensors), estimator, sensor_every, seed, std::move(fields), adaptive, rtol,
              atol, max_step, min_step, progress, progress_chunk_steps, &ctrl_ctx,
              orbit_estimator, use_estimated_orbit, check_interrupted);
        });
      },
      py::arg("initial"), py::arg("initial_julian_date"), py::arg("dt"), py::arg("tf"),
      py::arg("record_every"), py::arg("runtime"), py::arg("adcs"), py::arg("seed"),
      py::arg("fields"), py::arg("adaptive"), py::arg("rtol"), py::arg("atol"), py::arg("max_step"),
      py::arg("min_step"), py::arg("progress") = false, py::arg("progress_chunk_steps") = 500,
      py::arg("obc") = py::none(), py::arg("model_runtime") = py::none(),
      py::arg("model_adcs") = py::none(),
      py::arg("estimator_models") = py::none(),
      "Run coupled orbit and attitude propagation from UTC Julian date for tf seconds.");
  module.def(
      "simulate_constellation_coupled",
      [check_interrupted](std::vector<Eigen::VectorXd> initials, double initial_julian_date,
                          double dt, double tf, int record_every, py::list runtimes, py::list adcss,
                          std::vector<std::uint64_t> seeds, std::set<std::string> fields,
                          bool progress, std::size_t progress_chunk_steps, py::list obcs,
                          py::list model_runtimes, py::list model_adcss, std::size_t threads) {
        if (progress_chunk_steps == 0)
          throw py::value_error("progress_chunk_steps must be positive");
        const std::size_t n_sats = initials.size();
        if ((model_runtimes.size() != 0 && model_runtimes.size() != n_sats) ||
            model_adcss.size() != model_runtimes.size())
          throw py::value_error("constellation argument lengths must match");
        if (runtimes.size() != n_sats || adcss.size() != n_sats ||
            seeds.size() != n_sats || obcs.size() != n_sats)
          throw py::value_error("constellation argument lengths must match");
        std::vector<omni::propagation::ConstellationMember> members;
        members.reserve(n_sats);
        auto ephemeris = std::make_shared<omni::propagation::EphemerisCache>();
        std::vector<std::unique_ptr<omni::propagation::ControlLoopContext>> ctrl_ctxs(n_sats);
        for (std::size_t i = 0; i < n_sats; ++i) {
          omni::propagation::ConstellationMember m;
          m.initial = std::move(initials[i]);
          m.runtime = omni::propagation::runtime_from_python(runtimes[i], ephemeris);
          set_wheel_sensors(runtimes[i], m.runtime);
          m.runtime.disturbance_seed = seeds[i];
          py::object adcs = py::reinterpret_borrow<py::object>(adcss[i]);
          py::object obc = py::reinterpret_borrow<py::object>(obcs[i]);
          for (py::handle sensor : adcs.attr("sensors"))
            m.sensors.push_back(as_sensor(sensor));
          const py::object estimator_object = adcs.attr("estimator");
          m.estimator = estimator_object.is_none() ? nullptr :
              estimator_object.cast<const hardware::estimator::AttitudeEstimator *>();
          // One model per member: its controller and its estimator assume it.
          const auto model =
              model_runtimes.size() == 0
                  ? std::nullopt
                  : model_from_python(
                        py::reinterpret_borrow<py::object>(model_runtimes[i]),
                        py::reinterpret_borrow<py::object>(model_adcss[i]));
          ctrl_ctxs[i] = std::make_unique<omni::propagation::ControlLoopContext>(
              build_control_context(adcs, obc, m.runtime.mu, m.runtime, m.sensors,
                                    model ? &*model : nullptr, i));
          if (model) {
            auto &models = ctrl_ctxs[i]->estimator_models;
            if (m.estimator)
              models.emplace(m.estimator, *model);
            for (const auto *est : ctrl_ctxs[i]->mode_estimators())
              if (est)
                models.emplace(est, *model);
          }
          m.ctrl_ctx = ctrl_ctxs[i].get();
          m.sensor_every = (m.sensors.empty() && m.runtime.wheel_speed_sensors.empty() &&
                            m.estimator == nullptr && !m.ctrl_ctx->active)
                               ? 0
                               : adcs.attr("N").cast<int>();
          m.seed = seeds[i];
          std::tie(m.orbit_estimator, m.use_estimated_orbit) = orbit_option(adcs);
          members.push_back(std::move(m));
        }
        const auto warn_all = [&] {
          for (const auto &member : members)
            warn_first_skip(member.runtime);
        };
        std::vector<omni::propagation::SeparateSimulation> results;
        try {
          py::gil_scoped_release release;
          results = omni::propagation::simulate_constellation_coupled(
              members, initial_julian_date, dt, tf, record_every, std::move(fields), progress,
              progress_chunk_steps, check_interrupted, threads);
        } catch (...) {
          for (const auto &member : members)
            warn_first_skip_best_effort(member.runtime);
          throw;
        }
        warn_all();
        return results;
      },
      py::arg("initials"), py::arg("initial_julian_date"), py::arg("dt"), py::arg("tf"),
      py::arg("record_every"), py::arg("runtimes"), py::arg("adcss"), py::arg("seeds"),
      py::arg("fields"), py::arg("progress") = false, py::arg("progress_chunk_steps") = 500,
      py::arg("obcs") = py::list(), py::arg("model_runtimes") = py::list(),
      py::arg("model_adcss") = py::list(), py::arg("threads") = 1,
      "Propagate coupled states from initial_julian_date (UTC) for tf seconds at dt-second steps.");
  module.def(
      "integrate_separate_reference",
      [check_interrupted](const Eigen::VectorXd &initial, double mu, double initial_julian_date,
                          double dt, double tf, int record_every, const std::string &mode,
                          bool progress, std::size_t progress_chunk_steps) {
        if (progress_chunk_steps == 0)
          throw py::value_error("progress_chunk_steps must be positive");
        std::size_t completed = 0;
        const auto started = std::chrono::steady_clock::now();
        omni::propagation::SeparateProgress update;
        if (progress)
          update = [&](std::size_t count) {
            completed += count;
            if (completed % progress_chunk_steps == 0 ||
                omni::propagation::time_reached(completed * dt, tf)) {
              const double seconds =
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
              omni::propagation::write_progress_line("Running C++ (native)", completed,
                                                     omni::propagation::step_count(tf, dt),
                                                     seconds);
            }
          };
        py::gil_scoped_release release;
        auto result = omni::propagation::integrate_separate_reference(
            initial, mu, initial_julian_date, dt, tf, record_every, mode, update,
            check_interrupted);
        if (progress)
          omni::propagation::write_progress("\n");
        return result;
      },
      py::arg("initial"), py::arg("mu"), py::arg("initial_julian_date"), py::arg("dt"),
      py::arg("tf"), py::arg("record_every"), py::arg("mode"), py::arg("progress") = false,
      py::arg("progress_chunk_steps") = 500,
      "Propagate orbit with a prescribed attitude for tf seconds from UTC Julian date.");
  module.def(
      "integrate_separate_rk4",
      [check_interrupted](const Eigen::VectorXd &initial, double mu, double initial_julian_date,
                          double dt, double tf, int record_every, py::object runtime, bool progress,
                          py::object progress_callback, std::size_t progress_chunk_steps) {
        if (progress_chunk_steps == 0)
          throw py::value_error("progress_chunk_steps must be positive");
        auto rt = omni::propagation::runtime_from_python(runtime);
        auto result = omni::propagation::integrate_separate_rk4(
            initial, mu, initial_julian_date, dt, tf, record_every, rt, {}, nullptr, 1, nullptr,
            check_interrupted);
        // Notify Python only after the native integration has completed.
        if (progress && !progress_callback.is_none())
          progress_callback(omni::propagation::step_count(tf, dt));
        return result;
      },
      py::arg("initial"), py::arg("mu"), py::arg("initial_julian_date"), py::arg("dt"),
      py::arg("tf"), py::arg("record_every"), py::arg("runtime"), py::arg("progress") = false,
      py::arg("progress_callback") = py::none(), py::arg("progress_chunk_steps") = 500,
      "Propagate orbit and RK4 attitude separately over tf seconds from UTC Julian date.");
  module.def(
      "recorded_rows",
      [](const Eigen::VectorXd &times, double dt, int every) {
        const auto rows = omni::propagation::recorded_rows(times, dt, every);
        return py::array_t<Eigen::Index>(rows.size(), rows.data());
      },
      py::arg("times_s"), py::arg("dt"), py::arg("every"),
      "Select row indices on the recording grid from elapsed times and dt in seconds.");
}
