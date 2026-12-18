#pragma once
#include "_coupled_dynamics.hpp"
#include "integrate.hpp"
#include "../../environment/star_catalogue/star_catalogue_py.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../hardware/ADCS_subsystem/runtime_codes.hpp"

namespace omni::propagation {
/// Signal check for the native loops. It raises KeyboardInterrupt when the
/// cooperative flag is set (Monte Carlo) or when Python has a pending signal
/// such as Ctrl-C. Python is polled at most every 50 ms per thread, so the
/// loops do not take the GIL on every check.
inline SignalCheck python_signal_check() {
  return [] {
    if (interrupted()) {
      pybind11::gil_scoped_acquire acquire;
      PyErr_SetString(PyExc_KeyboardInterrupt, "simulation interrupted");
      throw pybind11::error_already_set();
    }
    thread_local auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::milliseconds(50)) return;
    last = now;
    pybind11::gil_scoped_acquire acquire;
    if (PyErr_CheckSignals() != 0) throw pybind11::error_already_set();
  };
}
inline Runtime runtime_from_python(
    const pybind11::object &p,
    std::shared_ptr<EphemerisCache> constellation_ephemeris = {}) {
  Runtime r;
  r.report_first_skip = [](std::size_t sensor, double time) {
    pybind11::gil_scoped_acquire acquire;
    pybind11::module_::import("GenADCS.backends.shared.skipped_updates")
        .attr("warn_first_skip")(sensor, time);
  };
  const auto inputs = pybind11::getattr(p, "onboard_inputs", pybind11::none());
  if (!inputs.is_none()) {
    r.onboard_inputs = OnboardInputs{
        inputs.attr("attitude").cast<std::string>() == "ideal",
        inputs.attr("angular_rate").cast<std::string>() == "ideal",
        inputs.attr("orbit").cast<std::string>() == "ideal",
        inputs.attr("on_missing").cast<std::string>() == "inhibit",
        pybind11::getattr(p, "onboard_member", pybind11::int_(0)).cast<std::size_t>()};
  }
  r.mu = p.attr("mu").cast<double>();
  r.radius = p.attr("radius").cast<double>();
  r.mass = p.attr("mass").cast<double>();
  r.inertia = p.attr("inertia").cast<Eigen::Matrix3d>();
  r.inverse_inertia = p.attr("inverse_inertia").cast<Eigen::Matrix3d>();
  r.inverse_bus_inertia = p.attr("inverse_bus_inertia").cast<Eigen::Matrix3d>();
  const auto stars = pybind11::getattr(p, "star_catalogue", pybind11::none());
  if (!stars.is_none()) {
    r.star_catalogue = omni::environment::python::star_catalogue_from_python(stars);
  }
  r.zonals = p.attr("zonals").cast<Vector>();
  r.areas = p.attr("areas").cast<Vector>();
  r.drag_coefficients = p.attr("drag_coefficients").cast<Vector>();
  r.wheel_inertias = p.attr("wheel_inertias").cast<Vector>();
  r.wheel_commands = p.attr("wheel_commands").cast<Vector>();
  r.wheel_max_momentum = p.attr("wheel_max_momentum").cast<Vector>();
  r.mtq_axes = p.attr("mtq_axes").cast<Eigen::MatrixXd>();
  r.mtq_max_dipole = p.attr("mtq_max_dipole").cast<Vector>();
  r.dipole_commands = p.attr("dipole_commands").cast<Vector>();
  r.normals = p.attr("normals").cast<Eigen::MatrixXd>();
  r.arms = p.attr("arms").cast<Eigen::MatrixXd>();
  r.optical_coefficients =
      p.attr("optical_coefficients").cast<Eigen::MatrixXd>();
  r.wheel_axes = p.attr("wheel_axes").cast<Eigen::MatrixXd>();
  r.dipole = p.attr("dipole").cast<Eigen::Vector3d>();
  r.drag_force = p.attr("drag_force").cast<bool>();
  r.drag_torque = p.attr("drag_torque").cast<bool>();
  if (pybind11::hasattr(p, "sentman_parameters")) {
    r.sentman_force = p.attr("sentman_force").cast<bool>();
    r.sentman_torque = p.attr("sentman_torque").cast<bool>();
    const Vector values = p.attr("sentman_parameters").cast<Vector>();
    if (values.size() != 4) {
      throw pybind11::value_error("sentman_parameters must have 4 values");
    }
    r.sentman = {values[0], values[1], values[2], values[3]};
    if (r.sentman_force || r.sentman_torque) {
      try {
        omni::dynamics::validate_sentman_parameters(r.sentman);
      } catch (const std::invalid_argument &error) {
        throw pybind11::value_error(error.what());
      }
    }
  }
  r.srp_force = p.attr("srp_force").cast<bool>();
  r.srp_torque = p.attr("srp_torque").cast<bool>();
  r.gravity_gradient = p.attr("gravity_gradient").cast<bool>();
  r.residual_dipole = p.attr("residual_dipole").cast<bool>();
  r.third_body = p.attr("third_body").cast<bool>();
  r.magnetic_include_static = p.attr("magnetic_include_static").cast<bool>();
  r.magnetic_kind = p.attr("magnetic_kind").cast<int>();
  if (pybind11::hasattr(p, "atmosphere_kind")) {
    r.atmosphere_kind = p.attr("atmosphere_kind").cast<int>();
    if (r.atmosphere_kind == hardware::ATMOSPHERE_SMAD) {
      try {
        r.smad = std::make_shared<const omni::environment::SMADAtmosphere>(
            p.attr("atmosphere_altitude_km").cast<Vector>(),
            p.attr("atmosphere_density").cast<Vector>());
      } catch (const std::invalid_argument &error) {
        throw pybind11::value_error(error.what());
      }
    }
  }
  if (pybind11::hasattr(p, "thruster_axes")) {
    r.thruster_axes = p.attr("thruster_axes").cast<Eigen::MatrixXd>();
    r.thruster_arms = p.attr("thruster_arms").cast<Eigen::MatrixXd>();
    r.thruster_thrust = p.attr("thruster_thrust").cast<Vector>();
    r.thruster_enabled = p.attr("thruster_enabled").cast<std::vector<bool>>();
  }
  if (pybind11::hasattr(p, "sw_pinned")) {
    const auto pinned = p.attr("sw_pinned").cast<std::vector<double>>();
    const auto fallback = p.attr("sw_fallback").cast<std::vector<double>>();
    if (pinned.size() != 3 || fallback.size() != 3) {
      throw std::invalid_argument("sw_pinned and sw_fallback need three values");
    }
    std::copy(pinned.begin(), pinned.end(), r.space_weather.pinned.begin());
    std::copy(fallback.begin(), fallback.end(),
              r.space_weather.fallback.begin());
    auto f107 = p.attr("sw_f107").cast<std::vector<double>>();
    if (!f107.empty()) {
      r.space_weather.record = std::make_shared<omni::environment::SpaceWeather>(
          p.attr("sw_start_jd").cast<double>(), std::move(f107),
          p.attr("sw_f107a").cast<std::vector<double>>(),
          p.attr("sw_ap").cast<std::vector<double>>());
    }
  }
  if (pybind11::hasattr(p, "disturbance_factors")) {
    r.disturbance_torque_nominal =
        p.attr("disturbance_torque_nominal").cast<Eigen::Vector3d>();
    r.disturbance_force_nominal =
        p.attr("disturbance_force_nominal").cast<Eigen::Vector3d>();
    const auto factors =
        p.attr("disturbance_factors").attr("tolist")().cast<std::vector<std::vector<std::vector<double>>>>();
    r.disturbance_profiles =
        p.attr("disturbance_profiles").cast<std::vector<Eigen::Matrix3d>>();
    const auto arms = p.attr("disturbance_arms").attr("tolist")().cast<std::vector<std::vector<double>>>();
    r.disturbance_is_force = p.attr("disturbance_is_force").attr("tolist")().cast<std::vector<bool>>();
    r.disturbance_streams = p.attr("disturbance_streams").attr("tolist")().cast<std::vector<std::uint32_t>>();
    if (arms.size() != factors.size() ||
        (!r.disturbance_profiles.empty() && r.disturbance_profiles.size() != factors.size()) ||
        r.disturbance_is_force.size() != factors.size() ||
        r.disturbance_streams.size() != factors.size())
      throw std::invalid_argument("body disturbance arrays must have matching lengths");
    for (std::size_t k = 0; k < factors.size(); ++k) {
      Eigen::Matrix3d factor;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          factor(i, j) = factors[k].at(i).at(j);
      r.disturbance_factors.push_back(factor);
      r.disturbance_arms.emplace_back(arms.at(k).at(0), arms.at(k).at(1), arms.at(k).at(2));
    }
    r.body_fixed_force = p.attr("body_fixed_force").cast<bool>();
    r.disturbance_torque_b = r.disturbance_torque_nominal;
    r.disturbance_force_b = r.disturbance_force_nominal;
  }
  if (pybind11::hasattr(p, "disturbance_seed")) {
    r.disturbance_seed = p.attr("disturbance_seed").cast<std::uint64_t>();
  }
  if (pybind11::hasattr(p, "ephemeris_path"))
    r.ephemeris_path = p.attr("ephemeris_path").cast<std::filesystem::path>();
  r.constellation_ephemeris = std::move(constellation_ephemeris);
  r.initialize_models();
  return r;
}
} // namespace omni::propagation
