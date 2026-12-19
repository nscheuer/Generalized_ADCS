#include "state_machine.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace hw = omni::hardware;

namespace {

std::shared_ptr<hw::estimator::AttitudeEstimator>
mode_estimator(const py::object &value) {
  using Estimator = hw::estimator::AttitudeEstimator;
  if (value.is_none()) {
    return nullptr;
  }
  if (!py::isinstance<Estimator>(value)) {
    throw py::type_error(
        "ADCSMode estimator must be an AttitudeEstimator instance");
  }
  // Python owns the estimator. Retain that owner across native mode copies,
  // including the copies in ADCSStateMachine, until the last one is released.
  auto release = [owner = value](Estimator *) mutable {
    py::gil_scoped_acquire gil;
    owner = py::object();
  };
  return {value.cast<Estimator *>(), std::move(release)};
}

hw::DeviceMaskSpec parse_device_mask(const py::object &obj) {
  hw::DeviceMaskSpec spec;
  if (obj.is_none()) {
    return spec;
  }
  py::dict d = obj.cast<py::dict>();
  for (auto item : d) {
    spec[py::str(item.first).cast<std::string>()] = item.second.cast<bool>();
  }
  return spec;
}

std::vector<hw::ADCSTimelineEntry> parse_adcs_timeline(const py::object &obj) {
  std::vector<hw::ADCSTimelineEntry> out;
  if (obj.is_none()) {
    return out;
  }
  for (py::handle item : obj) {
    py::tuple tup = item.cast<py::tuple>();
    if (tup.size() != 2) {
      throw std::invalid_argument(
          "ADCS timeline entries must be (time, mode_or_goal)");
    }
    const double t = tup[0].cast<double>();
    if (py::isinstance<py::str>(tup[1])) {
      out.emplace_back(t, tup[1].cast<std::string>());
    } else if (py::isinstance<hw::goals::Goal>(tup[1])) {
      out.emplace_back(t, tup[1].cast<std::shared_ptr<hw::goals::Goal>>());
    } else {
      throw std::invalid_argument(
          "ADCS timeline target must be a mode name or Goal");
    }
  }
  return out;
}

} // namespace

void bind_adcs_state_machine(py::module_ &module) {
  py::class_<hw::ADCSMode>(
      module, "ADCSMode",
      "One ADCS operating mode: a goal, a controller, an optional estimator and device switches.")
      .def(py::init([](std::string name, std::shared_ptr<hw::goals::Goal> goal,
                       const py::object &controller, const py::object &estimator,
                       bool reset_estimator, const py::object &sensors,
                       const py::object &actuators) {
             std::shared_ptr<hw::controllers::Controller> ctrl;
             if (controller.is_none()) {
               ctrl = std::make_shared<hw::controllers::NoController>();
             } else if (py::isinstance<hw::controllers::Controller>(
                            controller)) {
               ctrl = controller
                          .cast<std::shared_ptr<hw::controllers::Controller>>();
             } else {
               throw py::type_error("ADCSMode controller must be a Controller "
                                    "instance");
             }
             return hw::ADCSMode(std::move(name), std::move(goal),
                                 std::move(ctrl), parse_device_mask(sensors),
                                 parse_device_mask(actuators),
                                 mode_estimator(estimator), reset_estimator);
           }),
           py::arg("name"), py::arg("goal") = nullptr, py::arg("controller") = nullptr,
           py::arg("estimator") = py::none(), py::arg("reset_estimator") = false,
           py::arg("sensors") = py::none(), py::arg("actuators") = py::none(),
           "Create a mode with a nonempty name. goal defaults to NoGoal and controller to "
           "NoController. estimator, when given, is the attitude estimator of this mode; with "
           "reset_estimator true it starts from its own prior when the mode is entered. sensors "
           "and actuators map a device key (for example a device name or a class name) to True "
           "(switch on) or False (switch off); devices that are not named keep their state. "
           "MagSpin with a QuaternionGoal raises ValueError.")
      .def_readonly("name", &hw::ADCSMode::name)
      .def_readonly("goal", &hw::ADCSMode::goal)
      .def_readonly("controller", &hw::ADCSMode::controller)
      .def_property_readonly("estimator", [](const hw::ADCSMode &mode) {
        return mode.estimator.get();
      })
      .def_readonly("reset_estimator", &hw::ADCSMode::reset_estimator)
      .def_property_readonly("sensors", [](const hw::ADCSMode &mode) {
        return py::module_::import("GenADCS.backends.shared.mission")
            .attr("freeze_mapping")(mode.sensors);
      })
      .def_property_readonly("actuators", [](const hw::ADCSMode &mode) {
        return py::module_::import("GenADCS.backends.shared.mission")
            .attr("freeze_mapping")(mode.actuators);
      });

  py::class_<hw::ADCSStateMachine, std::shared_ptr<hw::ADCSStateMachine>>(
      module, "ADCSStateMachine",
      "ADCS state machine of one spacecraft: a set of ADCSMode entries, the initial mode and an "
      "optional timeline.")
      .def(py::init([](std::string initial, std::vector<hw::ADCSMode> modes,
                       const py::object &timeline) {
             return std::make_shared<hw::ADCSStateMachine>(
                 std::move(initial), std::move(modes),
                 parse_adcs_timeline(timeline));
           }),
           py::arg("initial"), py::arg("modes"), py::arg("timeline") = py::none(),
           "Create the state machine. initial names one of modes, whose names must be unique. "
           "timeline is an optional sequence of (time, target) pairs, with time in elapsed "
           "seconds (finite, not negative) and target a mode name or a Goal.")
      .def_readonly("initial", &hw::ADCSStateMachine::initial)
      .def_property_readonly("modes", [](const hw::ADCSStateMachine &self) {
        return py::tuple(py::cast(self.modes));
      })
      .def_property_readonly("timeline", [](const hw::ADCSStateMachine &self) {
        return py::tuple(py::cast(self.timeline));
      });
}
