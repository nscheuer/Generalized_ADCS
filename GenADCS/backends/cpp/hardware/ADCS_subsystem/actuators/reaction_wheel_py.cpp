#include "magnetorquer.hpp"
#include "reaction_wheel.hpp"

#include <cmath>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace hardware = omni::hardware;

namespace {
struct BoundReactionWheel {
  hardware::ReactionWheel native;
  py::object position, orientation, misalignment, speed_sensor;
  std::optional<std::string> name;

  BoundReactionWheel(hardware::ReactionWheel value, py::object p, py::object o, py::object m,
                     py::object sensor, std::optional<std::string> n)
      : native(std::move(value)), position(std::move(p)), orientation(std::move(o)),
        misalignment(std::move(m)), speed_sensor(std::move(sensor)), name(std::move(n)) {}
};

py::object owned_speed_sensor(const py::object &sensor) {
  if (sensor.is_none())
    return py::none();
  return py::module_::import("GenADCS.backends.shared.wheel_speed")
      .attr("owned_speed_sensor")(sensor);
}

void require_positive(double value, const char *name) {
  if (!std::isfinite(value) || value <= 0.0) {
    throw py::value_error(std::string(name) + " must be finite and positive");
  }
}

bool same(const py::object &left, const py::object &right) {
  return py::module_::import("numpy").attr("array_equal")(left, right).cast<bool>();
}
} // namespace

void bind_reaction_wheel(py::module_ &module) {
  py::class_<BoundReactionWheel>(module, "ReactionWheel",
                                 "Reaction wheel with a spin axis fixed in the body.")
      .def(py::init([](py::handle position, py::handle orientation, double rotational_inertia,
                       double max_torque, double max_momentum, py::object misalignment,
                       double noise, double bias, bool enabled, std::optional<std::string> name,
                       py::object speed_sensor) {
             if (misalignment.is_none()) {
               misalignment = py::make_tuple(0.0, 0.0, 0.0);
             }
             auto native = hardware::ReactionWheel({}, {}, rotational_inertia, max_torque,
                                                   max_momentum, {}, noise, bias, enabled);
             return BoundReactionWheel(
                 std::move(native), py::reinterpret_borrow<py::object>(position),
                 py::reinterpret_borrow<py::object>(orientation), misalignment,
                 owned_speed_sensor(speed_sensor), std::move(name));
           }),
           py::arg("position"), py::arg("orientation"), py::arg("rotational_inertia"),
           py::arg("max_torque"), py::arg("max_momentum"), py::arg("misalignment") = py::none(),
           py::arg("noise") = 0.0, py::arg("bias") = 0.0, py::arg("enabled") = true,
           py::arg("name") = std::nullopt, py::arg("speed_sensor") = py::none(),
           "Create a wheel at body-frame position (m). orientation is the spin direction in body "
           "axes (finite and nonzero). rotational_inertia is the rotor inertia about that axis in "
           "kg m^2, max_torque the torque limit in N m and max_momentum the limit on stored rotor "
           "momentum in N m s. misalignment is not modelled: simulation setup rejects a nonzero "
           "value. To simulate a tilted wheel, set the tilted orientation on the real satellite "
           "and keep the nominal axis in the model satellite. "
           "speed_sensor optionally measures rotor speed in rad/s.")
      .def_property(
          "speed_sensor", [](const BoundReactionWheel &self) { return self.speed_sensor; },
          [](BoundReactionWheel &self, const py::object &value) {
            self.speed_sensor = owned_speed_sensor(value);
          })
      .def_readwrite("name", &BoundReactionWheel::name)
      .def_readwrite("position", &BoundReactionWheel::position)
      .def_readwrite("orientation", &BoundReactionWheel::orientation)
      .def_property(
          "rotational_inertia",
          [](const BoundReactionWheel &self) { return self.native.rotational_inertia; },
          [](BoundReactionWheel &self, double value) {
            require_positive(value, "rotational_inertia");
            self.native.rotational_inertia = value;
          })
      .def_property(
          "max_torque", [](const BoundReactionWheel &self) { return self.native.max_torque; },
          [](BoundReactionWheel &self, double value) {
            require_positive(value, "max_torque");
            self.native.max_torque = value;
          })
      .def_property(
          "max_momentum", [](const BoundReactionWheel &self) { return self.native.max_momentum; },
          [](BoundReactionWheel &self, double value) {
            require_positive(value, "max_momentum");
            self.native.max_momentum = value;
          })
      .def_readwrite("misalignment", &BoundReactionWheel::misalignment)
      .def_property(
          "noise", [](const BoundReactionWheel &self) { return self.native.noise; },
          [](BoundReactionWheel &self, double value) {
            if (!std::isfinite(value) || value < 0.0) {
              throw py::value_error("noise must be finite and nonnegative");
            }
            self.native.noise = value;
          })
      .def_property(
          "bias", [](const BoundReactionWheel &self) { return self.native.bias; },
          [](BoundReactionWheel &self, double value) {
            if (!std::isfinite(value)) {
              throw py::value_error("bias must be finite");
            }
            self.native.bias = value;
          })
      .def_property(
          "enabled", [](const BoundReactionWheel &self) { return self.native.enabled; },
          [](BoundReactionWheel &self, bool value) { self.native.enabled = value; })
      .def("__eq__", [](const BoundReactionWheel &left, const BoundReactionWheel &right) {
        return same(left.position, right.position) && same(left.orientation, right.orientation) &&
               (left.native.rotational_inertia == right.native.rotational_inertia) &&
               (left.native.max_torque == right.native.max_torque) &&
               (left.native.max_momentum == right.native.max_momentum) &&
               same(left.misalignment, right.misalignment) &&
               (left.native.noise == right.native.noise) &&
               (left.native.bias == right.native.bias) &&
               (left.native.enabled == right.native.enabled) &&
               left.speed_sensor.equal(right.speed_sensor);
      });
  module.def(
      "reaction_wheel_axis",
      [](py::handle orientation) {
        auto array = py::array_t < double,
             py::array::c_style | py::array::forcecast > ::ensure(orientation);
        if (!array || array.size() != 3) {
          throw py::value_error("reaction wheel orientation must be a nonzero finite vector");
        }
        const double *values = array.data();
        return hardware::reaction_wheel_axis({{values[0], values[1], values[2]}});
      },
      py::arg("orientation"),
      "Return the unit spin axis in body axes for a wheel orientation. Raises ValueError "
      "for a zero or non-finite vector.");
}
