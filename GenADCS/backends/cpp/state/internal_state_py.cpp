#include "python_conversions_py.hpp"

#include <cstddef>

using namespace omni::state_bindings;

void bind_internal_state(py::module_ &m) {
  py::class_<InternalState>(m, "InternalState",
                            "Internal actuator state: the angular momentum of each reaction "
                            "wheel.")
      .def(py::init([](py::object v) { return InternalState(variable(v, "wheel_momentum")); }),
           py::arg("wheel_momentum") = py::list(),
           "Create the state from wheel_momentum, a finite 1D array with one reaction-wheel "
           "angular momentum per wheel in N m s. The default is no wheels.")
      .def_property(
          "wheel_momentum",
          [](const InternalState &s) {
            auto momentum = to_array(s.wheel_momentum);
            momentum.attr("setflags")(false);
            return momentum;
          },
          [](InternalState &s, py::object v) { s = InternalState(variable(v, "wheel_momentum")); },
          "Read-only momenta in N m s. Assign the complete vector to replace them.")
      .def_static(
          "from_python",
          [](py::object s) {
            return InternalState(variable(s.attr("wheel_momentum"), "wheel_momentum"));
          },
          py::arg("state"),
          "Create the native state from the wheel_momentum (N m s) of a Python-backend "
          "InternalState.")
      .def(
          "to_python", [](const InternalState &s) { return to_python(s); },
          "Return a Python-backend InternalState with the same wheel momenta (N m s).");

  py::class_<WheelMomentumState, InternalState>(
      m, "WheelMomentumState",
      "Internal state initialized with one angular momentum per reaction wheel.")
      .def(py::init([](py::object subsystem, py::object momentum, py::object speed) {
             if (!subsystem.is_none() && !momentum.is_none()) {
               throw py::value_error(
                   "provide subsystem or wheel_momentum, not both");
             }
             if (!speed.is_none() && subsystem.is_none()) {
               throw py::value_error("wheel_speed requires a subsystem");
             }
             if (!subsystem.is_none()) {
               py::list wheels(subsystem.attr("reaction_wheels"));
               Eigen::VectorXd speeds;
               if (!speed.is_none()) {
                 speeds = variable(speed, "wheel_speed");
                 if (static_cast<std::size_t>(speeds.size()) != wheels.size()) {
                   throw py::value_error(
                       "wheel_speed must have one value per reaction wheel");
                 }
               }
               // Copy legacy momentum unless explicit speeds override it.
               py::list values;
               for (std::size_t i = 0; i < wheels.size(); ++i) {
                 py::handle wheel = wheels[i];
                 if (speed.is_none() && py::hasattr(wheel, "h")) {
                   values.append(wheel.attr("h").cast<double>());
                 } else {
                   const double inertia =
                       wheel.attr("rotational_inertia").cast<double>();
                   const auto index = static_cast<Eigen::Index>(i);
                   values.append(speed.is_none() ? 0.0 : inertia * speeds[index]);
                 }
               }
               momentum = values;
             }
             return WheelMomentumState(variable(
                 momentum.is_none() ? py::list() : momentum, "wheel_momentum"));
           }),
           py::arg("subsystem") = py::none(), py::kw_only(),
           py::arg("wheel_momentum") = py::none(),
           py::arg("wheel_speed") = py::none(),
           "Create the state from a subsystem or from wheel_momentum in N m s, not both. With a "
           "subsystem, each wheel's stored h is copied if present and the wheel starts at rest "
           "otherwise. wheel_speed (rad/s, one value per wheel, needs a subsystem) takes "
           "precedence and gives rotational_inertia times speed for each wheel.")
      .def_static(
          "from_python",
          [](py::object s) {
            return WheelMomentumState(variable(s.attr("wheel_momentum"), "wheel_momentum"));
          },
          py::arg("state"),
          "Create the native state from the wheel_momentum (N m s) of a Python-backend "
          "state.")
      .def(
          "to_python",
          [](const WheelMomentumState &s) {
            return python_states().attr("WheelMomentumState")(py::arg("wheel_momentum") =
                                                                  to_array(s.wheel_momentum));
          },
          "Return a Python-backend WheelMomentumState with the same wheel momenta (N m s).");
}
