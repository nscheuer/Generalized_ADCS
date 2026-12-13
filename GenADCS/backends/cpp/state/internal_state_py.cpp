#include "python_conversions.hpp"

#include <cstddef>

using namespace omni::state_bindings;

void bind_internal_state(py::module_ &m) {
  py::class_<InternalState>(m, "InternalState")
      .def(py::init([](py::object v) {
             return InternalState(variable(v, "wheel_momentum"));
           }),
           py::arg("wheel_momentum") = py::list())
      .def_property(
          "wheel_momentum",
          [](const InternalState &s) { return to_array(s.wheel_momentum); },
          [](InternalState &s, py::object v) {
            s = InternalState(variable(v, "wheel_momentum"));
          })
      .def_static("from_python",
                  [](py::object s) {
                    return InternalState(
                        variable(s.attr("wheel_momentum"), "wheel_momentum"));
                  })
      .def("to_python", [](const InternalState &s) { return to_python(s); });

  py::class_<WheelMomentumState, InternalState>(m, "WheelMomentumState")
      .def(py::init([](py::object subsystem, py::object momentum,
                       py::object speed) {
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
           py::arg("wheel_speed") = py::none())
      .def_static("from_python",
                  [](py::object s) {
                    return WheelMomentumState(
                        variable(s.attr("wheel_momentum"), "wheel_momentum"));
                  })
      .def("to_python", [](const WheelMomentumState &s) {
        return python_states().attr("WheelMomentumState")(
            py::arg("wheel_momentum") = to_array(s.wheel_momentum));
      });
}
