#include "python_conversions_py.hpp"
using namespace omni::state_bindings;

void bind_state(py::module_ &m) {
  py::class_<State>(m, "State",
                    "Spacecraft state: attitude, orbit and internal (wheel momentum) states.")
      .def(py::init<AttitudeState, OrbitalState, InternalState>(), py::arg("attitude"),
           py::arg("orbit"), py::arg("internal") = InternalState{},
           "Create a state from an AttitudeState, an OrbitalState and an optional InternalState. "
           "The default internal state has no wheels.")
      .def_readwrite("attitude", &State::attitude)
      .def_readwrite("orbit", &State::orbit)
      .def_readwrite("internal", &State::internal)
      .def("to_record", &state_record, py::arg("wheel_count") = py::none(),
           "Return a one-element structured NumPy array with the fields quaternion (unit, "
           "scalar-first, GCRF to body), rates (rad/s), position (m), velocity (m/s) and momentum "
           "(N m s). wheel_count, when given, must equal the number of wheel momenta.")
      .def_static("from_record", &from_record, py::arg("record"), py::arg("julian_date"),
                  py::arg("ephemeris") = py::none(),
                  "Create a state from a record or one-element array made by to_record, at "
                  "julian_date (UTC), with an optional ephemeris model.")
      .def_static(
          "from_python",
          [](py::object s) {
            return State(attitude_from_python(s.attr("attitude")),
                         orbital_from_python(s.attr("orbit")),
                         InternalState(variable(s.attr("internal").attr("wheel_momentum"),
                                                "wheel_momentum")));
          },
          py::arg("state"), "Create the native state from a Python-backend State.")
      .def(
          "to_python",
          [](const State &s) {
            return python_states().attr("State")(to_python(s.attitude), to_python(s.orbit),
                                                 to_python(s.internal));
          },
          "Return a Python-backend State with the same attitude, orbit and internal states.");
}
