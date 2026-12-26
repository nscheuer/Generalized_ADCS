#include "python_conversions_py.hpp"
using namespace omni::state_bindings;

void bind_attitude_state(py::module_ &m) {
  py::class_<AttitudeState>(m, "AttitudeState",
                            "Attitude state: orientation quaternion and body angular velocity.")
      .def(py::init([](py::object orientation, py::object rates) {
             return AttitudeState(
                 fixed<4>(orientation_value(orientation), "orientation"),
                 fixed<3>(rates, "rates"));
           }),
           py::arg("orientation"), py::arg("rates"),
           "Create an attitude state. orientation is the scalar-first Hamilton quaternion (w, x, "
           "y, z) from GCRF to body axes, finite and nonzero; a rotation object with "
           "hamilton_components is also accepted. rates is the body angular velocity relative to "
           "GCRF, in body axes (rad/s).")
      .def_property(
          "orientation",
          [](const AttitudeState &s) { return to_array(s.orientation); },
          [](AttitudeState &s, py::object v) {
            s = AttitudeState(fixed<4>(v, "orientation"), s.rates);
          })
      .def_property(
          "rates", [](const AttitudeState &s) { return to_array(s.rates); },
          [](AttitudeState &s, py::object v) {
            s.rates = fixed<3>(v, "rates");
          })
      .def_property_readonly(
          "quaternion_array",
          [](const AttitudeState &s) { return to_array(s.quaternion_array()); })
      .def_static("from_python", &attitude_from_python, py::arg("state"),
                  "Create the native state from a Python-backend AttitudeState; orientation and "
                  "rates are copied.")
      .def(
          "to_python", [](const AttitudeState &s) { return to_python(s); },
          "Return a Python-backend AttitudeState with the same orientation and rates.");
}
