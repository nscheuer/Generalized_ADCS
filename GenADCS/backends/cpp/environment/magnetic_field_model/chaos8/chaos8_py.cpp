#include "atmosphere/atmospheric_model.hpp"
#include "environment.hpp"
#include "gravity/j_gravity_model.hpp"
#include "native_models.hpp"
#include "planetary_body/planetary_body.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <array>
#include <string>
#include <utility>

namespace py = pybind11;
namespace env = omni::environment;

void bind_magnetic_field_model_chaos8_chaos8(py::module_ &module) {
  py::class_<env::CHAOS8, env::MagneticFieldModel, std::shared_ptr<env::CHAOS8>>(
      module, "CHAOS8",
      "CHAOS-8.7 geomagnetic field model: the time-dependent "
      "core field of degrees 1 to 20 and, optionally, the "
      "static field of degrees 21 to 185.")
      .def(py::init<bool>(), py::arg("include_static") = true,
           "Load the bundled CHAOS-8.7 coefficients. include_static adds the static field of "
           "degrees 21 to 185 to the core field.")
      .def_property("include_static", &env::CHAOS8::include_static,
                    [](env::CHAOS8 &, bool) {
                      throw py::attribute_error(
                          "include_static is read-only after construction");
                    })
      .def("field", &env::CHAOS8::field, py::arg("position_inertial_m"), py::arg("epoch_jd"),
           "Return the magnetic field in GCRF axes (tesla) at a GCRF position (m) and a Julian "
           "date (UTC). Same as field_inertial_tesla.")
      .def("field_inertial_tesla", &env::CHAOS8::field_inertial_tesla,
           py::arg("position_inertial_m"), py::arg("epoch_jd"),
           "Return the magnetic field in GCRF axes (tesla) at a GCRF position (m) and a Julian "
           "date (UTC).");
}
