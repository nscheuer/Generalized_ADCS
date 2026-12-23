#include "coupled_dop853_propagator.hpp"
#include "coupled_rk4_propagator.hpp"
#include "runtime_python_py.hpp"
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace omni::propagation;
void bind__coupled_dynamics(py::module_ &m) {
  m.def("derivative", [](Vector y, double jd, py::object runtime) {
    auto r = runtime_from_python(runtime);
    return derivative(y, jd, r);
  },
        py::arg("y"), py::arg("jd"), py::arg("runtime"),
        "Return coupled state rates per second at UTC Julian date jd.");
  m.def("project", [](Vector y, py::object runtime) {
    auto r = runtime_from_python(runtime);
    project(y, r);
    return y;
  },
        py::arg("y"), py::arg("runtime"),
        "Enforce wheel momentum limits (N m s) and adjust the body rate (rad/s).");
}
