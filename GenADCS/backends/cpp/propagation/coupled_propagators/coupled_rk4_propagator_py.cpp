#include "coupled_dop853_propagator.hpp"
#include "coupled_rk4_propagator.hpp"
#include "runtime_python_py.hpp"
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace omni::propagation;
void bind_coupled_rk4_propagator(py::module_ &m) {
  m.def("rk4_step", [](Vector y, double jd, double dt, py::object runtime) {
    auto r = runtime_from_python(runtime);
    // A single step holds the draw of step 0, like integrate over one step.
    refresh_body_disturbances(r, 0);
    return rk4_step(y, jd, dt, r);
  },
        py::arg("y"), py::arg("jd"), py::arg("dt"), py::arg("runtime"),
        "Advance the coupled state by dt seconds from UTC Julian date jd.");
}
