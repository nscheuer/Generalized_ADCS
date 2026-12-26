#include "coupled_dop853_propagator.hpp"
#include "coupled_rk4_propagator.hpp"
#include "runtime_python_py.hpp"
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace omni::propagation;
void bind_coupled_dop853_propagator(py::module_ &m) {
  m.def("dop853_attempt", [](Vector y, Vector f, double jd, double h,
                             py::object runtime, double rtol, Vector atol) {
    auto r = runtime_from_python(runtime);
    return dop853_attempt(y, f, jd, h, r, rtol, atol);
  },
        py::arg("y"), py::arg("f"), py::arg("jd"), py::arg("h"), py::arg("runtime"),
        py::arg("rtol"), py::arg("atol"),
        "Try a step of h seconds from UTC Julian date jd. Return state, derivative and error norm.");
}
