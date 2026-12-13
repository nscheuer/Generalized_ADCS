#include <pybind11/pybind11.h>

namespace py = pybind11;

void bind_keplerian_orbit_propagator(py::module_ &);
void bind_sgp4_orbit_propagator(py::module_ &);
void bind_rk4_attitude_propagator(py::module_ &);
void bind_reference_attitude_propagator(py::module_ &);
void bind_uncoupled(py::module_ &);

PYBIND11_MODULE(_separate, module) {
  bind_keplerian_orbit_propagator(module);
  bind_sgp4_orbit_propagator(module);
  bind_rk4_attitude_propagator(module);
  bind_reference_attitude_propagator(module);
  bind_uncoupled(module);
}
