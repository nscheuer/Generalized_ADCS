#include "attitude_solver.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;

void bind_attitude_solver(py::module_ &m) {
  py::class_<omni::solver::AttitudeSolver>(m, "_AttitudeSolver",
                                           "Native attitude solver for split-mode simulation; it "
                                           "holds the step size.")
      .def(py::init<double>(), py::arg("dt"),
           "Create the solver with the attitude step dt in seconds.")
      .def_property_readonly("dt", &omni::solver::AttitudeSolver::dt);
}
