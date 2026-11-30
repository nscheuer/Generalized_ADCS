# Solver

The `solver` domain provides the top-level simulation solver composition and wrappers around orbital, attitude, and coupled propagators.

A simulation can be configured in one of two mutually exclusive modes:

1. **Split mode**: separate `OrbitalSolver` and `AttitudeSolver` instances with matching time steps $\Delta t_{\text{orb}} = \Delta t_{\text{att}}$ and a finite nonnegative final time $t_f \ge 0$.
2. **Coupled mode**: a single `CoupledSolver` that jointly integrates orbital and attitude dynamics.

```{image} /_static/diagrams/solvers_propagators-light.svg
:class: only-light
:alt: Solver holds either a CoupledSolver with a coupled RK4 or DOP853 propagator, or an OrbitalSolver and an AttitudeSolver with their propagators.
```

```{image} /_static/diagrams/solvers_propagators-dark.svg
:class: only-dark
:alt: Solver holds either a CoupledSolver with a coupled RK4 or DOP853 propagator, or an OrbitalSolver and an AttitudeSolver with their propagators.
```

For a walkthrough with a runnable comparison, see {doc}`/learning_genadcs/solvers_and_propagators`.

```{toctree}
:maxdepth: 1

solver
attitude_solver
orbital_solver
coupled_solver
```
