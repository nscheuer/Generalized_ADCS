# Solver

The `solver` domain provides the top-level simulation solver composition and wrappers around orbital, attitude, and coupled propagators.

A simulation can be configured in one of two mutually exclusive modes:

1. **Split mode**: separate `OrbitalSolver` and `AttitudeSolver` instances with matching time steps $\Delta t_{\text{orb}} = \Delta t_{\text{att}}$ and a finite nonnegative final time $t_f \ge 0$.
2. **Coupled mode**: a single `CoupledSolver` that jointly integrates orbital and attitude dynamics.

```{toctree}
:maxdepth: 1

solver
attitude_solver
orbital_solver
coupled_solver
```
