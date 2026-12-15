# Top-Level Solver

The top-level solver validates the simulation composition and enforces consistency between the selected propagators:

$$\text{mode} = \begin{cases} \text{Coupled} & \text{if } \texttt{coupled} \neq \emptyset \text{ and } \texttt{orbital} = \texttt{attitude} = \emptyset, \\ \text{Split} & \text{if } \texttt{coupled} = \emptyset \text{ and } \texttt{orbital} \neq \emptyset, \, \texttt{attitude} \neq \emptyset. \end{cases}$$

In split mode, both propagators must share the same time step $\Delta t_{\text{orb}} = \Delta t_{\text{att}}$ and the final time must satisfy $0 \le t_f < \infty$.

## Choosing a fixed RK4 step

Compare runs at a step, half that step and a quarter step over the same duration. Keep the control and sensor periods fixed and compare states at matching times. For torque-free motion, check the inertial angular momentum vector. For a two-body orbit, check orbital energy and position. A unit quaternion alone does not show that an integration step resolves the motion. Reduce the step until the differences are small enough for your application.

## Thrusters on the split solver

The split orbit is two-body only (see {doc}`/backends/solver/orbital_solver`), so by default `simulate()` raises a `ValueError` when a split solver meets a thruster with non-zero thrust. Thrusters used for attitude control can be run anyway with the opt-in `Solver(orbital=..., attitude=..., tf=..., ignore_thruster_force=True)`, which has the same name and default (`False`) in the Python, C++ and Rust backends:

- each thruster's torque $\boldsymbol{\tau} = \sum_i \mathbf{r}_i \times F_i \hat{\mathbf{a}}_i$ about the centre of mass acts on the attitude, exactly as on the coupled solver;
- the net thruster force $\sum_i F_i \hat{\mathbf{a}}_i$ is not applied to the orbit, which stays the thruster-free two-body orbit;
- `simulate()` emits one `ThrusterForceIgnoredWarning` (a `UserWarning`, importable from `GenADCS.backends.shared.split_solver`) before the run.

The opt-in covers thrusters only. Zonal gravity terms and drag, SRP and third-body force models are still rejected whenever they are configured, because whether they act depends on the run (the atmosphere, the trajectory), so nothing confirms in advance that they stay zero. Their attitude effects come from the separate torque models, which the split solver applies. Setting `ignore_thruster_force=True` together with `coupled=` raises `ValueError`; the coupled solver applies the thruster force.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.solver.solver
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::solver

.. cpp:struct:: template <typename Dynamics, typename Orbital, typename Attitude, typename Coupled> BasicSolver

   Top-level simulation solver configuration supporting coupled or split propagation.

   .. cpp:function:: BasicSolver(Dynamics dynamics_value, std::optional<Orbital> orbital_value, std::optional<Attitude> attitude_value, std::optional<Coupled> coupled_value, std::optional<double> final_time = std::nullopt, bool show_progress = true, int chunk_steps = 500, bool ignore_thruster_force_value = false)

      Construct and validate a BasicSolver in either coupled or split mode.

   .. cpp:member:: bool ignore_thruster_force

      Split mode only: apply thruster torque to the attitude and leave the thruster force out of the two-body orbit instead of rejecting thrusters.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: enum SolverMode

   Solver composition selected by the caller (``Split`` or ``Coupled``).

.. describe:: struct SolverConfig

   Rust-native validation and description of a solver composition.

   :field mode: Selected :type:`SolverMode`.

.. describe:: fn SolverConfig::new(has_coupled: bool, has_orbital: bool, has_attitude: bool) -> Result<Self, String>

   Validate and construct a solver composition from the selected components.

.. describe:: class Solver(dynamics=None, orbital=None, attitude=None, coupled=None, tf=None, progress=True, progress_chunk_steps=500, ignore_thruster_force=False)

   PyO3 solver configuration. ``ignore_thruster_force`` is passed to the native split loop.
```

:::

::::
