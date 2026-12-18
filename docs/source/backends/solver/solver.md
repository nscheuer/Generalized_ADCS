# Top-Level Solver

The top-level solver validates the simulation composition and enforces consistency between the selected propagators:

$$\text{mode} = \begin{cases} \text{Coupled} & \text{if } \texttt{coupled} \neq \emptyset \text{ and } \texttt{orbital} = \texttt{attitude} = \emptyset, \\ \text{Split} & \text{if } \texttt{coupled} = \emptyset \text{ and } \texttt{orbital} \neq \emptyset, \, \texttt{attitude} \neq \emptyset. \end{cases}$$

In split mode, both propagators must share the same time step $\Delta t_{\text{orb}} = \Delta t_{\text{att}}$ and the final time must satisfy $0 \le t_f < \infty$.

## Thrusters on the split solver

The [split solver](orbital_solver.md) follows a Keplerian or SGP4 orbit.
Neither propagator applies thrust to the orbit. By default, `simulate()`
raises `ValueError` if a thruster can deliver positive thrust after bias,
even when initially disabled. To apply thruster torque without changing the orbit, pass
`Solver(orbital=..., attitude=..., tf=..., ignore_thruster_force=True)`.

No built-in controller commands the thrusters. Their enable flags determine
which thrusters fire.

- With RK4 attitude propagation, thrusters contribute torque
  $\boldsymbol{\tau} = \sum_i \mathbf{r}_i \times F_i \hat{\mathbf{a}}_i$
  about the centre of mass. With prescribed attitude, the selected
  reference sets the pointing regardless of torque.
- The orbit follows the selected propagator without the net thruster force.
- For nonzero thrust, `simulate()` emits one `ThrusterForceIgnoredWarning`
  (a `UserWarning` in `GenADCS.backends.shared.split_solver`) before the run.

The opt-in applies only to thrusters. Use a `CoupledSolver` to integrate the
net force. Combining `ignore_thruster_force=True` with `coupled=` raises
`ValueError`.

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

      In split mode, apply thruster torque during RK4 attitude propagation and omit thruster force from the Keplerian or SGP4 orbit.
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
