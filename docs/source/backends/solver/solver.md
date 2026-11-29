# Top-Level Solver

The top-level solver validates the simulation composition and enforces consistency between the selected propagators:

$$\text{mode} = \begin{cases} \text{Coupled} & \text{if } \texttt{coupled} \neq \emptyset \text{ and } \texttt{orbital} = \texttt{attitude} = \emptyset, \\ \text{Split} & \text{if } \texttt{coupled} = \emptyset \text{ and } \texttt{orbital} \neq \emptyset, \, \texttt{attitude} \neq \emptyset. \end{cases}$$

In split mode, both propagators must share the same time step $\Delta t_{\text{orb}} = \Delta t_{\text{att}}$ and the final time must satisfy $0 \le t_f < \infty$.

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

   .. cpp:function:: BasicSolver(Dynamics dynamics_value, std::optional<Orbital> orbital_value, std::optional<Attitude> attitude_value, std::optional<Coupled> coupled_value, std::optional<double> final_time = std::nullopt, bool show_progress = true, int chunk_steps = 500)

      Construct and validate a BasicSolver in either coupled or split mode.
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
```

:::

::::
