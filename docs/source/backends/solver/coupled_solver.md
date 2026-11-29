# Coupled Solver

The coupled solver wraps a joint orbit-attitude propagator (e.g., RK4 or DOP853) and advances the full state $\mathbf{x}(t)$ over $[0, t_f]$ with $0 \le t_f < \infty$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.solver.coupled_solver
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::solver

.. cpp:struct:: template <typename Propagator> CoupledSolver

   Native solver that owns a coupled orbit-attitude propagator.

   .. cpp:function:: CoupledSolver(Propagator propagator_value, double final_time, bool show_progress = true, int chunk_steps = 500)

      Construct and validate a CoupledSolver.

   .. cpp:function:: auto dt() const

      Return the propagator time step in seconds.

   .. cpp:function:: template <typename State, typename Satellite, typename Environment, typename Dynamics> decltype(auto) step(State &&state, Satellite &&satellite, Environment &&environment, Dynamics &&dynamics) const

      Advance the coupled orbit and attitude by one propagator step.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct CoupledSolverConfig

   Rust-native configuration for coupled propagation.

   :field final_time: Finite nonnegative final simulation time in seconds (:type:`f64`).
   :field progress: Whether to display progress updates (:type:`bool`).
   :field progress_chunk_steps: Number of steps between progress updates (:type:`usize`).

.. describe:: fn CoupledSolverConfig::new(final_time: f64, progress: bool, progress_chunk_steps: usize) -> Result<Self, String>

   Validate and construct a coupled solver configuration.
```

:::

::::
