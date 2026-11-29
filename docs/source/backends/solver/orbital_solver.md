# Orbital Solver

The orbital solver wraps an orbital propagator (e.g., Keplerian or SGP4) for split-mode simulation with a positive finite time step $\Delta t > 0$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.solver.orbital_solver
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::solver

.. cpp:struct:: template <typename Propagator> OrbitalSolver

   Native solver that owns an orbital propagator and forwards its propagation API.

   .. cpp:function:: explicit OrbitalSolver(Propagator value)

      Construct an OrbitalSolver owning the given propagator.

   .. cpp:function:: auto dt() const

      Return the propagator time step in seconds.

   .. cpp:function:: template <typename... Args> decltype(auto) step(Args &&...args) const

      Advance the orbital state by one step.

   .. cpp:function:: template <typename... Args> decltype(auto) integrate(Args &&...args) const

      Integrate the orbital state over a trajectory.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct OrbitalSolverConfig

   Validated timestep configuration for an orbital solver.

   :field dt: Positive finite time step in seconds (:type:`f64`).

.. describe:: fn OrbitalSolverConfig::new(dt: f64) -> Result<Self, String>

   Validate and construct an orbital solver configuration with a positive finite time step.
```

:::

::::
