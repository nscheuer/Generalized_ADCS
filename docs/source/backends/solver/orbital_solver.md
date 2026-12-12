# Orbital Solver

The orbital solver wraps an orbital propagator (Keplerian or SGP4) for split-mode simulation with a positive finite time step $\Delta t > 0$. SGP4 carries its own WGS-72 gravity and B\* drag, so with it the split solver rejects zonal, SRP, third-body and thrust forces and uses a drag force or torque model only as the B\* source (see [Orbital Propagators](../propagation/orbital_propagators.md)).

## Mathematical Model

The split-mode orbit is unperturbed two-body motion in inertial coordinates. The spacecraft position $\mathbf{r} \in \mathbb{R}^3$ and velocity $\mathbf{v} = \dot{\mathbf{r}} \in \mathbb{R}^3$ obey central-body gravity only (with gravitational parameter $\mu$ and radius $r = \|\mathbf{r}\|_2$):

$$
\ddot{\mathbf{r}} = -\frac{\mu}{r^3}\mathbf{r}
$$

Each step of size $\Delta t$ is the analytic universal-variable solution of this equation (see {doc}`/backends/propagation/orbital_propagators`), not a numerical integration, so its error does not depend on $\Delta t$.

There is no perturbing acceleration in split mode. `simulate()` raises a `ValueError` on every backend when a split `Solver` is given zonal gravity terms, a drag, SRP, or third-body force model, or a thruster with non-zero thrust. Force models are rejected whenever they are configured: whether they act depends on the run, so nothing confirms in advance that they stay zero, and their attitude effects come from the separate torque models, which are accepted. Thrusters can be accepted with `Solver(..., ignore_thruster_force=True)`: their torque acts on the attitude, their net force is not applied to the orbit, and `simulate()` warns once (see {doc}`/backends/solver/solver`). Use a `CoupledSolver` to apply forces to the orbit.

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
