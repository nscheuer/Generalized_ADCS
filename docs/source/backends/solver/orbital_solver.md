# Orbital Solver

The orbital solver wraps an orbital propagator (Keplerian or SGP4) for split-mode simulation with a positive finite time step $\Delta t > 0$. SGP4 carries its own WGS-72 gravity and B\* drag, so with it the split solver rejects zonal, SRP, third-body and thrust forces and uses a drag force or torque model only as the B\* source (see [Orbital Propagators](../propagation/orbital_propagators.md)).

## Mathematical Model

For perturbed two-body orbital motion in inertial coordinates, Cowell's method integrates the spacecraft position $\mathbf{r} \in \mathbb{R}^3$ and velocity $\mathbf{v} = \dot{\mathbf{r}} \in \mathbb{R}^3$ directly under central-body gravity (with gravitational parameter $\mu$ and radius $r = \|\mathbf{r}\|_2$) and perturbing accelerations $\mathbf{a}_{\text{pert}}$:

$$
\ddot{\mathbf{r}} = -\frac{\mu}{r^3}\mathbf{r} + \mathbf{a}_{\text{pert}}
$$

In first-order state-space form $\mathbf{y} = [\mathbf{r}^T, \mathbf{v}^T]^T$ with $\dot{\mathbf{y}} = \mathbf{g}(t, \mathbf{y}) = [\mathbf{v}^T,\, (-\frac{\mu}{r^3}\mathbf{r} + \mathbf{a}_{\text{pert}})^T]^T$, a fixed-step 4th-order Runge-Kutta (RK4) step of size $\Delta t$ computes:

$$
\begin{aligned}
\mathbf{k}_1 &= \mathbf{g}(t_n, \mathbf{y}_n), \\
\mathbf{k}_2 &= \mathbf{g}\!\left(t_n + \frac{\Delta t}{2},\, \mathbf{y}_n + \frac{\Delta t}{2}\mathbf{k}_1\right), \\
\mathbf{k}_3 &= \mathbf{g}\!\left(t_n + \frac{\Delta t}{2},\, \mathbf{y}_n + \frac{\Delta t}{2}\mathbf{k}_2\right), \\
\mathbf{k}_4 &= \mathbf{g}(t_n + \Delta t,\, \mathbf{y}_n + \Delta t\,\mathbf{k}_3), \\
\mathbf{y}_{n+1} &= \mathbf{y}_n + \frac{\Delta t}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right)
\end{aligned}
$$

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
