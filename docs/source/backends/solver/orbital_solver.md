# Orbital Solver

The orbital solver wraps a Keplerian or SGP4 propagator for split simulation
with a finite time step $\Delta t > 0$. The choice determines how the orbit
responds to drag.

## Mathematical Model

### Keplerian orbit

The Keplerian propagator describes unperturbed two-body motion in inertial coordinates. The spacecraft position $\mathbf{r} \in \mathbb{R}^3$ and velocity $\mathbf{v} = \dot{\mathbf{r}} \in \mathbb{R}^3$ obey central-body gravity only (with gravitational parameter $\mu$ and radius $r = \|\mathbf{r}\|_2$):

$$
\ddot{\mathbf{r}} = -\frac{\mu}{r^3}\mathbf{r}
$$

Each step evaluates the universal-variable solution of this equation.
A Keplerian orbit rejects a drag force model.

### SGP4 orbit

SGP4 uses its own WGS-72 gravity and drag model. When fitting a two-line
element set, a projected-area drag force or torque model can supply B\*.
See [orbital propagators](../propagation/orbital_propagators.md) for the
fit and the use of a supplied element set.

## Forces in split mode

Both paths reject additional nonzero zonal gravity terms, solar radiation
pressure forces and third-body forces. Use a `CoupledSolver` to integrate
these forces or a separate drag force. The [thruster opt-in](solver.md)
allows attitude control while leaving the orbit unaffected by thrust.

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
