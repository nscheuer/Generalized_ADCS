# Orbital Propagators

Orbital propagators advance the inertial position $\mathbf{r} \in \mathbb{R}^3$ and velocity $\mathbf{v} \in \mathbb{R}^3$ under two-body Keplerian motion (or SGP4/SDP4 TLE propagation).

## Mathematical Model

Under two-body Keplerian motion with gravitational parameter $\mu$:

$$\ddot{\mathbf{r}} = -\frac{\mu}{\|\mathbf{r}\|^3}\mathbf{r}.$$

Using the universal variable $\chi$ and Stumpff functions $C(z), S(z)$ with $z = \alpha \chi^2$ and $\alpha = \frac{2}{\|\mathbf{r}_0\|} - \frac{\|\mathbf{v}_0\|^2}{\mu}$, Kepler's equation is solved via Newton-Raphson iteration, and Lagrange $f, g, \dot{f}, \dot{g}$ coefficients advance $(\mathbf{r}_0, \mathbf{v}_0) \mapsto (\mathbf{r}, \mathbf{v})$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.propagation.orbital_propagators.keplerian_orbital_propagator
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.propagation.orbital_propagators.sgp4_orbital_propagator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::propagation

.. cpp:function:: Eigen::Vector3d keplerian_position_velocity_step(const Eigen::Vector3d &position, const Eigen::Vector3d &velocity, double mu, double dt, Eigen::Vector3d &next_velocity)

   Advance inertial position and velocity by one Keplerian universal-variable step.

.. cpp:class:: KeplerianOrbitPropagator

   Two-body Keplerian orbital propagator using universal variables.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: fn keplerian_step_native(position: [f64; 3], velocity: [f64; 3], mu: f64, dt: f64) -> Result<([f64; 3], [f64; 3]), String>

   Advance inertial position and velocity by ``dt`` seconds under two-body Keplerian motion.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Keplerian Orbital Propagator <../python_reference/propagation/orbital_propagators/keplerian_orbital_propagator>
Sgp4 Orbital Propagator <../python_reference/propagation/orbital_propagators/sgp4_orbital_propagator>
```

<!-- Python module pages: generated end -->
