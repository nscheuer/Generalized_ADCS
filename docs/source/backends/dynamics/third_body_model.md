# Third-Body Model

The lunisolar third-body model computes the differential gravitational perturbation acceleration (and force) due to the Sun and Moon in the central body's inertial frame.

## Mathematical Model

For each perturbing body $k \in \{\text{Sun}, \text{Moon}\}$ with inertial position $\mathbf{r}_{k,i}$ and gravitational parameter $\mu_k$, let $\mathbf{d}_{k,i} = \mathbf{r}_{k,i} - \mathbf{r}_i$ be the spacecraft-to-body vector. Accounting for both the direct attraction on the spacecraft and the indirect acceleration of the central body origin, the total third-body acceleration is:

$$
\mathbf{a}_i = \sum_{k \in \{\text{Sun}, \text{Moon}\}} \mu_k \left( \frac{\mathbf{r}_{k,i} - \mathbf{r}_i}{\|\mathbf{r}_{k,i} - \mathbf{r}_i\|_2^3} - \frac{\mathbf{r}_{k,i}}{\|\mathbf{r}_{k,i}\|_2^3} \right)
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.dynamics.third_body_model.lunisolar
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::dynamics

.. cpp:function:: V lunisolar(const V &p, const V &sun, const V &moon, double sun_mu, double moon_mu)

   Compute combined solar and lunar third-body acceleration in inertial coordinates [m/s^2].
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub fn lunisolar_acceleration_native(position_i: [f64; 3], sun_position_i: [f64; 3], moon_position_i: [f64; 3], sun_mu: f64, moon_mu: f64) -> Result<[f64; 3], &'static str>

   Compute the combined solar and lunar third-body acceleration in the central body's inertial frame [m/s^2].

   :field position_i: Spacecraft inertial position [m].
   :field sun_position_i: Sun inertial position [m].
   :field moon_position_i: Moon inertial position [m].
   :field sun_mu: Solar gravitational parameter [m^3/s^2].
   :field moon_mu: Lunar gravitational parameter [m^3/s^2].
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Lunisolar <../python_reference/dynamics/third_body_model/lunisolar>
```

<!-- Python module pages: generated end -->
