# Gravity-Gradient Model

The static gravity-gradient model computes the torque exerted on a rigid spacecraft by a central gravitational field.

## Mathematical Model

Given spacecraft inertial position $\mathbf{r}_i$ with radius $r = \|\mathbf{r}_i\|_2 > 0$, central body gravitational parameter $\mu$, and body-frame inertia tensor $I_b$, let $\hat{\mathbf{r}}_b = R_{b \leftarrow i}(\mathbf{q}) (\mathbf{r}_i / r)$ be the unit radial vector in body coordinates. The gravity-gradient torque in body coordinates is:

$$
\boldsymbol{\tau}_b = \frac{3\mu}{r^3} \left(\hat{\mathbf{r}}_b \times I_b \hat{\mathbf{r}}_b\right)
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.dynamics.gravity_gradient_model.static
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::dynamics

.. cpp:function:: V gravity_gradient(const V &p, const Q &q, const M &inertia, double mu)

   Compute central-field gravity-gradient torque in body coordinates [N m].
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub fn static_gravity_gradient_torque(position_i: Vector3, q_b_from_i: Quaternion, inertia_b: Matrix3, gravitational_parameter: f64) -> Result<Vector3, &'static str>

   Compute gravity-gradient torque in body coordinates [N m].

   :field position_i: Spacecraft inertial position [m].
   :field q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
   :field inertia_b: Spacecraft inertia tensor in body coordinates [kg m^2].
   :field gravitational_parameter: Central body gravitational parameter [m^3/s^2].
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Gravity Gradient Model Static <../python_reference/dynamics/gravity_gradient_model/static>
```

<!-- Python module pages: generated end -->
