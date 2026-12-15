# Residual Dipole Model

The static residual dipole model computes the magnetic torque produced by a fixed spacecraft magnetic dipole moment interacting with the ambient magnetic field.

## Mathematical Model

Given a fixed body-frame residual magnetic dipole moment $\mathbf{m}_b$ [$\text{A}\cdot\text{m}^2$] and an inertial-frame ambient magnetic field $\mathbf{B}_i$ [T], the body-frame magnetic field is $\mathbf{B}_b = R_{b \leftarrow i}(\mathbf{q}) \mathbf{B}_i$, and the resulting torque in body coordinates is:

$$
\boldsymbol{\tau}_b = \mathbf{m}_b \times \mathbf{B}_b
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.dynamics.residual_dipole_model.static
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::dynamics

.. cpp:function:: V residual_dipole(const V &dipole, const V &field, const Q &q)

   Compute residual magnetic dipole torque in body coordinates [N m].
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub fn static_residual_dipole_torque(dipole_b: [f64; 3], field_i: [f64; 3], q_b_from_i: [f64; 4]) -> Result<[f64; 3], &'static str>

   Compute the residual dipole torque in body coordinates [N m].

   :field dipole_b: Residual magnetic dipole moment in body coordinates [A m^2].
   :field field_i: Ambient magnetic field in inertial coordinates [T].
   :field q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Residual Dipole Model Static <../python_reference/dynamics/residual_dipole_model/static>
```

<!-- Python module pages: generated end -->
