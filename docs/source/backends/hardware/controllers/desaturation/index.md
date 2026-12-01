# Desaturation

Desaturation components manage reaction-wheel angular momentum via nullspace wheel torque redistribution and optional magnetorquer momentum dumping.

```{toctree}
:maxdepth: 1

hogan_schaub_desaturation
```

## Mathematical Model

A `Desaturation` component produces a nullspace torque bias $\mathbf{u}_0 \in \mathbb{R}^{n_{\text{rw}}}$ (projected onto the nullspace of the wheel torque matrix by wheel-only allocators) and, optionally, magnetorquer dipole commands $\mathbf{m}_{\text{cmd}}$.

`NoDesaturation` disables momentum management by setting $\mathbf{u}_0 = \mathbf{0}$ and $\mathbf{m}_{\text{cmd}} = \mathbf{0}$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.desaturation.desaturation
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: Desaturation

   Base class for nullspace reaction-wheel momentum management.

.. cpp:class:: NoDesaturation

   Disable nullspace wheel momentum management.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: trait Desaturation

   Base trait for nullspace reaction-wheel momentum management.

.. describe:: struct NoDesaturation

   Disable nullspace wheel momentum management.
```

:::

::::
