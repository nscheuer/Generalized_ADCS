# Feedforward

Feedforward components generate the desired attitude trajectory $(\mathbf{q}_d, \boldsymbol{\omega}_d, \dot{\boldsymbol{\omega}}_d)$ and feedforward torque $\boldsymbol{\tau}_{\text{ff}}$ for `AttitudeController`.

```{toctree}
:maxdepth: 1

passthrough
```

## Mathematical Model

A `Feedforward` component maps the pointing goal $(\mathbf{q}_{\text{goal}}, \boldsymbol{\omega}_{\text{goal}})$ and current attitude $\mathbf{q}$ to a reference trajectory $(\mathbf{q}_d, \boldsymbol{\omega}_d, \dot{\boldsymbol{\omega}}_d)$ and feedforward torque $\boldsymbol{\tau}_{\text{ff}} \in \mathbb{R}^3$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.feedforward.feedforward
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: Feedforward

   Base class for AttitudeController feedforward trajectory generators.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: trait Feedforward

   Base trait for AttitudeController feedforward trajectory generators.
```

:::

::::
