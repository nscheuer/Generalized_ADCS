# Passthrough Feedforward

`Passthrough` forwards the pointing goal directly as the desired trajectory without slew shaping or feedforward torque.

## Mathematical Model

Given $(\mathbf{q}_{\text{goal}}, \boldsymbol{\omega}_{\text{goal}})$ and current attitude $\mathbf{q}$:

$$
\mathbf{q}_d = \begin{cases}
\mathbf{q}, & \text{if } \mathbf{q}_{\text{goal}} \text{ is NaN}, \\
\mathbf{q}_{\text{goal}}, & \text{otherwise},
\end{cases}
\qquad
\boldsymbol{\omega}_d = \begin{cases}
\mathbf{0}, & \text{if } \boldsymbol{\omega}_{\text{goal}} \text{ is NaN}, \\
\boldsymbol{\omega}_{\text{goal}}, & \text{otherwise},
\end{cases}
$$

$$
\dot{\boldsymbol{\omega}}_d = \mathbf{0}, \qquad \boldsymbol{\tau}_{\text{ff}} = \mathbf{0}
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.feedforward.passthrough
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: Passthrough

   Pass the goal attitude and rate directly without slew shaping.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct Passthrough

   Pass the goal attitude and rate directly without slew shaping.
```

:::

::::
