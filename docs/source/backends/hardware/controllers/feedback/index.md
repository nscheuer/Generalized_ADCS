# Feedback

Feedback components compute the desired 3-axis body control torque $\boldsymbol{\tau}_c \in \mathbb{R}^3$ for `AttitudeController`.

```{toctree}
:maxdepth: 1

mrp_feedback_linearization
```

## Mathematical Model

A `Feedback` law takes the estimated state $(\mathbf{q}, \boldsymbol{\omega})$, feedforward reference $(\mathbf{q}_d, \boldsymbol{\omega}_d, \dot{\boldsymbol{\omega}}_d, \boldsymbol{\tau}_{\text{ff}})$, and reaction-wheel angular momenta $\mathbf{h}_w$, and outputs a desired body torque $\boldsymbol{\tau}_c \in \mathbb{R}^3$.

Gain inputs (`kp`, `kd`) are validated and promoted to symmetric $3 \times 3$ matrices ($K_P \succ 0$, $K_D \succeq 0$) from a scalar ($c I_3$), a 3-vector ($\operatorname{diag}(\mathbf{c})$), or a $3 \times 3$ matrix.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.feedback.feedback
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: Feedback

   Base class for AttitudeController feedback laws.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: trait Feedback

   Base trait for AttitudeController feedback laws.
```

:::

::::
