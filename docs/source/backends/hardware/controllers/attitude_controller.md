# Attitude Controller

`AttitudeController` is a modular four-stage 3-axis attitude tracking controller combining a `Feedforward` trajectory generator, a `Feedback` control law, a `Desaturation` momentum-management law, and an `Allocator`.

## Mathematical Model

At each control step, given the estimated state $(\mathbf{q}, \boldsymbol{\omega})$, pointing goal $(\mathbf{q}_{\text{goal}}, \boldsymbol{\omega}_{\text{goal}})$, and reaction-wheel angular momenta $\mathbf{h}_w \in \mathbb{R}^{n_{\text{rw}}}$:

1. **Feedforward**: computes the desired attitude, angular rate, angular acceleration, and feedforward torque:

$$
(\mathbf{q}_d,\, \boldsymbol{\omega}_d,\, \dot{\boldsymbol{\omega}}_d,\, \boldsymbol{\tau}_{\text{ff}}) = \operatorname{Feedforward}(\mathbf{q}_{\text{goal}}, \boldsymbol{\omega}_{\text{goal}}, \mathbf{q})
$$

2. **Feedback**: computes the desired 3-axis body control torque $\boldsymbol{\tau}_c \in \mathbb{R}^3$:

$$
\boldsymbol{\tau}_c = \operatorname{Feedback}(\mathbf{q}, \boldsymbol{\omega}, \mathbf{q}_d, \boldsymbol{\omega}_d, \dot{\boldsymbol{\omega}}_d, \boldsymbol{\tau}_{\text{ff}}, \mathbf{h}_w)
$$

3. **Desaturation**: computes a nullspace momentum-management vector $\mathbf{u}_0 \in \mathbb{R}^{n_{\text{rw}}}$ and, when magnetorquer dumping is active, magnetorquer dipole commands $\mathbf{m}_{\text{cmd}} \in \mathbb{R}^{n_{\text{mtq}}}$.

4. **Allocation**:
   - For wheel-only allocators (`L2Allocator`, `LInfinityAllocator`), maps $(\boldsymbol{\tau}_c, \mathbf{u}_0)$ to reaction-wheel torque commands $\mathbf{u}_{\text{rw}}$ subject to $|\mathbf{u}_{\text{rw}}| \le \mathbf{u}_{\text{rw},\max}$.
   - For combined RW + MTQ allocators (`LPAllocator`, `QPAllocator`, `QPWAllocator`, `QPGAllocator`), reads the body magnetic field $\mathbf{B}_b$ from the first enabled magnetometer and jointly allocates $(\mathbf{u}_{\text{rw}}, \mathbf{u}_{\text{mtq}})$ subject to $|\mathbf{u}_{\text{rw}}| \le \mathbf{u}_{\text{rw},\max}$ and $|\mathbf{u}_{\text{mtq}}| \le \mathbf{m}_{\max}$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.attitude_controller
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: AttitudeController

   Modular 3-axis attitude controller combining feedback, feedforward, allocation, and desaturation.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct AttitudeController

   Modular 3-axis attitude controller combining feedback, feedforward, allocation, and desaturation.
```

:::

::::
