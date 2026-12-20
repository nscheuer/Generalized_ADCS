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

3. **Desaturation.** [Hogan–Schaub management](desaturation/hogan_schaub_desaturation.md) computes a wheel bias $\mathbf u_0$. With positive `mtq_gain` and magnetorquers installed, it also commands the magnetorquers to unload wheel momentum.

4. **Allocation.** The order of pointing and magnetic dumping depends on the allocator.

- `L2Allocator` and `LInfinityAllocator` point with the wheels only. The dump dipoles are set first. The wheels then supply the rest of the body torque, using the measured body field $\mathbf B_b$ and the dipole **after** applying the actuator limits:

$$
\boldsymbol{\tau}_{\rm req} = \boldsymbol{\tau}_c -
(A_{\rm mtq}\mathbf m_{\rm cmd})\times\mathbf B_b .
$$

- `LPAllocator` and `QPAllocator` point first, with the wheels and magnetorquers together. The dump then uses the capacity that is left, and it is [scaled to fit every actuator limit](desaturation/hogan_schaub_desaturation.md). It does not change the body torque if the wheels can produce torque about all three axes. With one or two wheels it generally does.

All four then apply the projected wheel bias, scaled to fit the wheel limits. Without a usable field reading, the dump command is zero. A satellite with magnetorquers needs a `Magnetometer` for the LP or QP allocator or for a dump with `mtq_gain` > 0; setup raises `ValueError` without one.

`reference_torque` records $\boldsymbol{\tau}_c$. To compare it with the commands during dumping, add the predicted magnetic torque to the body torque from the wheels. Agreement requires enough actuator authority, and with LP or QP dumping also wheels that span all three axes.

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
