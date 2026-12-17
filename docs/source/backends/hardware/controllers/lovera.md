# Lovera Controller

`Lovera` implements the Lovera–Astolfi two-time-scale magnetorquer-only attitude tracking controller.

## Mathematical Model

By default the law uses rate error without gyroscopic or reference-acceleration feedforward. Given the shortest-path quaternion vector error $\mathbf{e}_q$ and angular-rate error $\boldsymbol{\omega}_e = \boldsymbol{\omega} - \boldsymbol{\omega}_{\text{goal}}$, the desired 3-axis control torque with proportional gain $K_P$, derivative gain $K_D$, and time-scale parameter $\epsilon > 0$ is:

$$
\boldsymbol{\tau}_{\text{des}} = -\epsilon^2 K_P \mathbf{e}_q - \epsilon K_D \boldsymbol{\omega}_e
$$

Both gains follow the [gain input rules](feedback/index.md#gain-inputs).
The time-scale parameter `epsilon` must be finite and strictly positive.

Using the measured body magnetic field $\mathbf{B}_b$ (when $\|\mathbf{B}_b\|_2^2 > 10^{-18}$), the desired torque is projected onto the plane orthogonal to $\mathbf{B}_b$:

$$
\mathbf{m}_{\text{body}} = \frac{\mathbf{B}_b \times \boldsymbol{\tau}_{\text{des}}}{\|\mathbf{B}_b\|_2^2}
$$

The dipole vector is mapped to individual magnetorquers and saturated:

$$
\mathbf{m}_{\text{cmd}} = \operatorname{clip}\!\left(A_{\text{mtq}}^+ \mathbf{m}_{\text{body}},\, -\mathbf{m}_{\max},\, \mathbf{m}_{\max}\right)
$$

## Optional gyroscopic compensation

Set `gyro_compensation=True` to account for the rotating body's angular momentum. The controller uses its configured inertia $J$, angular rate $\boldsymbol{\omega}$ and the wheel momenta $h_i$ on body axes $\mathbf{a}_i$. The additional torque request in N m is

$$
\boldsymbol{\tau}_g = \boldsymbol{\omega}\times\left(J\boldsymbol{\omega}+\sum_i h_i\mathbf{a}_i\right).
$$

Add $\boldsymbol{\tau}_g$ to the desired torque before computing the dipole. The factor $\epsilon$ applies only to the feedback terms.

Only the component perpendicular to the magnetic field is available, subject to the dipole limits. A missing or near-zero field still gives zero command. Because only that part is delivered, the option can slow down settling after a fast tumble and can worsen pointing with a small stored wheel momentum. It can help with a larger one, so compare both settings. It defaults to `False` for new controllers and older saved runs. It does not add reference-acceleration feedforward.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.lovera
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: Lovera

   Lovera magnetic attitude controller.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct Lovera

   Lovera magnetic attitude controller.
```

:::

::::
