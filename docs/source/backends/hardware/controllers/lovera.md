# Lovera Controller

`Lovera` implements the Lovera–Astolfi two-time-scale magnetorquer-only attitude tracking controller.

## Mathematical Model

The feedback law uses rate error without reference-acceleration feedforward. By default it also cancels the gyroscopic torque, as described below. Given the shortest-path quaternion vector error $\mathbf{e}_q$ and angular-rate error $\boldsymbol{\omega}_e = \boldsymbol{\omega} - \boldsymbol{\omega}_{\text{goal}}$, the desired 3-axis control torque with proportional gain $K_P \succ 0$, derivative gain $K_D \succeq 0$, and time-scale parameter $\epsilon > 0$ is:

$$
\boldsymbol{\tau}_{\text{des}} = -\epsilon^2 K_P \mathbf{e}_q - \epsilon K_D \boldsymbol{\omega}_e
$$

Using the measured body magnetic field $\mathbf{B}_b$ (when $\|\mathbf{B}_b\|_2^2 > 10^{-18}$), the desired torque is projected onto the plane orthogonal to $\mathbf{B}_b$:

$$
\mathbf{m}_{\text{body}} = \frac{\mathbf{B}_b \times \boldsymbol{\tau}_{\text{des}}}{\|\mathbf{B}_b\|_2^2}
$$

The dipole vector is mapped to individual magnetorquers and saturated:

$$
\mathbf{m}_{\text{cmd}} = \operatorname{clip}\!\left(A_{\text{mtq}}^+ \mathbf{m}_{\text{body}},\, -\mathbf{m}_{\max},\, \mathbf{m}_{\max}\right)
$$

## Gyroscopic compensation

The controller accounts for the rotating body's angular momentum. Set `gyro_compensation=False` to turn this off. The controller uses its configured inertia $J$, angular rate $\boldsymbol{\omega}$ and the wheel momenta $h_i$ on body axes $\mathbf{a}_i$. The additional torque request in N m is

$$
\boldsymbol{\tau}_g = \boldsymbol{\omega}\times\left(J\boldsymbol{\omega}+\sum_i h_i\mathbf{a}_i\right).
$$

Add $\boldsymbol{\tau}_g$ to the desired torque before computing the dipole. The factor $\epsilon$ applies only to the feedback terms.

Only the component perpendicular to the magnetic field is available, subject to the dipole limits. A missing or near-zero field still gives zero command. Compensation can help at high rates or with substantial stored wheel momentum. It is on for new controllers and off for saved runs from before the option existed. It does not add reference-acceleration feedforward.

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
