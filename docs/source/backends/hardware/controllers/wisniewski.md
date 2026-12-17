# Wisniewski Controller

`Wisniewski` implements GenADCS's constant-gain, unit-field, magnetorquer-only attitude tracking controller, $\mathbf{m} = \hat{\mathbf{b}} \times (-K_P \mathbf{e}_q - K_D \boldsymbol{\omega}_e)$. This is a GenADCS variant, not a reproduction of a published law; see Wiśniewski and Blanke (1999) on the {doc}`citations page <../../../contributing/citations>` for related work on fully magnetic attitude control.

## Mathematical Model

By default the law uses rate error without gyroscopic or reference-acceleration feedforward. Given the shortest-path quaternion vector error $\mathbf{e}_q$ and angular-rate error $\boldsymbol{\omega}_e = \boldsymbol{\omega} - \boldsymbol{\omega}_{\text{goal}}$, the desired 3-axis control torque with proportional gain $K_P \succ 0$ and derivative gain $K_D \succeq 0$ is:

$$
\boldsymbol{\tau}_{\text{des}} = -K_P \mathbf{e}_q - K_D \boldsymbol{\omega}_e
$$

Using the measured body magnetic field $\mathbf{B}_b$ (when $\|\mathbf{B}_b\|_2 > 10^{-9}$), let $\hat{\mathbf{b}} = \mathbf{B}_b / \|\mathbf{B}_b\|_2$. The commanded body dipole moment is:

$$
\mathbf{m}_{\text{body}} = \hat{\mathbf{b}} \times \boldsymbol{\tau}_{\text{des}}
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

The unit-field law scales the delivered magnetic torque by the field strength. Add $\boldsymbol{\tau}_g/\|\mathbf B_b\|_2$ to the feedback vector before the cross product to compensate for that scaling.

Only the component perpendicular to the magnetic field is available, subject to the dipole limits. A missing or near-zero field still gives zero command. Because only that part is delivered, the option can slow down settling after a fast tumble and can worsen pointing with a small stored wheel momentum. It can help with a larger one, so compare both settings. It defaults to `False` for new controllers and older saved runs. It does not add reference-acceleration feedforward.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.wisniewski
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: Wisniewski

   Wisniewski magnetic attitude controller.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct Wisniewski

   Wisniewski magnetic attitude controller.
```

:::

::::
