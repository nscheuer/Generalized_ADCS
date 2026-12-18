# WisniewskiPD Controller

`WisniewskiPD` implements GenADCS's constant-gain, unit-field, magnetorquer-only attitude tracking controller, $\mathbf{m} = \hat{\mathbf{b}} \times (-K_P \mathbf{e}_q - K_D \boldsymbol{\omega}_e)$. This is a GenADCS variant, not a reproduction of a published law; see Wiśniewski and Blanke (1999) on the {doc}`citations page <../../../contributing/citations>` for related work on fully magnetic attitude control. During 3.0 development this law was called `Wisniewski`; that name is again the {doc}`sliding-mode law of GenADCS 0.2.2 <wisniewski>`.

## Mathematical Model

Let $\beta=\|\mathbf B_b\|_2$ be the measured field strength in tesla and $\hat{\mathbf b}=\mathbf B_b/\beta$. The shortest-path quaternion vector error $\mathbf e_q$ and body rate error $\boldsymbol\omega_e=\boldsymbol\omega-\boldsymbol\omega_{\rm goal}$ produce a feedback vector in A·m²,

$$
\mathbf u=-K_P\mathbf e_q-K_D\boldsymbol\omega_e.
$$

For $\beta>10^{-9}$ T, the default body dipole and the recorded `reference_torque` are

$$
\mathbf m_{\rm body}=\hat{\mathbf b}\times\mathbf u,\qquad
\boldsymbol\tau_{\rm ref}=\beta\mathbf u.
$$

The reference is in N·m before projection and actuator limits. With exact field sensing and unsaturated, orthogonal rods, the applied torque is
$\mathbf m_{\rm body}\times\mathbf B_b=(I-\hat{\mathbf b}\hat{\mathbf b}^{T})\boldsymbol\tau_{\rm ref}$.
For example, a transverse feedback of 1 A·m² in a 20 µT field requests 20 µN·m. With no usable measurement the rods command zero and the reference is unavailable (NaN).

The allocator clips each magnetorquer command to its own limit.

$$
\mathbf{m}_{\text{cmd}} = \operatorname{clip}\!\left(A_{\text{mtq}}^+ \mathbf{m}_{\text{body}},\, -\mathbf{m}_{\max},\, \mathbf{m}_{\max}\right)
$$

## Optional gyroscopic compensation

Set `gyro_compensation=True` to account for the rotating body's angular momentum. The controller uses its configured inertia $J$, angular rate $\boldsymbol{\omega}$ and the wheel momenta $h_i$ on body axes $\mathbf{a}_i$. The additional torque request in N m is

$$
\boldsymbol{\tau}_g = \boldsymbol{\omega}\times\left(J\boldsymbol{\omega}+\sum_i h_i\mathbf{a}_i\right).
$$

With compensation, the cross product uses $\mathbf u+\boldsymbol{\tau}_g/\beta$ and the torque request becomes $\beta\mathbf u+\boldsymbol{\tau}_g$. This option leaves reference-acceleration feedforward off.

Only the component perpendicular to the magnetic field is available, subject to the dipole limits. A missing or near-zero field still gives zero command. Because only that part is delivered, the option can slow down settling after a fast tumble and can worsen pointing with a small stored wheel momentum. It can help with a larger one, so compare both settings. It defaults to `False` for new controllers and older saved runs. It does not add reference-acceleration feedforward.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.wisniewski_pd
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: WisniewskiPD

   Constant-gain unit-field magnetic attitude controller.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct WisniewskiPD

   Constant-gain unit-field magnetic attitude controller.
```

:::

::::
