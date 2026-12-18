# Wisniewski Controller

`Wisniewski` implements the sliding-mode magnetorquer-only attitude controller of Wiśniewski (1998), the same law as GenADCS 0.2.2. See the {doc}`citations page <../../../contributing/citations>` for the reference. The constant-gain unit-field law that carried this name during 3.0 development is now {doc}`WisniewskiPD <wisniewski_pd>`.

## Mathematical Model

Let $\mathbf e_q$ be the shortest-path quaternion vector error and $\boldsymbol\omega_e=\boldsymbol\omega-\boldsymbol\omega_{\rm goal}$ the body rate error (see the {doc}`controller overview <index>`), and let $e_0=\sqrt{\max(0,\,1-\|\mathbf e_q\|^2)}$ be the scalar part of the error quaternion. With the controller inertia $J$, the sliding surface is

$$
\mathbf s = J\boldsymbol\omega_e + \Lambda_q\mathbf e_q .
$$

Driving $\mathbf s$ to zero with $V=\tfrac12\mathbf s^{T}\mathbf s$ gives the requested torque in N·m

$$
\boldsymbol\tau_{\rm des} = J\left(\boldsymbol\omega\times\boldsymbol\omega_e\right) - \Lambda_q\dot{\mathbf e}_q - \Lambda_s\mathbf s,
\qquad
\dot{\mathbf e}_q = \tfrac12\left(e_0\boldsymbol\omega_e + \mathbf e_q\times\boldsymbol\omega_e\right),
$$

where $\dot{\mathbf e}_q$ is the vector part of $\tfrac12 W(\mathbf q_{\rm err})\boldsymbol\omega_e$. The gain $\Lambda_s$ (`lambda_s`, 1/s) sets how fast the state reaches the surface and $\Lambda_q$ (`lambda_q`, N·m) how fast the attitude error decays on it. Both follow the {ref}`gain input rules <controller-gain-inputs>`: a scalar, a 3-vector (diagonal) or a 3×3 matrix, finite.

Using the measured body field $\mathbf{B}_b$ (when $\|\mathbf{B}_b\|_2^2 > 10^{-18}$), the torque is projected onto the plane orthogonal to $\mathbf{B}_b$:

$$
\mathbf{m}_{\text{body}} = \frac{\mathbf{B}_b \times \boldsymbol{\tau}_{\text{des}}}{\|\mathbf{B}_b\|_2^2}
$$

The recorded `reference_torque` is $\boldsymbol\tau_{\rm des}$ in N·m, before projection and actuator limits. With no usable measurement the rods command zero and the reference is unavailable (NaN).

The dipole is mapped to the individual magnetorquers and each command is clipped to its own limit:

$$
\mathbf{m}_{\text{cmd}} = \operatorname{clip}\!\left(A_{\text{mtq}}^+ \mathbf{m}_{\text{body}},\, -\mathbf{m}_{\max},\, \mathbf{m}_{\max}\right)
$$

## Optional gyroscopic compensation

GenADCS 0.2.2 always added the gyroscopic torque. In 3.0 it is an option, `gyro_compensation`, which defaults to `False`. The controller uses its configured inertia $J$, angular rate $\boldsymbol{\omega}$ and the wheel momenta $h_i$ on body axes $\mathbf{a}_i$. The additional torque request in N m is

$$
\boldsymbol{\tau}_g = \boldsymbol{\omega}\times\left(J\boldsymbol{\omega}+\sum_i h_i\mathbf{a}_i\right),
$$

added to $\boldsymbol\tau_{\rm des}$ before the dipole is computed. Set `gyro_compensation=True` to reproduce the 0.2.2 law.

Only the component perpendicular to the magnetic field is available, subject to the dipole limits. Because only that part is delivered, the option can slow down settling after a fast tumble and can worsen pointing with a small stored wheel momentum. It can help with a larger one, so compare both settings. It defaults to `False` for new controllers and older saved runs. It does not add reference-acceleration feedforward.

## Differences from GenADCS 0.2.2

- The gyroscopic term is opt-in (above).
- At the dipole limit each magnetorquer is clipped on its own, as for every 3.0 magnetic controller; 0.2.2 scaled the whole dipole down and kept its direction.
- 0.2.2 commanded zero below $\|\mathbf B\|^2 = 10^{-11}$ in the magnetometer's units; 3.0 uses $10^{-18}$ T², as `Lovera` does.

The gains carry over unchanged. Quaternions are stored as `q_body_from_gcrf` in 3.0; the attitude error $\mathbf e_q$ is the same vector 0.2.2 computed from its body-to-inertial quaternions.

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

   Wisniewski sliding-mode magnetic attitude controller.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct Wisniewski

   Wisniewski sliding-mode magnetic attitude controller.
```

:::

::::
