# Actuators

ADCS actuators convert commanded torques or dipole moments into physical spacecraft control torques:

- **ReactionWheel**: stores angular momentum $h_w = I_w \Omega_w$ along spin axis $\hat{\mathbf{a}}_w$, applying reaction torque $\boldsymbol{\tau}_{\text{rw}} = -\dot{h}_w \hat{\mathbf{a}}_w$ subject to maximum torque $\tau_{\max}$ and momentum saturation $|h_w| \le h_{\max}$.
- **Magnetorquer**: generates magnetic dipole moment $\mathbf{m} = m \, \hat{\mathbf{a}}_m$ ($|m| \le m_{\max}$), producing magnetic torque $\boldsymbol{\tau}_{\text{mtq}} = \mathbf{m} \times \mathbf{B}_{\text{body}}$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.actuators.reaction_wheel
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.actuators.magnetorquer
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::actuators

.. cpp:class:: ReactionWheel

   Reaction wheel actuator model with torque and angular momentum limits.

.. cpp:class:: Magnetorquer

   Magnetorquer actuator model generating magnetic dipole torque.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct ReactionWheel

   Reaction wheel actuator model with torque and angular momentum limits.

.. describe:: struct Magnetorquer

   Magnetorquer actuator model generating magnetic dipole torque.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Magnetorquer <../python_reference/hardware/ADCS_subsystem/actuators/magnetorquer>
Reaction Wheel <../python_reference/hardware/ADCS_subsystem/actuators/reaction_wheel>
Thruster <../python_reference/hardware/ADCS_subsystem/actuators/thruster>
```

<!-- Python module pages: generated end -->
