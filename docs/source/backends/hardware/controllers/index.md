# Controllers

ADCS controllers compute actuator commands (reaction wheel torques and/or magnetorquer dipole moments) from the estimated state, onboard sensor readings, and pointing goal:

- **Detumbling / magnetic controllers**: `BDot`, `BCross`, `MagSpin`, `Lovera`, `Wisniewski`, `WisniewskiPD`.
- **Modular attitude controller** (`AttitudeController`): combines a `Feedforward` trajectory generator, `Feedback` law, `Allocator`, and optional `Desaturation` momentum management.
- **[Custom controllers](custom.md)** run either an ordinary Python callback (`CustomController.from_python(fn)`) or a Numba-compiled law (`CustomController(fn)`). Both use the Python backend's compiled simulation loop.

In new runs, `BDot` and `BCross` use their sensor readings without evaluating the
mode's pointing goal. Requesting a recorded goal attitude still requires a
well-defined reference. For example, a stationary spacecraft can begin B-dot
detumbling, but its zero velocity leaves the nadir frame's tangent undefined.
Replaying a version 1 or 2 run configuration preserves the earlier goal evaluation
at each control tick.

The controllers take the inertia, actuator axes and limits, and magnetometer mounting from the {ref}`model satellite <model-satellite>` when `simulate` is given one, and from the satellite itself otherwise.

```{toctree}
:maxdepth: 1

attitude_controller
custom
bdot
bcross
magspin
lovera
wisniewski
wisniewski_pd
feedforward/index
feedback/index
allocators/index
desaturation/index
```

## Mathematical Model

All controllers share a common base interface (`Controller`) and two helper primitives used by magnetic control laws:

1. **Shortest-path magnetic attitude error** (`magnetic_attitude_error`): given current body-from-inertial quaternion $\mathbf{q}$, body rate $\boldsymbol{\omega}$, and goal $(\mathbf{q}_{\text{goal}}, \boldsymbol{\omega}_{\text{goal}})$,

$$
\mathbf{q}_{\text{err}} = \mathbf{q} \otimes \mathbf{q}_{\text{goal}}^*, \qquad
\mathbf{e}_q = -\operatorname{sgn}(q_{\text{err},0}) \, \mathbf{q}_{\text{err},1:3}, \qquad
\boldsymbol{\omega}_e = \boldsymbol{\omega} - \boldsymbol{\omega}_{\text{goal}}
$$

(with $\mathbf{e}_q = \mathbf{0}$ if $\mathbf{q}_{\text{goal}}$ is `NaN`, and $\boldsymbol{\omega}_e = \boldsymbol{\omega}$ if $\boldsymbol{\omega}_{\text{goal}}$ is `NaN`).

2. **Magnetorquer dipole allocation** (`allocate_dipoles`): maps a desired 3-axis body dipole $\mathbf{m}_{\text{body}} \in \mathbb{R}^3$ to per-torquer commands via the Moore-Penrose pseudoinverse $A_{\text{mtq}}^+$ and saturates each channel:

$$
\mathbf{m}_{\text{cmd}} = \operatorname{clip}\!\left(A_{\text{mtq}}^+ \mathbf{m}_{\text{body}},\, -\mathbf{m}_{\max},\, \mathbf{m}_{\max}\right)
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.controller
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: Controller

   Base class for ADCS controllers.

.. cpp:class:: NoController

   Open-loop controller outputting zero actuator commands.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: trait Controller

   Base trait for ADCS controllers.

.. describe:: struct NoController

   Open-loop controller outputting zero actuator commands.
```

:::

::::
