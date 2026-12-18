# Feedback

Feedback components compute the desired 3-axis body control torque $\boldsymbol{\tau}_c \in \mathbb{R}^3$ for `AttitudeController`.

```{toctree}
:maxdepth: 1

mrp_feedback_linearization
```

## Mathematical Model

A `Feedback` law takes the estimated state $(\mathbf{q}, \boldsymbol{\omega})$, feedforward reference $(\mathbf{q}_d, \boldsymbol{\omega}_d, \dot{\boldsymbol{\omega}}_d, \boldsymbol{\tau}_{\text{ff}})$, and reaction-wheel angular momenta $\mathbf{h}_w$, and outputs a desired body torque $\boldsymbol{\tau}_c \in \mathbb{R}^3$.

(controller-gain-inputs)=
## Gain inputs

`QuaternionPD`, `MRPFeedbackLinearized`, `Lovera` and `WisniewskiPD` each take
two gains, `kp` and `kd`; `Wisniewski` takes `lambda_s` and `lambda_q` by the same rules. Use a finite scalar $c$ for $c I_3$, a vector of
shape `(3,)` for the diagonal, or a matrix of shape `(3, 3)` for the full
gain. Row $i$, column $j$ maps error component $j$ into output component $i$.

For example, this quaternion PD law couples the x attitude error into y torque.
It leaves the reverse coupling at zero and disables damping on z.

```python
from GenADCS import QuaternionPD

feedback = QuaternionPD(
    kp=[[0.1, 0, 0], [-0.02, 0.1, 0], [0, 0, 0.1]],
    kd=[0.3, 0.3, 0],
)
```

The controllers use the supplied entries exactly, including asymmetric,
zero and negative gains. Earlier versions could reject these inputs.
Check closed-loop stability for your design. For example, negative damping
can amplify a rate error. The constructor checks shape and finiteness only.

For direct damping $\boldsymbol\tau=-K_D\boldsymbol\omega$,
only the symmetric part of $K_D$ contributes to instantaneous power,

$$
\boldsymbol\omega^T\boldsymbol\tau
= -\boldsymbol\omega^T \frac{K_D+K_D^T}{2} \boldsymbol\omega.
$$

A skew component can still change the torque direction. For magnetic
control, compute power from the **applied** torque after field projection
and actuator limits. For example, a Lovera run starting at the goal with
$\boldsymbol\omega=(0.1,-0.1,0)$ rad/s and $\epsilon=1$ gave −19.95 pW
with $K_D=10^{-9} I_3$. Setting just the first row's second entry to
$9\times 10^{-9}$ gave +71.17 pW. This example uses IGRF14 at UTC JD
2461000.5, position $(7000,0,0)$ km, identity attitude and three
unsaturated orthogonal rods. Positive power at one instant describes
energy entering the rotation. Stability depends on the full trajectory.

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
