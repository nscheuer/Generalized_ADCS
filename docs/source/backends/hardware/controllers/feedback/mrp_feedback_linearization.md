# MRP Feedback Linearization

`MRPFeedbackLinearized` is a feedback-linearized Modified Rodrigues Parameters (MRP) attitude tracking controller.

## Rate-only goals

With an `AngularRateGoal`, use direct body-rate feedback. With `NoGoal` or
an omitted goal, the requested rate is zero and the controller brakes.
Select a mode without a controller to coast.

$$
\boldsymbol{\tau}_c =
\boldsymbol{\omega}\times\mathbf{H} +
J_{\rm bus}\left[\dot{\boldsymbol{\omega}}_d
+ K_D(\boldsymbol{\omega}_d - \boldsymbol{\omega})\right]
+ \boldsymbol{\tau}_{\rm ff}.
$$

Here $\mathbf{H}$ includes the body's angular momentum computed with the
total inertia and the wheels' relative spin momenta. The bus inertia excludes
the axial spin inertias. The derivative gain acts on a rate error to give
angular acceleration. Passthrough sets the requested acceleration and
feedforward torque to zero. The proportional gain is unused.

This changes earlier rate-only runs that differentiated a desired attitude
copied from the current estimate. That calculation could initially increase
the rate error. The controller now needs no attitude for this branch and
records an unavailable feedforward attitude (NaN). A supplied attitude
always selects the tracking equations below, including when it happens
to equal the current estimate.

## Mathematical Model

Because GenADCS quaternions are body-from-inertial ($\mathbf{q}_{b \leftarrow i}$), the MRP vector satisfying $\dot{\boldsymbol{\sigma}} = \frac{1}{4} B(\boldsymbol{\sigma}) \boldsymbol{\omega}$ is $\boldsymbol{\sigma} = -\operatorname{MRP}(\mathbf{q})$, and similarly $\boldsymbol{\sigma}_d = -\operatorname{MRP}(\mathbf{q}_d)$. To avoid shadow-set discontinuities, when $\|\boldsymbol{\sigma}_d\|_2^2 > 10^{-12}$, $\boldsymbol{\sigma}_d$ is switched to its shadow set $-\boldsymbol{\sigma}_d / \|\boldsymbol{\sigma}_d\|_2^2$ whenever that reduces $\|\boldsymbol{\sigma} - \boldsymbol{\sigma}_d\|_2$.

At an exact half-turn the scalar quaternion component is zero, and the two
signs of the unit rotation axis describe the same attitude. For both the
current and desired quaternion, the controller chooses the axis whose
largest-magnitude component is positive. Ties go to X, then Y, then Z.
The nearest desired shadow still wins, with an equal distance retaining
the chosen sign. This gives identical commands for $q$ and $-q$ at the
boundary. Approaching the boundary from opposite sides can still give
different commands.

The MRP kinematic matrix and its time derivative are:

$$
B(\boldsymbol{\sigma}) = (1 - \boldsymbol{\sigma}^\top \boldsymbol{\sigma}) I_3 + 2 [\boldsymbol{\sigma}]_\times + 2 \boldsymbol{\sigma} \boldsymbol{\sigma}^\top
$$

$$
\dot{B}(\boldsymbol{\sigma}, \dot{\boldsymbol{\sigma}}) = -2 (\boldsymbol{\sigma}^\top \dot{\boldsymbol{\sigma}}) I_3 + 2 [\dot{\boldsymbol{\sigma}}]_\times + 2 \left(\dot{\boldsymbol{\sigma}} \boldsymbol{\sigma}^\top + \boldsymbol{\sigma} \dot{\boldsymbol{\sigma}}^\top\right)
$$

with $\dot{\boldsymbol{\sigma}} = \frac{1}{4} B(\boldsymbol{\sigma}) \boldsymbol{\omega}$, $\dot{\boldsymbol{\sigma}}_d = \frac{1}{4} B(\boldsymbol{\sigma}_d) \boldsymbol{\omega}_d$, and $\ddot{\boldsymbol{\sigma}}_d = \frac{1}{4} \dot{B}(\boldsymbol{\sigma}_d, \dot{\boldsymbol{\sigma}}_d) \boldsymbol{\omega}_d + \frac{1}{4} B(\boldsymbol{\sigma}_d) \dot{\boldsymbol{\omega}}_d$.

Defining the tracking errors $\mathbf{e} = \boldsymbol{\sigma} - \boldsymbol{\sigma}_d$ and $\dot{\mathbf{e}} = \dot{\boldsymbol{\sigma}} - \dot{\boldsymbol{\sigma}}_d$, and using $B(\boldsymbol{\sigma})^{-1} = B(\boldsymbol{\sigma})^\top / (1 + \boldsymbol{\sigma}^\top \boldsymbol{\sigma})^2$, the virtual angular acceleration enforcing $\ddot{\mathbf{e}} + K_D \dot{\mathbf{e}} + K_P \mathbf{e} = \mathbf{0}$ is:

$$
\boldsymbol{\nu} = 4 \, B(\boldsymbol{\sigma})^{-1} \left(-\frac{1}{4} \dot{B}(\boldsymbol{\sigma}, \dot{\boldsymbol{\sigma}}) \boldsymbol{\omega} + \ddot{\boldsymbol{\sigma}}_d - K_D \dot{\mathbf{e}} - K_P \mathbf{e}\right)
$$

With total angular momentum $\mathbf{H} = J_{\text{total}} \boldsymbol{\omega} + \sum_{w=1}^{n_{\text{rw}}} \hat{\mathbf{a}}_w h_w$, the commanded body torque is:

$$
\boldsymbol{\tau}_c = \boldsymbol{\omega} \times \mathbf{H} + J_{\text{bus}} \boldsymbol{\nu} + \boldsymbol{\tau}_{\text{ff}}
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.feedback.mrpfeedbacklinearization
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: MRPFeedbackLinearized

   Feedback-linearized MRP tracking controller.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct MRPFeedbackLinearized

   Feedback-linearized MRP tracking controller.
```

:::

::::
