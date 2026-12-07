# Rigid-Body & Wheel Dynamics (`helpers.math.dynamics`)

Euler's rotational equations of motion for rigid bodies and reaction-wheel-coupled spacecraft buses.

## Mathematical Model

For a rigid body with inertia tensor $J \in \mathbb{R}^{3\times 3}$, body angular velocity $\boldsymbol{\omega}$, and net external torque $\boldsymbol{\tau}$:

$$
J\dot{\boldsymbol{\omega}} = \boldsymbol{\tau} - \boldsymbol{\omega} \times (J\boldsymbol{\omega}).
$$

With $N$ reaction wheels having spin axes $A \in \mathbb{R}^{N\times 3}$ (rows), rotor inertias $D = \operatorname{diag}(I_{w,1}, \dots, I_{w,N})$, and wheel angular momenta $\mathbf{h}_w \in \mathbb{R}^N$ relative to the body, the coupled bus and wheel equations are:

$$
J_{\text{bus}}\dot{\boldsymbol{\omega}} = \boldsymbol{\tau} - \boldsymbol{\omega} \times \left(J_{\text{bus}}\boldsymbol{\omega} + A^T \mathbf{h}_w\right), \qquad \dot{\mathbf{h}}_w = -\mathbf{u}_w - D A\dot{\boldsymbol{\omega}},
$$

where $\mathbf{u}_w$ are the wheels' reaction torques on the body (included in $\boldsymbol{\tau}$ as $A^T\mathbf{u}_w$), as in [Actuators](../../hardware/actuators.md). The simulator integrates this law; the `wheel_momentum_derivative` helper below returns $\boldsymbol{\tau}_w - A\dot{\boldsymbol{\omega}}$ and omits the rotor inertia.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.helpers.math.dynamics
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::math

.. cpp:function:: Eigen::Vector3d rigid_body_angular_acceleration(const Eigen::Vector3d &angular_velocity, const Eigen::Vector3d &torque, const Eigen::Matrix3d &inertia)

   Compute rigid-body angular acceleration from Euler's rotational equations.

.. cpp:function:: Eigen::Vector3d wheel_coupled_angular_acceleration(const Eigen::Vector3d &angular_velocity, const Eigen::VectorXd &wheel_momentum, const Eigen::Matrix<double, Eigen::Dynamic, 3> &wheel_axes, const Eigen::Vector3d &torque, const Eigen::Matrix3d &bus_inertia)

   Compute spacecraft bus angular acceleration coupled with reaction wheels.

.. cpp:function:: Eigen::VectorXd wheel_momentum_derivative(const Eigen::VectorXd &wheel_torque, const Eigen::Vector3d &angular_acceleration, const Eigen::Matrix<double, Eigen::Dynamic, 3> &wheel_axes)

   Compute the time derivative of reaction wheel angular momenta.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: rigid_body_angular_acceleration_native(w: [f64; 3], torque: [f64; 3], inertia: M) -> Result<[f64; 3], &'static str>

   Compute rigid-body angular acceleration from Euler's rotational equations.

.. describe:: wheel_coupled_angular_acceleration_native(w: [f64; 3], h: &[f64], axes: &[[f64; 3]], torque: [f64; 3], inertia: M) -> Result<[f64; 3], &'static str>

   Compute spacecraft bus angular acceleration coupled with reaction wheels.

.. describe:: wheel_momentum_derivative_native(torque: &[f64], alpha: [f64; 3], axes: &[[f64; 3]]) -> Result<Vec<f64>, &'static str>

   Compute the time derivative of reaction wheel angular momenta.
```

:::

::::
