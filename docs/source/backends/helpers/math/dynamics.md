# Rigid-Body & Wheel Dynamics (`helpers.math.dynamics`)

Euler's rotational equations of motion for rigid bodies and reaction-wheel-coupled spacecraft buses.

## Mathematical Model

For a rigid body with inertia tensor $J \in \mathbb{R}^{3\times 3}$, body angular velocity $\boldsymbol{\omega}$, and net external torque $\boldsymbol{\tau}$:

$$
J\dot{\boldsymbol{\omega}} = \boldsymbol{\tau} - \boldsymbol{\omega} \times (J\boldsymbol{\omega}).
$$

With $N$ reaction wheels having unit spin axes stacked as the rows of $A \in \mathbb{R}^{N\times 3}$, rotor spin-axis inertias $D = \operatorname{diag}(I_{w,1}, \dots, I_{w,N})$, wheel angular momenta $\mathbf{h}_w \in \mathbb{R}^N$ relative to the body, and wheel torques $\mathbf{u}_w \in \mathbb{R}^N$ (the torque each wheel applies to the body about its spin axis), the coupled bus and wheel equations are:

$$
\left(J - A^T D A\right)\dot{\boldsymbol{\omega}} = \boldsymbol{\tau}_{\text{ext}} + A^T\mathbf{u}_w - \boldsymbol{\omega} \times \left(J\boldsymbol{\omega} + A^T \mathbf{h}_w\right), \qquad \dot{\mathbf{h}}_w = -\mathbf{u}_w - D A\dot{\boldsymbol{\omega}},
$$

where $J$ is the total spacecraft inertia including the rotors, $J - A^T D A$ is the effective inertia used in the angular-acceleration solve (the same matrix as $\mathbf{J}_{\text{bus}}$ in [Attitude Propagators](../../propagation/attitude_propagators.md)), and $\boldsymbol{\tau}_{\text{ext}}$ is the net external torque. Wheel torques follow the sign convention in [Actuators](../../hardware/actuators.md). The simulator integrates this law; the `wheel_momentum_derivative` helper below returns $\boldsymbol{\tau}_w - A\dot{\boldsymbol{\omega}}$ (with $\boldsymbol{\tau}_w$ its `wheel_torque` argument) and omits the rotor inertia.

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
