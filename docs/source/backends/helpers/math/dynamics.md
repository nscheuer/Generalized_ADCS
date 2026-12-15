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

where $J$ is the total spacecraft inertia including the rotors, $J - A^T D A$ is the effective inertia used in the angular-acceleration solve (the same matrix as $\mathbf{J}_{\text{bus}}$ in [Attitude Propagators](../../propagation/attitude_propagators.md)), and $\boldsymbol{\tau}_{\text{ext}}$ is the net external torque. Wheel torques follow the sign convention in [Actuators](../../hardware/actuators.md).

## Using the standalone helpers

The simulator integrates the coupled equations above. To reproduce the angular acceleration with `wheel_coupled_angular_acceleration`, pass the effective bus inertia $J_b=J-A^T D A$, **absolute** rotor momenta $\mathbf h_{\rm abs}=\mathbf h_w+D A\boldsymbol\omega$, and combined torque $\boldsymbol\tau_{\rm ext}+A^T\mathbf u_w$. The helper uses the same inertia for the solve and the momentum calculation. With these inputs $J_b\boldsymbol\omega+A^T\mathbf h_{\rm abs}=J\boldsymbol\omega+A^T\mathbf h_w$.

For the simulator's relative momentum, `relative_wheel_momentum_derivative`
takes the motor torque **on each rotor** in N m. Its sign is opposite to
`wheel_commands`, the torque each wheel applies to the body. Supply one
positive spin-axis inertia in kg m² per wheel. Use the actual applied torques
for freely spinning wheels, before any momentum limit becomes active.
Use flat arrays of shape `(N,)` for torque and inertia, `(3,)` for body
acceleration and `(N, 3)` for the axes, including `(0, 3)` with no wheels.
The axis projection uses double precision, including for integer axes.

```python
from GenADCS.backends.python.helpers.math import (
    relative_wheel_momentum_derivative,
    wheel_coupled_angular_acceleration,
)

bus = total_inertia - axes.T @ (rotor_inertias[:, None] * axes)
absolute = relative + rotor_inertias * (axes @ omega)
alpha = wheel_coupled_angular_acceleration(
    omega, absolute, axes, external_torque + axes.T @ wheel_commands, bus
)
h_dot = relative_wheel_momentum_derivative(
    -wheel_commands, alpha, axes, rotor_inertias
)
```

The three-argument `wheel_momentum_derivative` is deprecated. It implicitly
assumes all spin inertias are 1 kg m² and can violate momentum conservation
for other values. Existing compiled calls retain their numerical behavior.
The simulator already includes rotor inertia in its propagation equations.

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

   Deprecated. Assumes unit spin inertias.

.. cpp:function:: Eigen::VectorXd relative_wheel_momentum_derivative(const Eigen::VectorXd &motor_torque, const Eigen::Vector3d &angular_acceleration, const Eigen::Matrix<double, Eigen::Dynamic, 3> &wheel_axes, const Eigen::VectorXd &wheel_inertias)

   Compute relative momentum rates using motor torques on the rotors.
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

   Deprecated. Assumes unit spin inertias.

.. describe:: relative_wheel_momentum_derivative_native(motor_torque: &[f64], alpha: [f64; 3], axes: &[[f64; 3]], wheel_inertias: &[f64]) -> Result<Vec<f64>, &'static str>

   Compute relative momentum rates using motor torques on the rotors.
```

:::

::::
