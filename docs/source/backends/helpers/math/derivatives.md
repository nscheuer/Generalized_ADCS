# Attitude Derivatives & Jacobians (`helpers.math.derivatives`)

Quaternion kinematics, rate matrices, normalization Jacobians, and Euler angle conversions.

## Mathematical Model

For a scalar-first attitude quaternion $\mathbf{q} = [w, x, y, z]^T$ mapping inertial to body frame and body angular velocity $\boldsymbol{\omega} \in \mathbb{R}^3$, the quaternion kinematic equation is:

$$
\dot{\mathbf{q}} = G(\mathbf{q})\,\boldsymbol{\omega} = \frac{1}{2}
\begin{bmatrix}
x & y & z \\
-w & -z & y \\
z & -w & -x \\
-y & x & -w
\end{bmatrix}
\begin{bmatrix} \omega_x \\ \omega_y \\ \omega_z \end{bmatrix}.
$$

The normalization Jacobian of $\hat{\mathbf{q}} = \mathbf{q} / \|\mathbf{q}\|$ is:

$$
\frac{\partial \hat{\mathbf{q}}}{\partial \mathbf{q}} = \frac{1}{\|\mathbf{q}\|} I_4 - \frac{\mathbf{q}\mathbf{q}^T}{\|\mathbf{q}\|^3}.
$$

For a unit quaternion $q$, `rotated_vector_quaternion_jacobian(q, v)` differentiates the rotation polynomial without normalizing $q$. Use it directly for tangent perturbations $q^T \delta q=0$. If the input is a nonzero vector $x$ normalized before rotation, evaluate the rotation Jacobian at $q=x/\|x\|$ and right-multiply it by `quaternion_normalization_jacobian(x)`. The resulting product gives zero for a purely radial perturbation.

`quaternion_to_euler321` returns the 3-2-1 (yaw, pitch, roll) Euler angles of the body frame relative to the inertial frame, in the order $[\text{roll}, \text{pitch}, \text{yaw}] = [\phi, \theta, \psi]$. With $C$ the inertial-to-body direction cosine matrix of the unit quaternion and $R_i$ the elementary frame rotations,

$$
C = R_1(\phi)\,R_2(\theta)\,R_3(\psi), \qquad
\phi = \operatorname{atan2}\big(2(yz - wx),\, 1 - 2(x^2 + y^2)\big), \quad
\theta = \arcsin\big(-2(wy + xz)\big), \quad
\psi = \operatorname{atan2}\big(2(xy - wz),\, 1 - 2(y^2 + z^2)\big).
$$

A body yawed by $+90^\circ$ about $+z$ therefore has $\mathbf{q} = [\cos 45^\circ, 0, 0, -\sin 45^\circ]$ and returns $\psi = +\pi/2$. Pitch lies in $[-\pi/2, \pi/2]$ and its sine is clamped to $[-1, 1]$ against round-off. At $\theta = \pm\pi/2$ (gimbal lock) roll and yaw are not separately defined: the output is finite, but only the pitch is meaningful. These are the angles drawn by `EulerAnglePlot`.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.helpers.math.derivatives
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::math

.. cpp:function:: Eigen::Vector4d quaternion_derivative(const Eigen::Vector4d &q, const Eigen::Vector3d &omega)

   Compute the time derivative of the attitude quaternion.

.. cpp:function:: Eigen::Matrix<double, 4, 3> quaternion_rate_matrix(const Eigen::Vector4d &q)

   Compute the 4x3 quaternion rate matrix G(q).

.. cpp:function:: Eigen::Vector3d angular_velocity_from_quaternion_derivative(const Eigen::Vector4d &q, const Eigen::Vector4d &qdot)

   Recover body angular velocity from a quaternion and its time derivative.

.. cpp:function:: Eigen::Matrix4d quaternion_normalization_jacobian(const Eigen::Vector4d &quaternion)

   Compute the 4x4 Jacobian of q / ||q|| with respect to q.

.. cpp:function:: Eigen::Matrix<double, 3, 4> rotated_vector_quaternion_jacobian(const Eigen::Vector4d &q, const Eigen::Vector3d &vector)

   Compute the 3x4 Jacobian of a rotated vector with respect to the quaternion.

.. cpp:function:: Eigen::Vector3d quaternion_to_euler321(const Eigen::Vector4d &q)

   Convert a body-from-inertial attitude quaternion to the ZYX (3-2-1) Euler angles ``[roll, pitch, yaw]`` of the body relative to the inertial frame.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: quaternion_derivative_native(q: [f64; 4], w: [f64; 3]) -> [f64; 4]

   Compute the time derivative of the attitude quaternion.

.. describe:: quaternion_rate_matrix_native(q: [f64; 4]) -> [[f64; 3]; 4]

   Compute the 4x3 quaternion rate matrix ``G(q)``.

.. describe:: angular_velocity_from_quaternion_derivative_native(q: [f64; 4], qd: [f64; 4]) -> [f64; 3]

   Recover body angular velocity from a quaternion and its time derivative.

.. describe:: quaternion_normalization_jacobian_native(q: [f64; 4]) -> Result<[[f64; 4]; 4], &'static str>

   Compute the 4x4 Jacobian of ``q / ||q||`` with respect to ``q``.

.. describe:: rotated_vector_quaternion_jacobian_native(q: [f64; 4], v: [f64; 3]) -> [[f64; 4]; 3]

   Compute the 3x4 Jacobian of a rotated vector with respect to the quaternion.

.. describe:: quaternion_to_euler321_native(q: [f64; 4]) -> [f64; 3]

   Convert a body-from-inertial attitude quaternion to the ZYX (3-2-1) Euler angles ``[roll, pitch, yaw]`` of the body relative to the inertial frame.
```

:::

::::
