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

   Convert an attitude quaternion to ZYX (3-2-1) Euler angles.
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

   Convert an attitude quaternion to ZYX (3-2-1) Euler angles.
```

:::

::::
