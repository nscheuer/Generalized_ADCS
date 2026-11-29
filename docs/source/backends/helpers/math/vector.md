# Vector Algebra (`helpers.math.vector`)

Euclidean norms, normalization, 3D cross products, skew-symmetric matrices, and component-wise saturation.

## Mathematical Model

For $\mathbf{v} = [x, y, z]^T \in \mathbb{R}^3$, the skew-symmetric cross-product matrix $[\mathbf{v}]_\times$ satisfies $[\mathbf{v}]_\times \mathbf{u} = \mathbf{v} \times \mathbf{u}$:

$$
[\mathbf{v}]_\times =
\begin{bmatrix}
0 & -z & y \\
z & 0 & -x \\
-y & x & 0
\end{bmatrix}.
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.helpers.math.vector
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::math

.. cpp:function:: Eigen::Vector3d cross(const Eigen::Vector3d &left, const Eigen::Vector3d &right)

   Compute the 3D cross product.

.. cpp:function:: double norm(const Eigen::VectorXd &vector)

   Compute the Euclidean (L2) norm of a vector.

.. cpp:function:: Eigen::VectorXd normalize(const Eigen::VectorXd &vector)

   Normalize a vector, returning a zero vector if the norm is zero.

.. cpp:function:: Eigen::VectorXd unit(const Eigen::VectorXd &vector)

   Normalize a nonzero vector, throwing std::invalid_argument if zero.

.. cpp:function:: Eigen::Matrix3d skew(const Eigen::Vector3d &vector)

   Construct the 3x3 skew-symmetric matrix of a 3D vector.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: vector_norm(values: &[f64]) -> f64

   Compute the Euclidean (L2) norm of a vector.

.. describe:: vector_normalize(values: &[f64]) -> Vec<f64>

   Normalize a vector, returning a zero vector if the norm is zero.

.. describe:: vector_unit(values: &[f64]) -> Result<Vec<f64>, &'static str>

   Normalize a nonzero vector, returning an error if its norm is zero.

.. describe:: vector_skew(v: [f64; 3]) -> [[f64; 3]; 3]

   Construct the 3x3 skew-symmetric matrix of a 3D vector.
```

:::

::::
