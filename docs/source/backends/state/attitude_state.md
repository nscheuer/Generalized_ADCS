# Attitude State

`AttitudeState` represents the rotational state of the spacecraft using a Hamilton unit quaternion and body-frame angular velocity. The quaternion is $\mathbf{q}_{\mathcal{B}\leftarrow\mathcal{I}}$, scalar first: it rotates inertial components into body axes. $\boldsymbol{\omega}$ is the body angular velocity relative to inertial space, in body axes:

$$\mathbf{q} = \begin{bmatrix} q_w & q_x & q_y & q_z \end{bmatrix}^T, \quad \|\mathbf{q}\|_2 = 1$$

$$\boldsymbol{\omega} = \begin{bmatrix} \omega_x & \omega_y & \omega_z \end{bmatrix}^T \in \mathbb{R}^3 \quad [\mathrm{rad/s}]$$

When queried as a normalized array, any nonzero finite quaternion is normalized via $\hat{\mathbf{q}} = \mathbf{q} / \|\mathbf{q}\|_2$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.state.attitude_state
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni

.. cpp:struct:: AttitudeState

   Spacecraft attitude state consisting of orientation quaternion and angular rates.

   .. cpp:member:: Quaternion orientation

      Attitude orientation as a Hamilton quaternion ``[w, x, y, z]`` rotating inertial components into body axes.

   .. cpp:member:: Vector3 rates

      Body angular velocity vector in rad/s.

   .. cpp:function:: AttitudeState(const Quaternion &orientation_value, const Vector3 &rates_value)

      Construct an AttitudeState from orientation quaternion and angular rates.

   .. cpp:function:: Quaternion quaternion_array() const

      Return the normalized Hamilton quaternion ``[w, x, y, z]``.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct AttitudeState

   Spacecraft attitude state consisting of orientation quaternion and angular rates.

   :field orientation: ``Quaternion`` — Attitude orientation as a Hamilton quaternion ``[w, x, y, z]`` rotating inertial components into body axes.
   :field rates: ``Vector3`` — Body angular velocity vector in rad/s.

.. describe:: fn AttitudeState::new(orientation: Quaternion, rates: Vector3) -> Result<Self, &'static str>

   Construct a validated ``AttitudeState`` from orientation quaternion and angular rates.

.. describe:: fn AttitudeState::normalized_quaternion(&self) -> Result<Quaternion, &'static str>

   Return the normalized Hamilton quaternion ``[w, x, y, z]``.
```
:::

::::
