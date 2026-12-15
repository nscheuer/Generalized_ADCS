# Attitude Propagators

Attitude-only propagators advance the body-from-inertial quaternion $\mathbf{q} = [q_w, q_x, q_y, q_z]^T$, body angular velocity $\boldsymbol{\omega} \in \mathbb{R}^3$, and optional reaction wheel momenta $\mathbf{h}_w$ while holding the orbital position and velocity fixed (or evaluating prescribed reference frames along a Keplerian orbit).

## Mathematical Model

### Rigid-Body + Reaction Wheel Dynamics (RK4 / Adaptive RK45)

Quaternion kinematics and Euler's rotational equations:

$$\dot{\mathbf{q}} = -\frac{1}{2}\begin{bmatrix}0 \\ \boldsymbol{\omega}\end{bmatrix} \otimes \mathbf{q}, \qquad \mathbf{J}_{\text{bus}}\dot{\boldsymbol{\omega}} = \boldsymbol{\tau}_{\text{ext}} + \sum_w u_w \hat{\mathbf{a}}_w - \boldsymbol{\omega} \times \Big(\mathbf{J}\boldsymbol{\omega} + \sum_w h_w \hat{\mathbf{a}}_w\Big), \qquad \dot{h}_w = -u_w - I_w\,\hat{\mathbf{a}}_w \cdot \dot{\boldsymbol{\omega}},$$

with $\mathbf{J}_{\text{bus}} = \mathbf{J} - \sum_w I_w \hat{\mathbf{a}}_w \hat{\mathbf{a}}_w^T$. Each wheel $w$ has spin axis $\hat{\mathbf{a}}_w$ and rotor inertia $I_w$; $u_w$ is the commanded wheel torque, i.e. the torque the wheel applies to the body, and $h_w$ is the rotor momentum relative to the body (see [Actuators](../hardware/actuators.md)).

Here $\mathbf{q} = \mathbf{q}_{\mathcal{B}\leftarrow\mathcal{I}}$ is the scalar-first Hamilton quaternion that maps inertial components to body components, and $\boldsymbol{\omega}$ is the body rate expressed in the body frame; equivalently $\dot{\mathbf{q}} = \tfrac{1}{2}\,\mathbf{q} \otimes [0;\, -\boldsymbol{\omega}^{\mathcal{I}}]$.

### Prescribed Reference Attitude

For nadir, along-track, or Sun-pointing modes, the body triad $\{\hat{\mathbf{b}}_x, \hat{\mathbf{b}}_y, \hat{\mathbf{b}}_z\}$ is constructed analytically from the instantaneous orbital position $\mathbf{r}$, velocity $\mathbf{v}$, and Sun vector $\mathbf{r}_\odot$, and the body angular rate is obtained from the time derivative of the triad.

## Selecting an attitude propagator

For portable runs, pass the propagator to the solver and call `simulate()`. The following table describes the Python interfaces exposed by the backend modules. A configuration object selects the native algorithm even when it has no standalone stepping method.

| Class | Python | C++ | Rust |
|---|---|---|---|
| `RK4AttitudePropagator` | `step`, `integrate` | `step`, `integrate` | Configuration only |
| `ReferenceAttitudePropagator` | Configuration only | Configuration only | Configuration only |
| `AdaptiveRK45AttitudePropagator` | `step` | Unavailable | Unavailable |

The two orbital propagators (Keplerian and SGP4) and both coupled propagators (RK4 and DOP853) expose `step` and `integrate` in all three backend modules.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.propagation.attitude_propagators.rk4_attitude_propagator
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.propagation.attitude_propagators.reference_attitude_propagator
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.propagation.attitude_propagators.adaptive_rk45_attitude_propagator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::propagation

.. cpp:class:: ReferenceAttitudePropagator

   Prescribed nadir, along-track, or Sun-pointing attitude propagator.

.. cpp:class:: SimulationSampler

   Per-simulation sensor sampler and attitude estimator runner.

.. cpp:function:: Vector rk4_attitude_step(const Vector &state, double julian_date, double step_seconds, const Runtime &runtime)

   Advance attitude and wheel states by one fixed RK4 step with the orbit frozen at the input state.

.. cpp:function:: Vector rk4_attitude_step_on_orbit(const Vector &state, double julian_date, double step_seconds, const Runtime &runtime, const Eigen::Vector3d &mid_position, const Eigen::Vector3d &mid_velocity, const Eigen::Vector3d &end_position, const Eigen::Vector3d &end_velocity)

   Advance attitude and wheel states by one fixed RK4 step with the orbit given at the stage times: the input state at stage 1, the midpoint orbit at stages 2 and 3, and the end orbit at stage 4. The split solver uses this step.

.. cpp:function:: Trajectory integrate_attitude_rk4(Vector state, double julian_date, double step_seconds, double final_seconds, const Runtime &runtime, std::size_t record_every = 1)

   Integrate attitude-only dynamics with fixed-step RK4.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: attitude_propagators

   Native Rust attitude propagator bindings exposed to Python via PyO3.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Adaptive Rk45 Attitude Propagator <../python_reference/propagation/attitude_propagators/adaptive_rk45_attitude_propagator>
Reference Attitude Propagator <../python_reference/propagation/attitude_propagators/reference_attitude_propagator>
Rk4 Attitude Propagator <../python_reference/propagation/attitude_propagators/rk4_attitude_propagator>
```

<!-- Python module pages: generated end -->
