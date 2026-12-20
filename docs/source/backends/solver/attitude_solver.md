# Attitude Solver

For split simulation, `simulate()` accepts `RK4AttitudePropagator` or `ReferenceAttitudePropagator` with a finite step $\Delta t > 0$. The adaptive RK45 attitude propagator is a placeholder.

## Mathematical Model

Let $\mathbf{q} = [q_w, q_x, q_y, q_z]^T$ be the body-from-inertial attitude quaternion $\mathbf{q}_{\mathcal{B}\leftarrow\mathcal{I}}$ (scalar-first Hamilton) and $\boldsymbol{\omega} \in \mathbb{R}^3$ be the body angular velocity. The rotational state evolves under quaternion kinematics and Euler's rotational equation for a rigid spacecraft with inertia tensor $\mathbf{J}$, external torque $\boldsymbol{\tau}_{\text{ext}}$, control torque $\boldsymbol{\tau}_{\text{ctrl}}$ (including the reaction wheels), and total reaction wheel angular momentum $\mathbf{h}_w$:

$$
\dot{\mathbf{q}} = -\frac{1}{2}\begin{bmatrix}0 \\ \boldsymbol{\omega}\end{bmatrix} \otimes \mathbf{q}, \qquad
\mathbf{J}_{\text{bus}}\dot{\boldsymbol{\omega}} = \boldsymbol{\tau}_{\text{ext}} + \boldsymbol{\tau}_{\text{ctrl}} - \boldsymbol{\omega} \times (\mathbf{J}\boldsymbol{\omega} + \mathbf{h}_w)
$$

$\mathbf{J}_{\text{bus}}$ is $\mathbf{J}$ without the wheel rotors' inertia about their spin axes. See [Attitude propagators](../propagation/attitude_propagators.md) for its definition and the wheel momentum equation.

The attitude state is $\mathbf{x} = [\mathbf{q}^T, \boldsymbol{\omega}^T, h_1, \dots, h_m]^T$, where $h_j$ is the momentum of wheel $j$ (spin axis $\hat{\mathbf{a}}_j$) relative to the body, so $\mathbf{h}_w = \sum_j h_j \hat{\mathbf{a}}_j$. With $\dot{\mathbf{x}} = \mathbf{f}(t, \mathbf{x})$, a fixed-step 4th-order Runge-Kutta (RK4) step of size $\Delta t$ advances $\mathbf{x}_n$ to $\mathbf{x}_{n+1}$ via:

$$
\begin{aligned}
\mathbf{k}_1 &= \mathbf{f}(t_n, \mathbf{x}_n), \\
\mathbf{k}_2 &= \mathbf{f}\!\left(t_n + \frac{\Delta t}{2},\, \mathbf{x}_n + \frac{\Delta t}{2}\mathbf{k}_1\right), \\
\mathbf{k}_3 &= \mathbf{f}\!\left(t_n + \frac{\Delta t}{2},\, \mathbf{x}_n + \frac{\Delta t}{2}\mathbf{k}_2\right), \\
\mathbf{k}_4 &= \mathbf{f}(t_n + \Delta t,\, \mathbf{x}_n + \Delta t\,\mathbf{k}_3), \\
\mathbf{x}_{n+1} &= \mathbf{x}_n + \frac{\Delta t}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right)
\end{aligned}
$$

followed by quaternion renormalization $\mathbf{q}_{n+1} \leftarrow \mathbf{q}_{n+1} / \|\mathbf{q}_{n+1}\|_2$.

In split mode the torques depend on the orbit. Each RK4 stage uses the
position and velocity from the selected Keplerian or SGP4 propagator.
Stage $\mathbf{k}_1$ uses $t_n$, stages $\mathbf{k}_2$ and $\mathbf{k}_3$
use $t_n + \Delta t/2$, and stage $\mathbf{k}_4$ uses $t_n + \Delta t$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.solver.attitude_solver
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::solver

.. cpp:struct:: RK4AttitudeConfiguration

   Configuration for fixed-step RK4 attitude propagation.

.. cpp:class:: AttitudeSolver

   Owns a native attitude propagator and forwards solver operations to it.

   .. cpp:function:: explicit AttitudeSolver(double step_seconds)

      Construct an AttitudeSolver with the given step size in seconds.

   .. cpp:function:: AttitudeSolver(double step_seconds, const std::string &mode)

      Construct an AttitudeSolver with the given step size and mode string.

   .. cpp:function:: double dt() const noexcept

      Return the propagator time step in seconds.

   .. cpp:function:: bool is_reference() const noexcept

      Return true if using a reference attitude propagator.

   .. cpp:function:: int mode() const noexcept

      Return the integer mode identifier.

   .. cpp:function:: propagation::Trajectory integrate_rk4(const propagation::Vector &state, double initial_julian_date, double tf, const propagation::Runtime &runtime, std::size_t record_every) const

      Integrate attitude dynamics using RK4 from initial_julian_date to tf.

   .. cpp:function:: void apply_reference(Eigen::Ref<Eigen::MatrixXd> states, const std::vector<double> &times, double initial_julian_date, double mu) const

      Apply the reference attitude profile to a trajectory state matrix.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct AttitudeSolverConfig

   Native attitude solver configuration.

   :field dt: Positive finite time step in seconds (:type:`f64`).

.. describe:: fn AttitudeSolverConfig::new(dt: f64) -> Result<Self, String>

   Validate and construct an attitude solver configuration with a positive finite time step.
```

:::

::::
