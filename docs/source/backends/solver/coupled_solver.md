# Coupled Solver

The coupled solver wraps a joint orbit-attitude propagator (e.g., RK4 or DOP853) and advances the full state $\mathbf{x}(t)$ over $[0, t_f]$ with $0 \le t_f < \infty$.

## Mathematical Model

The coupled 6-DOF state vector $\mathbf{x} = [\mathbf{q}^T, \boldsymbol{\omega}^T, \mathbf{r}^T, \mathbf{v}^T, \mathbf{h}_w^T]^T$ combines the body-from-inertial attitude quaternion $\mathbf{q} = \mathbf{q}_{\mathcal{B}\leftarrow\mathcal{I}}$ (scalar-first Hamilton), body angular velocity $\boldsymbol{\omega}$, inertial position $\mathbf{r}$ (with $r = \|\mathbf{r}\|_2$), inertial velocity $\mathbf{v}$, and reaction wheel momenta $\mathbf{h}_w$, one entry $h_w$ per wheel. Its coupled translational, rotational, and wheel-momentum dynamics are governed by:

$$
\dot{\mathbf{r}} = \mathbf{v}, \qquad
\dot{\mathbf{v}} = -\frac{\mu}{r^3}\mathbf{r} + \mathbf{a}_{\text{pert}}(\mathbf{x}, t)
$$

$$
\dot{\mathbf{q}} = -\frac{1}{2}\begin{bmatrix}0 \\ \boldsymbol{\omega}\end{bmatrix} \otimes \mathbf{q}, \qquad
\mathbf{J}_{\text{bus}}\dot{\boldsymbol{\omega}} = \boldsymbol{\tau}_{\text{ext}}(\mathbf{x}, t) + \sum_w u_w \hat{\mathbf{a}}_w + \mathbf{u}_{\text{other}} - \boldsymbol{\omega} \times \Big(\mathbf{J}\boldsymbol{\omega} + \sum_w h_w \hat{\mathbf{a}}_w\Big)
$$

$$
\dot{h}_w = -u_w - I_w\,\hat{\mathbf{a}}_w \cdot \dot{\boldsymbol{\omega}}
$$

where $\mu$ is the gravitational parameter, $\mathbf{a}_{\text{pert}}$ is the total perturbing acceleration, $\mathbf{J}$ is the spacecraft inertia tensor including the wheels, $\boldsymbol{\tau}_{\text{ext}}$ is the external disturbance torque, and $\mathbf{u}_{\text{other}}$ represents any non-wheel control torques (e.g., magnetorquers or thrusters). Wheel $w$ has spin axis $\hat{\mathbf{a}}_w$ and rotor inertia $I_w$, applies the torque $u_w$ to the body, and has momentum $h_w$ relative to the body. $\mathbf{J}_{\text{bus}} = \mathbf{J} - \sum_w I_w \hat{\mathbf{a}}_w \hat{\mathbf{a}}_w^T$ leaves out the rotors' inertia about their spin axes.

With `CoupledRK4Propagator` the solver takes fixed RK4 steps of `dt` with no error control. See {ref}`RK4 step size <rk4-step-size>` for choosing `dt`.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.solver.coupled_solver
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::solver

.. cpp:struct:: template <typename Propagator> CoupledSolver

   Native solver that owns a coupled orbit-attitude propagator.

   .. cpp:function:: CoupledSolver(Propagator propagator_value, double final_time, bool show_progress = true, int chunk_steps = 500)

      Construct and validate a CoupledSolver.

   .. cpp:function:: auto dt() const

      Return the propagator time step in seconds.

   .. cpp:function:: template <typename State, typename Satellite, typename Environment, typename Dynamics> decltype(auto) step(State &&state, Satellite &&satellite, Environment &&environment, Dynamics &&dynamics) const

      Advance the coupled orbit and attitude by one propagator step.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct CoupledSolverConfig

   Rust-native configuration for coupled propagation.

   :field final_time: Finite nonnegative final simulation time in seconds (:type:`f64`).
   :field progress: Whether to display progress updates (:type:`bool`).
   :field progress_chunk_steps: Number of steps between progress updates (:type:`usize`).

.. describe:: fn CoupledSolverConfig::new(final_time: f64, progress: bool, progress_chunk_steps: usize) -> Result<Self, String>

   Validate and construct a coupled solver configuration.
```

:::

::::
