# Uncoupled & Top-Level Propagation

Top-level propagation orchestrates either **uncoupled** simulations (Keplerian orbit + prescribed reference or RK4 attitude) or **coupled** 6-DOF simulations, optionally sampling sensors, running attitude estimators, and executing closed-loop OBC/ADCS control.

## Mathematical Model

In an uncoupled simulation over $t \in [0, t_f]$ with step $\Delta t$:

1. **Orbital state** $(\mathbf{r}, \mathbf{v})$ is advanced analytically via two-body Keplerian universal variables:
   $$\ddot{\mathbf{r}} = -\frac{\mu}{\|\mathbf{r}\|^3}\mathbf{r}.$$
2. **Attitude state** $(\mathbf{q}, \boldsymbol{\omega}, \mathbf{h}_w)$ is either evaluated from a prescribed reference frame (nadir, along-track, or Sun pointing) or integrated with fixed-step RK4. Each RK4 stage evaluates the torques with the Keplerian orbit at its own stage time ($t_n$, $t_n + \Delta t/2$, $t_n + \Delta t$), so the attitude stays 4th-order accurate under position-dependent torques.
3. **Closed-loop control** (when active) updates the OBC mode, ADCS state machine, and controller torque commands at configured tick intervals.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.propagation.propagator
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.propagation.uncoupled
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::propagation

.. cpp:class:: ControlLoopContext

   Runtime context for closed-loop OBC, ADCS state machine, and controller execution.

.. cpp:function:: SeparateTrajectory integrate_separate_reference(const Eigen::VectorXd &initial, double mu, double initial_julian_date, double dt, double tf, int record_every, const std::string &mode, const SeparateProgress &progress = {})

   Integrate separate Keplerian orbit and reference attitude trajectory.

.. cpp:function:: SeparateTrajectory integrate_uncoupled(const Eigen::VectorXd &initial, double mu, double initial_julian_date, double dt, double tf, int record_every, const std::string &mode, const SeparateProgress &progress, Runtime *runtime, SimulationSampler *sampler = nullptr, int sensor_every = 1, ControlLoopContext *ctrl_ctx = nullptr)

   Integrate uncoupled orbit and attitude (reference or RK4) with optional sampling and control loop.

.. cpp:function:: SeparateTrajectory integrate_separate_rk4(const Eigen::VectorXd &initial, double mu, double initial_julian_date, double dt, double tf, int record_every, Runtime &runtime, const SeparateProgress &progress = {}, SimulationSampler *sampler = nullptr, int sensor_every = 1, ControlLoopContext *ctrl_ctx = nullptr)

   Integrate separate Keplerian orbit and RK4 attitude dynamics.

.. cpp:function:: SeparateSimulation simulate_uncoupled(const Eigen::VectorXd &initial, double mu, double epoch, double dt, double tf, int record_every, Runtime &runtime, std::vector<omni::hardware::Sensor> sensors, const omni::hardware::estimator::AttitudeEstimator *estimator, int sensor_every, std::uint64_t seed, std::set<std::string> fields, const std::string &attitude_mode, bool progress = false, std::size_t chunk_steps = 500, ControlLoopContext *ctrl_ctx = nullptr)

   Run an uncoupled simulation with sensors, estimator, and optional control loop.

.. cpp:function:: SeparateSimulation simulate_coupled(const Eigen::VectorXd &initial, double epoch, double dt, double tf, int record_every, Runtime &runtime, std::vector<omni::hardware::Sensor> sensors, const omni::hardware::estimator::AttitudeEstimator *estimator, int sensor_every, std::uint64_t seed, std::set<std::string> fields, bool adaptive, double rtol, Vector atol, double max_step, double min_step, bool progress, std::size_t chunk_steps, ControlLoopContext *ctrl_ctx = nullptr)

   Run a coupled 6-DOF simulation (RK4 or adaptive DOP853) with sensors, estimator, and optional control loop.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: separate_solver

   Native Rust separate-solver bindings exposed to Python via PyO3.
```

:::

::::
