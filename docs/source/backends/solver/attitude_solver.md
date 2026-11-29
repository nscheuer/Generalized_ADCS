# Attitude Solver

The attitude solver wraps an attitude propagator (e.g., RK4, adaptive RK45, or reference attitude) for split-mode simulation with a positive finite time step $\Delta t > 0$.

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
