# Internal State

`InternalState` stores the internal actuator state of the spacecraft, specifically the reaction wheel angular momentum vector:

$$\mathbf{h}_w = \begin{bmatrix} h_1 & h_2 & \dots & h_N \end{bmatrix}^T \in \mathbb{R}^N \quad [\mathrm{N\cdot m\cdot s}]$$

When constructing `WheelMomentumState` from Python on any backend, the wheel
order matches `subsystem.reaction_wheels`. Without speeds, each legacy wheel
contributes its stored `h` and each 3.0 wheel starts at rest. Supplying
`wheel_speed` in rad/s overrides stored momenta and requires
`rotational_inertia` on every wheel. Use `wheel_momentum=` without a subsystem
to supply momenta directly.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.state.internal_state
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni

.. cpp:struct:: InternalState

   Internal actuator state storing reaction wheel angular momenta.

   .. cpp:member:: Eigen::VectorXd wheel_momentum

      Reaction wheel angular momenta in N*m*s.

   .. cpp:function:: explicit InternalState(const Eigen::VectorXd &momentum = Eigen::VectorXd{})

      Construct an InternalState from a vector of reaction wheel angular momenta.

.. cpp:struct:: WheelMomentumState

   Subclass of ``InternalState`` representing reaction wheel momentum state.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct InternalState

   Internal actuator state storing reaction wheel angular momenta.

   :field wheel_momentum: ``Vec<f64>`` — Reaction wheel angular momenta in N*m*s.

.. describe:: fn InternalState::new(wheel_momentum: Vec<f64>) -> Result<Self, &'static str>

   Construct a validated ``InternalState`` from reaction wheel angular momenta.
```
:::

::::
