# Internal State

`InternalState` stores the internal actuator state of the spacecraft, specifically the reaction wheel angular momentum vector:

$$\mathbf{h}_w = \begin{bmatrix} h_1 & h_2 & \dots & h_N \end{bmatrix}^T \in \mathbb{R}^N \quad [\mathrm{N\cdot m\cdot s}]$$

Each $h_i$ is the spin-axis momentum of rotor $i$ relative to the body,
$h_i = I_{w,i}\,\Omega_i$ with $\Omega_i$ the rotor speed relative to the body.
The spacecraft inertia $\mathbf{J}$ includes the rotors, so the total angular
momentum about the centre of mass is
$\mathbf{H} = \mathbf{J}\boldsymbol{\omega} + \mathbf{A}^T \mathbf{h}_w$, where row
$i$ of $\mathbf{A} \in \mathbb{R}^{N \times 3}$ is the unit spin axis of wheel $i$.

When constructing `WheelMomentumState` from Python on any backend, the wheel
order matches `subsystem.reaction_wheels`. Without speeds, each legacy wheel
contributes its stored `h` and each 3.0 wheel starts at rest. Supplying
`wheel_speed` in rad/s overrides stored momenta and requires
`rotational_inertia` on every wheel. Use `wheel_momentum=` without a subsystem
to supply momenta directly.

## Changing the initial momentum

On every backend, reading `state.internal.wheel_momentum` gives a read-only
NumPy array. To edit a wheel before a run, copy the array and assign the
complete vector back in wheel order.

```python
momentum = state.internal.wheel_momentum.copy()
momentum[0] = 0.008  # N m s
state.internal.wheel_momentum = momentum
```

Replacement copies the input. It must be one-dimensional and finite.
The wheel count is checked against the spacecraft during setup.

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
