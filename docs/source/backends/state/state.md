# Composite State

`State` aggregates the spacecraft's attitude, orbital, and internal actuator states into a single state vector:

$$\mathbf{x} = \begin{bmatrix} \mathbf{q} \\ \boldsymbol{\omega} \\ \mathbf{r} \\ \mathbf{v} \\ \mathbf{h}_w \end{bmatrix}$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.state.state
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni

.. cpp:struct:: State

   Composite spacecraft state combining attitude, orbital, and internal states.

   .. cpp:member:: AttitudeState attitude

      Spacecraft attitude state.

   .. cpp:member:: OrbitalState orbit

      Spacecraft orbital state.

   .. cpp:member:: InternalState internal

      Internal actuator state.

   .. cpp:function:: State(const AttitudeState &attitude_value, const OrbitalState &orbit_value, const InternalState &internal_value = InternalState{})

      Construct a composite State from attitude, orbital, and internal states.

   .. cpp:function:: void check_wheel_count(const std::optional<std::size_t> &count) const

      Validate that the internal wheel momentum vector matches the expected wheel count.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct State

   Composite spacecraft state combining attitude, orbital, and internal states.

   :field attitude: ``AttitudeState`` — Spacecraft attitude state.
   :field orbit: ``OrbitalState`` — Spacecraft orbital state.
   :field internal: ``InternalState`` — Internal actuator state.

.. describe:: fn State::new(attitude: AttitudeState, orbit: OrbitalState, internal: InternalState) -> Self

   Construct a composite ``State`` from attitude, orbital, and internal states.

.. describe:: fn State::validate_wheel_count(&self, wheel_count: usize) -> Result<(), String>

   Validate that the internal wheel momentum vector matches ``wheel_count``.

.. describe:: fn State::normalized_quaternion(&self) -> Result<[f64; 4], &'static str>

   Return the normalized attitude Hamilton quaternion ``[w, x, y, z]``.

.. describe:: fn State::cartesian_orbit(&self) -> Result<([f64; 3], [f64; 3]), &'static str>

   Return the Cartesian ``(position, velocity)`` vectors of the orbital state.
```
:::

::::
