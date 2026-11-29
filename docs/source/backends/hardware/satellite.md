# Satellite

The top-level `Satellite` container binds together the spacecraft structural geometry $G$, the Attitude Determination and Control System (ADCS) subsystem, an optional On-Board Computer (OBC) subsystem, and the spacecraft mode state machine.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.satellite
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware

.. cpp:struct:: Satellite

   Top-level satellite hardware configuration binding geometry, ADCS, OBC, and state machine.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct Satellite<G, A, S>

   Satellite configuration containing geometry, ADCS, and state-machine values.

   :field geometry: Structural geometry and mass properties.
   :field adcs: ADCS subsystem configuration.
   :field state_machine: Spacecraft mode state machine.

.. describe:: fn Satellite::new(geometry: G, adcs: A, state_machine: S) -> Self

   Construct a new ``Satellite`` from geometry, ADCS, and state-machine components.

.. describe:: fn Satellite::into_parts(self) -> (G, A, S)

   Decompose the satellite into ``(geometry, adcs, state_machine)``.
```

:::

::::
