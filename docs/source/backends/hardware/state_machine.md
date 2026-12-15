# State Machine

The base `StateMachine` stores an initial mode. Its Python `update()` raises `NotImplementedError`. Use the OBC or ADCS state machine for mode transitions in `simulate()`.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.state_machine.state_machine
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware

.. cpp:class:: StateMachine

   Base spacecraft mode state machine.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: trait StateMachine

   Base spacecraft mode state machine interface.
```

:::

::::
