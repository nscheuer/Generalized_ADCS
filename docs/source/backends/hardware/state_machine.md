# State Machine

The top-level `StateMachine` base class tracks the active operational mode of the spacecraft and advances mode logic at each simulation step.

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
