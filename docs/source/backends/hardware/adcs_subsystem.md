# ADCS Subsystem

The `ADCSSubsystem` aggregates the spacecraft's attitude sensors, actuators (reaction wheels and magnetorquers), attitude estimator, attitude/detumbling controllers, pointing goals, and ADCS mode state machine.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.adcs_subsystem
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.state_machine
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware

.. cpp:struct:: ADCSSubsystem

   Attitude Determination and Control System subsystem container.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct ADCSSubsystem

   Attitude Determination and Control System subsystem container.
```

:::

::::
