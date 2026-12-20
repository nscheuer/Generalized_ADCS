# ADCS Subsystem

The `ADCSSubsystem` aggregates the spacecraft's attitude sensors, actuators (reaction wheels and magnetorquers), attitude estimator, attitude/detumbling controllers, pointing goals, and ADCS mode state machine.

## Configuring hardware and modes

The Python interface accepts lists or tuples for `sensors`, `reaction_wheels`,
`magnetorquers` and `thrusters`. It stores a tuple of the supplied devices,
so changes to the original list cannot change device order. To add a sensor
before a run, use `adcs.sensors = (*adcs.sensors, gyro)`. Calling
`adcs.sensors.append(gyro)` raises an error on every backend. Device objects
keep their identity and their own configuration APIs.

An `ADCSStateMachine` fixes the initial mode, modes, mode settings and
its direct mode/goal timeline at construction. To schedule mission
telecommands between runs, edit the [OBC timeline](obc_subsystem.md).

## Choosing an orientation

The meaning of `orientation` depends on the object. Quaternions use Hamilton
order `[w, x, y, z]`. Positions on the spacecraft are in body axes in metres.

| Object | What to pass |
| --- | --- |
| `AttitudeState` | A quaternion taking inertial components into body axes. |
| Mounted sensor | A body-to-sensor quaternion. The misalignment quaternion acts after it. A GNSS receiver reports inertial vectors directly. |
| Wheel, magnetorquer or thruster | A finite nonzero body-frame direction vector. Setup normalizes it. For a thruster, the three misalignment angles in radians then rotate that direction by `Rz @ Ry @ Rx`. |
| `SatellitePanel` | Extrinsic XYZ angles `(roll, pitch, yaw)` in radians. The outward normal is `Rz @ Ry @ Rx` applied to local +Z. |

For example, `(0, 0, 0)` puts a panel normal along body +Z. A wheel spinning
about that axis needs a direction such as `(0, 0, 1)`. A sensor aligned
with the body uses `[1, 0, 0, 0]`.

`ReactionWheel.misalignment` is not modelled, and simulation setup rejects
a nonzero value on every backend. To simulate a misaligned wheel, give the
real satellite the tilted `orientation` and keep the nominal axis in the
filter's model satellite (`model_satellite` or `estimator_models`).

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
