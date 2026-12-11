# Custom controllers

Use `CustomController(kernel, params=(), state_size=0)` to run your own control law
on the Python backend. Supply a Python function that Numba can compile in
nopython mode, or an existing `@njit` function. The C++ and Rust backends reject
this controller at setup.

For a single reaction wheel aligned with body +z, a proportional law can slow
the spacecraft's spin by commanding torque opposite to its z rate.

```python
from GenADCS import ADCSSubsystem, CustomController, ReactionWheel

def damp_spin(inputs, state, wheel_torque, magnetic_dipole):
    wheel_torque[0] = -inputs.params[0] * inputs.rate[2]

wheel = ReactionWheel(
    position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 1.0),
    rotational_inertia=0.001, max_torque=0.01, max_momentum=0.02,
)
controller = CustomController(damp_spin, params=(0.05,))
adcs = ADCSSubsystem(reaction_wheels=[wheel], controller=controller, N=2)
```

Pass the controller directly to `ADCSSubsystem`. If you use a state machine,
select it in the active `ADCSMode`, which takes precedence over the subsystem
controller. With a 0.05 s integration step and `N=2`, this law runs at 0 s,
0.1 s, 0.2 s, and so on. The simulator holds the commands between ticks.
Run the complete example from the repository root. The initial torque of
−0.005 N·m reduces the body rate, and the torque decreases in magnitude as
the spin slows.

```console
$ python GenADCS/examples/hardware/ADCS_subsystem/controllers/example_custom_controller.py
Initial wheel command = -0.0050 N m
Body z rate = 0.1000 -> 0.0016 rad/s
```

## Prototyping with ordinary Python

If your controller uses a library that Numba cannot compile, start a fresh
Python process with `NUMBA_DISABLE_JIT=1` set before importing GenADCS.
For example, on macOS or Linux run `NUMBA_DISABLE_JIT=1 python my_scenario.py`.
This disables compilation for the entire simulation and can be much slower.
Use short runs while prototyping. For compiled runs, unset the variable and
use a Numba-compatible function.

## Writing the control law

Treat `inputs` as read-only. The simulator supplies these fields on each tick.

| Field | Meaning |
|---|---|
| `time_s`, `dt` | Elapsed simulation time and ADCS period, both in seconds |
| `attitude`, `rate` | Scalar-first body-from-inertial quaternion and body rate in rad/s. The controller receives the estimate when an estimator is configured and the simulated state otherwise. |
| `goal_attitude`, `goal_rate` | Active quaternion and rate targets. Unset targets contain NaNs. |
| `wheel_momenta` | Stored momentum per wheel in N·m·s |
| `readings`, `sensor_offsets` | Packed sensor readings and their starting indices in configured sensor order. For a three-axis sensor at index `i`, use `j = inputs.sensor_offsets[i]` and `inputs.readings[j:j+3]`. |
| `wheel_axes`, `mtq_axes` | One body-frame unit vector per actuator, stored by row |
| `wheel_max_torque`, `mtq_max_dipole` | Effective limits in N·m and A·m², zero for disabled actuators |
| `params` | The finite, one-dimensional parameter vector supplied to `CustomController` |

Use the `state` array for memory between ticks, such as an integral error.
Its `state_size` entries start at zero for each run and reset on a controller
switch. Each mode registers its own controller, so switching modes resets
the state even when the modes share a `CustomController` instance.

Write commands into the zeroed `wheel_torque` (N·m) and `magnetic_dipole`
(A·m²) arrays in configured actuator order and return `None`. A positive wheel
command applies positive torque to the body along the wheel axis. GenADCS
rejects non-finite commands and clips each channel to its effective limit.
To inspect the commands, request `commanded_wheel_torque=True` or
`commanded_magnetic_dipole=True` in `ResultsFormat`.

## API reference

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.custom
   :members: CustomController, ControllerInput
```
