# Custom controllers

## Bring a regular Python controller

Pass your function, bound method or callable object to **`CustomController.from_python(fn)`**.
Use `simulate(..., backend="Python")` and leave `NUMBA_DISABLE_JIT` unset.
You can call ordinary Python libraries inside the controller. No Numba decorator
or simulator changes are required.

Suppose you already have a function that computes torque from the spin rate
about body +z. A short adapter connects that function to a single +z wheel.

```python
from GenADCS import ADCSSubsystem, CustomController, ReactionWheel

def my_damper(rate_z, gain):
    return -gain * rate_z

def control(inputs, state, wheel_torque, magnetic_dipole):
    wheel_torque[0] = my_damper(inputs.rate[2], inputs.params[0])

controller = CustomController.from_python(control, params=(0.05,))

wheel = ReactionWheel(
    position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 1.0),
    rotational_inertia=0.001, max_torque=0.01, max_momentum=0.02,
)
adcs = ADCSSubsystem(reaction_wheels=[wheel], controller=controller, N=2)
```

Your existing function can return a torque. The adapter writes commands
into the supplied arrays and returns `None`. With an RK4 step of 0.05 s and
`N=2`, the controller runs at 0, 0.1, 0.2 s and so on. GenADCS holds the
commands between ticks. The complete example records the tick times in a
Python list. Run it from the repository root.

```console
$ python GenADCS/examples/hardware/ADCS_subsystem/controllers/example_custom_controller.py
Python calls = 81 from 0.0 to 8.0 s
Initial wheel command = -0.0050 N m
Body z rate = 0.1000 -> 0.0016 rad/s
```

## What stays compiled?

The Python backend keeps the numerical integration loop, dynamics, sensor
models, estimator and mode logic compiled. On each ADCS tick it selects the
active mode's controller. Without a state machine it uses `adcs.controller`.

| Active controller | What runs on that tick |
|---|---|
| `BDot`, `BCross`, `Lovera`, `Wisniewski`, `MagSpin` or `AttitudeController` | The existing compiled implementation runs directly. |
| `CustomController(fn)` | Numba compiles the law. Use a Numba-compatible function or an existing `@njit` function. Decorate any user-defined helpers with `@njit`. Incompatible code raises a compilation error. |
| `CustomController.from_python(fn)` | A compiled wrapper uses [Numba's object mode](https://numba.readthedocs.io/en/stable/user/withobjmode.html) to call ordinary Python once. The simulator waits for the callback, then resumes compiled command limiting and propagation. Exceptions stop the run. |

For example, on a spacecraft with a magnetometer and magnetorquers, use
`ADCSMode("detumble", controller=BDot(5e4))` and
`ADCSMode("track", controller=controller)` in the same state machine. Only
the tracking ticks call your Python function. Solver substeps and result
recording do not trigger extra calls.

The C++ and Rust backends reject both forms of custom controller during setup.
Setting `NUMBA_DISABLE_JIT=1` disables compilation for the whole Python process,
including all built-in modes. Reserve it for debugging.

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

Use `state_size` to allocate memory between ticks, such as an integral error.
For example, `CustomController.from_python(control, state_size=3)` supplies
three floating-point values in `state`.
Its `state_size` entries start at zero for each run and reset on a controller
switch. Each mode registers its own controller, so switching modes resets
the state even when the modes share a `CustomController` instance.
Python object attributes and closure variables keep their own lifetimes.
Copy any state or command arrays you want to log, since GenADCS reuses them.

Saved results omit your controller code and any objects it captures.
For both compiled and regular Python controllers, keep your original law.
After `satellite_result.to_satellite()`, set
`satellite.adcs.controller = original_controller` before rerunning. For a
mode schedule, set `satellite.adcs.state_machine = original_machine` to
reattach every law.

The versioned satellite JSON format keeps parameters, state size, modes,
goals and hardware masks. Replay stops before integration if a law is
missing. Earlier builds retain mode information for plots and substitute
`NoController` in the metadata copy. They do not restore the controller or
mode schedule automatically.

Write commands into the zeroed `wheel_torque` (N·m) and `magnetic_dipole`
(A·m²) arrays in configured actuator order and return `None`. A positive wheel
command applies positive torque to the body along the wheel axis. GenADCS
rejects non-finite commands and clips each channel to its effective limit.
To inspect the commands, request `commanded_wheel_torque=True` or
`commanded_magnetic_dipole=True` in `ResultsFormat`.

## How much does the Python call cost?

In the single-wheel example the callback added about **4 µs per active tick**,
including the simple damping calculation. Expensive work inside your function
adds to this time. The percentage depends on the controller frequency and on
the work the rest of the simulation does.

The table shows median wall time in milliseconds for **600 simulated seconds**
with coupled RK4 and a 0.05 s step. Each pair uses the same law and ADCS rate.
The first two timings use simulated rates. The last two add a gyroscope and
multiplicative extended Kalman filter (MEKF).

| ADCS rate | Compiled (ms) | Callback (ms) | Increase | MEKF compiled (ms) | MEKF callback (ms) | MEKF increase |
|---:|---:|---:|---:|---:|---:|---:|
| 20 Hz | 149.3 | 198.4 | 33% | 215.1 | 271.2 | 26% |
| 10 Hz | 107.9 | 134.5 | 25% | 140.7 | 169.2 | 20% |
| 2 Hz | 70.4 | 76.6 | 9% | 81.1 | 88.0 | 9% |
| 1 Hz | 65.8 | 67.9 | 3% | 71.8 | 74.6 | 4% |

These are the initial measurements of the wrapper used by `from_python`.
At 10 Hz, disabling JIT globally took **1,611.7 ms** for the wheel case,
about 12 times the callback time. Repeating that comparison through the
public API gave 108.0 ms compiled, 133.2 ms with the callback and 1,549.9 ms
with JIT disabled.

Measurements used an Apple M5 Pro, Python 3.12.13, Numba 0.68.1 and NumPy 2.5.4.
The benchmark times `simulate()` after warm-up, alternating order for ten
pairs. The global JIT-off comparison uses three timed runs. Before timing,
it checks callback times and compares the recorded commands, body rates,
attitudes, wheel momenta and optional rate estimates for exact equality.
First-call compilation is excluded. To measure on your machine, run these
commands from the repository root in a POSIX shell.

```sh
script=GenADCS/examples/hardware/ADCS_subsystem/controllers/benchmark_custom_controller.py
python "$script"
python "$script" --estimate
NUMBA_DISABLE_JIT=1 python "$script" --n 2 --pairs 3
```

## API reference

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.custom
   :members: CustomController, ControllerInput
```
