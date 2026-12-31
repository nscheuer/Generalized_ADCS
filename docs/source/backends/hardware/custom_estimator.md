# Bring your own attitude estimator

**Use `CustomEstimator.from_python(update, ...)` for a regular Python function,
bound method or callable object.** Set `ADCSSubsystem(estimator=...)` and use
`simulate(..., backend="Python")`. Leave `NUMBA_DISABLE_JIT` unset.

## Connect an existing filter

Suppose your function `my_filter` takes the previous quaternion, rate, covariance,
elapsed step and one body-aligned gyro measurement. It returns their updated
estimates. The adapter below assumes the gyro is first in the sensor list.
Adjust the argument order and handling of missing measurements for your filter.

```python
import numpy as np
from GenADCS import ADCSSubsystem, CustomEstimator

def update(inputs, state, attitude, rate, covariance):
    start = inputs.sensor_offsets[0]
    gyro_xyz = inputs.readings[start:start + 3]
    q_new, w_new, p_new = my_filter(
        attitude, rate, covariance, inputs.dt, gyro_xyz
    )
    attitude[:] = q_new
    rate[:] = w_new
    covariance[:] = p_new

estimator = CustomEstimator.from_python(
    update,
    quaternion=np.array([1.0, 0.0, 0.0, 0.0]),
    rate=np.zeros(3),
    covariance=np.diag([0.01] * 3 + [0.001] * 3),
    record=("estimated_attitude", "estimated_rate", "estimated_covariance"),
)
adcs = ADCSSubsystem(sensors=[gyro], estimator=estimator, N=2)
```

Write into the supplied arrays with `[:]` and return `None`. Reassigning a
local variable such as `rate = w_new` leaves the simulation's estimate unchanged.
Choose initial estimates and uncertainties appropriate for your problem.

## Run an example

The complete example uses a single noisy gyro, a known initial attitude and
steady spin about body +z. It averages the valid z readings and integrates
that constant rate over the elapsed time. The example tracks uncertainty in
the z angle and rate under independent, unbiased gyro noise. It cannot infer
an unknown initial orientation or separate constant spin from gyro bias.

```console
$ python GenADCS/examples/other/hardware/ADCS_subsystem/estimator/example_custom_estimator.py
Python updates = 81 from 0.0 to 8.0 s
Estimated z rate = 0.09970 rad/s
Simulated z rate = 0.10000 rad/s
```

## What stays compiled?

| Estimator | Execution on the Python backend |
|---|---|
| Built-in EKF, MEKF, UKF and augmented variants | GenADCS calls the existing compiled kernels directly. |
| `CustomEstimator(update, ...)` | Numba compiles the update. Use a Numba-compatible function or an existing `@njit` function. Decorate user-defined helpers with `@njit`. Compilation errors surface during setup. |
| `CustomEstimator.from_python(update, ...)` | A compiled wrapper enters regular Python once per sensor tick. The simulator waits for the update. Exceptions stop the run. |

The numerical integration loop, dynamics, sensors, mode logic and built-in
controllers stay compiled. A sensor tick samples measurements, runs the
estimator, then passes the new attitude and rate to the controller on that
same tick. At 0.05 s steps and `N=2`, the estimator runs at 0, 0.1, 0.2 s
and so on. Internal solver substeps and result recording do not add calls.
Disabling JIT globally also disables compilation for built-in models.

Attach the custom estimator to the ADCS subsystem. Both custom paths support
coupled RK4, coupled DOP853 and separate Keplerian orbit / RK4 attitude
propagation. The C++ and Rust backends reject custom estimators at setup.

In a single-satellite coupled run, leave a mode's estimator unset to inherit the
custom estimator. A mode can switch to a built-in estimator and back. The usual
attitude, rate and covariance handoff applies. Private callback memory starts
at zero on re-entry or an explicit estimator reset. It is preserved when two
consecutive modes inherit the same estimator without a reset. Assigning a
custom estimator directly to a mode is unsupported.

## Inputs and outputs

`update(inputs, state, attitude, rate, covariance)` receives the previous
estimate, or the supplied initial estimate on the first call. The function
owns prediction and measurement correction. GenADCS does not apply an
additional process model or add process noise.

| Field | Meaning |
|---|---|
| `inputs.time_s`, `inputs.dt` | Elapsed simulation time and time since the last measurement epoch, in seconds. Both are zero at the initial tick. A mode activating later receives the current time and sensor interval. |
| `inputs.readings`, `inputs.sensor_offsets` | Packed noisy readings and starting indices in configured sensor order. For sensor `i`, start at `inputs.sensor_offsets[i]` and take the appropriate width. |
| `inputs.sensor_enabled`, `inputs.sensor_orientations` | Enabled flags and nominal scalar-first mounting quaternions, in sensor order. Check for disabled sensors and non-finite readings. |
| `inputs.references` | Inertial references from the selected orbit and environment, including the orbit estimate when available and enabled. Rows 0–2 contain the magnetic field (T), spacecraft-to-Sun displacement (m) and spacecraft-to-Earth displacement (m). Element `[3, 0]` contains Sun illumination. References that the sensor configuration does not require may be zero. |
| `inputs.params` | A copy of the finite numeric vector passed as `params=...`. |
| `state` | Mutable per-run memory. Set `state_size` to allocate that many zeros, for example to track bias estimates or a sample count. |
| `attitude` | Hamilton quaternion mapping inertial vectors into body axes, scalar first. GenADCS normalizes each finite nonzero update. |
| `rate` | Three finite body rates in rad/s. |
| `covariance` | Symmetric positive semidefinite 6×6 error covariance, ordered as three body-frame rotation errors (rad) then three rate errors (rad/s). |

Sensor snapshots exclude true attitude, true body rate and clean measurements.
Treat `inputs` as read-only. Copy any mutable arrays you want to keep for a
log. For repeated or constellation runs, use the supplied `state` array for
memory that resets independently for each satellite. An object's attributes
and a closure's variables keep their own lifetimes.

## Covariance checks

Both constructors check the initial covariance in correlation units like the
built-in estimators and also check symmetry in the supplied units. By default
they check symmetry and positive semidefiniteness after every update, before
the controller uses the estimate. The symmetry check in supplied units uses
relative tolerance
`1e-10` and absolute tolerance `1e-12`. Eigenvalues below `-1e-12` fail.
Singular positive semidefinite matrices are valid.

For a trusted filter, pass `validate_covariance=False` to
`CustomEstimator(...)` or `CustomEstimator.from_python(...)` to skip
these two checks on each tick. This avoids an eigensolve but allows
finite, invalid covariances into the recorded results. Initial checks,
quaternion normalization and checks for finite rates and finite 6×6
covariances still run.

## Recording and replay

Use `record` or `ResultsFormat` to request `estimated_attitude`,
`estimated_rate`, `estimated_covariance`, `estimated_attitude_covariance`
and `estimated_rate_covariance`. Covariance rows are flattened in row-major
order. Rows between sensor ticks contain NaNs. The simulator cannot derive
filter-specific innovations, residuals, gains, NIS or NEES from these outputs
and rejects requests for those diagnostics.

For both compiled and regular Python estimators, saved results keep the
initial estimate, covariance, parameters, state size, `validate_covariance`
and `record` fields. Older files default to strict validation.
They omit user code and captured Python objects. After calling
`satellite_result.to_satellite()`, set
`satellite.adcs.estimator = original_estimator` before another run.
A missing law stops replay during setup, before integration.

## Timing comparison

The same gyro estimator ran for **600 simulated seconds** with coupled
RK4 at a 0.05 s step. Each row compares the same noisy sensor samples,
update frequency and output settings. The initial measurement counts as
one update.

| ADCS rate | Updates | Compiled update | Python callback | Extra wall time |
|---:|---:|---:|---:|---:|
| 20 Hz | 12,001 | 321.3 ms | 421.5 ms | 31.2% |
| 10 Hz | 6,001 | 212.0 ms | 264.2 ms | 24.7% |
| 2 Hz | 1,201 | 126.4 ms | 142.4 ms | 12.6% |
| 1 Hz | 601 | 117.6 ms | 122.2 ms | 4.0% |

At 10 Hz, calling Python added about 8 µs per update in the paired runs.
Disabling compilation for the entire simulation took **3,560 ms** at that
frequency, about 13.5 times the callback time. These measurements include
the estimator arithmetic. A more expensive update or different spacecraft
model can change both the absolute cost and the percentage.

The benchmark times `simulate()` on an Apple M5 Pro with Python 3.12.13,
Numba 0.68.1 and NumPy 2.5.4. Each value is the median of ten warm runs
per path, alternating order. The global JIT-off baseline uses three warm
runs. First compilation is excluded. Before timing, the script checks
the tick schedule, compares the rate estimate to a direct average of
the gyro measurements and checks the paired measurement, quaternion,
rate and covariance histories for exact equality.

To repeat the comparison from the repository root in a POSIX shell, run

```sh
script=GenADCS/examples/other/hardware/ADCS_subsystem/estimator/benchmark_custom_estimator.py
python "$script"
NUMBA_DISABLE_JIT=1 python "$script" --n 2 --pairs 3
```

## API reference

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.custom
   :members: CustomEstimator, EstimatorInput
```
