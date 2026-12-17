# Backend architecture

You write your simulation once in Python. `simulate()` validates the model,
hands it to whichever backend you selected (`"Python"`, `"C"`, or `"Rust"`),
runs the entire integration loop inside that backend's compiled kernels, and
returns a single, backend-independent `SimulationResult`.

```{image} /_static/diagrams/backend_architecture-light.svg
:class: only-light
:alt: Architecture diagram showing Python inputs entering simulate(), branching into three horizontal tracks for C++ (pybind11), Python (Numba), and Rust (PyO3), and returning into the shared SimulationResult for plotting, viewing, and HDF5 saving.
```

```{image} /_static/diagrams/backend_architecture-dark.svg
:class: only-dark
:alt: Architecture diagram showing Python inputs entering simulate(), branching into three horizontal tracks for C++ (pybind11), Python (Numba), and Rust (PyO3), and returning into the shared SimulationResult for plotting, viewing, and HDF5 saving.
```

## How the three tracks work

Every backend implements the same simulation model, propagators, ADCS
components, and control loop, organized into parallel directory trees under
`GenADCS/backends/`:

| Track | Directory | Translation layer | Compiled execution core |
|---|---|---|---|
| **C++** | `GenADCS/backends/cpp/` | `*_py.cpp` (pybind11) | `integrate.cpp`, `uncoupled.cpp`, `control_loop.cpp`, `_coupled_dynamics.cpp` |
| **Python** | `GenADCS/backends/python/` | In-process Python | Numba `@njit` kernels in `_control_loop.py`, `_coupled_dynamics.py`, `sensor_sampling.py` |
| **Rust** | `GenADCS/backends/rust/` | `*_py.rs` (PyO3) | `simulate.rs`, `integrate.rs`, `separate_solver.rs`, `control_loop.rs`, `_coupled_dynamics.rs` |

1. **Entry & dispatch (`GenADCS/backends/python/simulate.py`)**: `normalize_backend()`
   in `GenADCS/backends/shared/backend_names.py` accepts `"Python"`, `"C"`
   (or `"cpp"`), and `"Rust"` (or `"rust"`), case-sensitive, and
   `validate_simulation_config()` checks the satellite configuration.
2. **Stays inside the compiled core**: Once execution enters the selected
   backend—whether Numba JIT-compiled Python, pybind11 C++, or PyO3 Rust—the
   entire time-stepping loop, dynamics evaluation, sensor sampling, estimator
   updates, state machines, and controller run without bouncing back to pure
   Python on every step.
3. **Shared output (`GenADCS/backends/shared/`)**: Each backend returns raw
   sampled arrays to `record_samples()` in
   `GenADCS/backends/shared/simulationresult/record.py`, which packages them into
   a `SimulationResult`. From there, `plot()`, `viewer()`, and `.save()` work
   identically regardless of which backend ran. For all three backends, the
   shared Python recorder reconstructs requested diagnostics such as zonal
   gravity forces from the sampled states and model settings at each recording
   time. The intermediate Runge–Kutta stages are omitted.

## Filter step functions are internal

Each backend also exposes the single steps of its attitude filters, such as
`predict`, `correct` and `step` for the MEKF, `ekf_step`, `ukf_step`,
`batched_ukf_step`, `srukf_step` and the `_augmented` variants. GenADCS uses
them to test one backend against another. They are not part of the public
interface and their arguments differ: Python and Rust take the sensors as a
`sensor_config` tuple with separate `references`, while C++ takes a list of
`Sensor` objects that each hold their reference direction. The arguments can
change without notice.

To run a filter, put an estimator such as `AttitudeMEKF` or
`AttitudeSequentialUKF` in `ADCSSubsystem(estimator=...)` and call
`simulate()`. Those classes take the same arguments on every backend.

## Switching backends seamlessly

Because the model classes (`Satellite`, `Environment`, `DynamicsConfig`,
`State`, `Solver` / `CoupledSolver`) and `SimulationResult` are shared,
switching backends is a one-argument change in `simulate()`:

```python
import numpy as np

from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)

satellite = Satellite(
    geometry=SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[]),
)
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
state = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0),
        velocity=(0.0, 7_612.6, 0.0),
        julian_date=2_461_000.5,
    ),
)
solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=120.0, progress=False)

for backend in ("Python", "C", "Rust"):
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
    )
    q_final = result.satellites["sat_000"].satellite_attitude[-1]
    print(f"{result.backend}: {len(result.satellites['sat_000'].times_s)} samples, q_final={q_final}")
```
