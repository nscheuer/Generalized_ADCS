# Saving and loading results

`simulate()` returns a `SimulationResult` regardless of which backend ran.
You can persist it to disk as an HDF5 file with `.save(path)`, reload it later
with `SimulationResult.load(path)`, and pass either the original or reloaded
object directly to `plot()` or `viewer()`.

```{image} /_static/diagrams/saving_results-light.svg
:class: only-light
:alt: SimulationResult.save(path) writes an HDF5 file, SimulationResult.load(path) reconstructs it, and the result can be passed to plot() or viewer().
```

```{image} /_static/diagrams/saving_results-dark.svg
:class: only-dark
:alt: SimulationResult.save(path) writes an HDF5 file, SimulationResult.load(path) reconstructs it, and the result can be passed to plot() or viewer().
```

## Saving and loading in Python

`SimulationResult.save()` and `SimulationResult.load()` are defined in
`GenADCS/backends/shared/simulationresult/simulationresult.py`:

```python
from GenADCS import SimulationResult

# Save after simulate()
result.save("run_output.h5")

# Load later (or on another machine / backend)
reloaded = SimulationResult.load("run_output.h5")
sat = reloaded.satellites["sat_000"]
print(reloaded.backend, reloaded.epoch_jd, sat.times_s.shape)
```

## Recording every `N` steps with `ResultsFormat`

By default, `ResultsFormat` records every physics step (`N=1`) and enables only
`satellite_attitude`, `satellite_rate`, and `satellite_wheel_momenta`. For long
simulations, set `ResultsFormat(N=...)` to downsample what is stored in memory
and on disk without changing the physics integrator step size `dt`.

```{image} /_static/diagrams/save_every_n_steps-light.svg
:class: only-light
:alt: Physics steps advance at dt (steps 0 through 8), while ResultsFormat(N=4) saves only step 0, step 4, and step 8 into SimulationResult.
```

```{image} /_static/diagrams/save_every_n_steps-dark.svg
:class: only-dark
:alt: Physics steps advance at dt (steps 0 through 8), while ResultsFormat(N=4) saves only step 0, step 4, and step 8 into SimulationResult.
```

`ResultsFormat` is defined in
`GenADCS/backends/shared/simulationresult/resultsformat.py`:

```python
from GenADCS import ResultsFormat

fmt = ResultsFormat(
    N=4,                        # save t = 0 and every 4th full dt step
    satellite_position=True,    # add position (N_rows, 3)
    satellite_velocity=True,    # add velocity (N_rows, 3)
)
```

## HDF5 file structure

`SimulationResult.save()` stores run metadata, including the run
configuration described below, as root HDF5 attributes and
creates one HDF5 group per satellite (`sat_000`, `sat_001`, ...). Each
satellite group holds `satellite_config` (JSON) as a group attribute, a 1-D
`times_s` dataset, and one 2-D `float64` dataset per recorded field:

```text
run_output.h5
├── attrs:
│   ├── schema_version = 5
│   ├── backend        = "Python" | "C" | "Rust"
│   ├── N              = 4
│   ├── epoch_jd       = 2461000.5
│   ├── sampling       = "initial and every Nth full dt interval"
│   └── run_config     = "<GenADCS.RunConfig JSON string>"  (optional)
└── sat_000/
    ├── attrs:
    │   └── satellite_config = "<JSON string>"
    ├── times_s                  shape (M,)      float64
    ├── satellite_attitude       shape (M, 4)    float64
    ├── satellite_rate           shape (M, 3)    float64
    ├── satellite_wheel_momenta  shape (M, W)    float64
    └── ...                      (any other enabled ResultsFormat fields)
```

## Reading the HDF5 file directly with `h5py`

Because the file uses standard HDF5 groups and datasets, you can inspect or
extract arrays in any language or with `h5py` directly:

```python
import json
import h5py

with h5py.File("run_output.h5", "r") as f:
    epoch_jd = f.attrs["epoch_jd"]
    backend = f.attrs["backend"]

    sat_group = f["sat_000"]
    times_s = sat_group["times_s"][:]
    quaternions = sat_group["satellite_attitude"][:]
    rates = sat_group["satellite_rate"][:]
    config = json.loads(sat_group.attrs["satellite_config"])
```

`SimulationResult.load()` reads schema 5 files; any other version raises
`ValueError`. The `run_config` attribute is optional: a file without it loads
with `run_config` set to `None`, and a reader that does not know the attribute
skips it.

## Saving and rerunning a run configuration

Every `simulate()` and `simulate_constellation()` call records its full
argument set in `result.run_config`: satellite(s), environment, dynamics,
initial state(s), solver with its propagators, backend, `ResultsFormat` and
seed. It is taken on entry, before anything is integrated, and saved with the
result. `RunConfig` rebuilds the objects from it, and `.simulate()` reruns the
same call. Built-in models give bit-identical results on the same backend.
If your run used a custom controller or estimator, reattach it first.

```python
from GenADCS import RunConfig, load_run, save_run

# Save the configuration alone, before or instead of running it
save_run("run.json", satellite, environment, dynamics, state, solver, backend="Rust", seed=7)
rerun = load_run("run.json").simulate()

# Or rerun a saved result
again = RunConfig.from_result("run_output.h5").simulate()
```

The file is one JSON document, `{"schema": "GenADCS.RunConfig", "version": 1,
...}`. Each model is written as `{"kind": "builtin", "name": <class>,
"config": {...}}`, the entry format of GenADCS 0.2.2's `Environment.to_json()`.
Finite floats are written exactly, including `-0.0`. Nonfinite hardware
values and the unlimited DOP853 step use a tagged IEEE-754 value in
standard JSON. For example, positive infinity is
`{"float64": "7ff0000000000000"}`. The reader also accepts the older bare
`Infinity` token for these limits. Another version raises
`ValueError`. `Environment.to_json()` and `Environment.from_json(text)` write
and read the environment alone on every backend.

Some things to know:

- **Loading for another backend.** `load_run(path, backend="C")` rebuilds C++
  objects from a Python file (and so on). That rebuilds the objects; it does
  not promise the same numbers as the original backend. Types that exist only
  in Python (`SGP4OrbitalPropagator`, `AdaptiveRK45AttitudePropagator`) raise
  `TypeError` for C++ and Rust.
- **Python objects on a native backend.** `GenADCS.simulate(..., backend="C")`
  runs Python objects on C++. The record notes both (`backend` and
  `object_backend`), and the rerun uses the same classes and backend again.
- **No pickles.** The satellite block is JSON too (see below), so loading a
  file never runs code from it unless you pass `allow_custom=True`.
- **What is not saved.** A satellite part that the JSON codec cannot rebuild
  exactly, such as an instance of your own class without the custom-model
  methods below, is reported instead of dropped. `simulate()` then leaves
  `run_config` as `None` without a warning, and `result.run_config_skipped`
  says which part it was. `RunConfig.from_objects(...).to_json()` raises
  `NotSavedYetError`. Only an unexpected recording error raises a
  `RunConfigWarning`.
- **Custom models.** As in 0.2.2, a model class that implements
  `to_json_config()` and a classmethod `from_json_config(config)` is saved as
  `{"kind": "custom", "class": "module:qualname", ...}`. Loading it imports
  that class, so it needs `allow_custom=True` and works on the Python backend
  only. The configuration must contain standard JSON values.

### Reattaching custom controllers and estimators

For compiled and regular Python callbacks the file stores the settings,
including parameters, state size and the estimator's initial conditions.
It marks each callback with `"requires_reattachment": true` and omits the
function and captured objects. Loading the file creates a placeholder,
even with `allow_custom=True`. You can inspect the modes and telemetry
immediately. Replay stops before integration if any placeholder remains.

For a satellite using both callbacks, reattach the original objects before
running again. Reset any state kept outside the simulation yourself.

```python
run = RunConfig.from_result("run_output.h5")
adcs = run.satellites[0].adcs
adcs.controller = original_controller
adcs.estimator = original_estimator
again = run.simulate()
```

If your controllers are assigned per mode, restore the original ADCS state
machine with `adcs.state_machine = original_machine`. The same assignments
work on the satellite returned by `to_satellite()`.

## Rebuilding the satellite: `to_satellite()`

Each satellite group's `satellite_config` is a versioned JSON block,
`{"schema": "GenADCS.Satellite", "version": 1, ...}`, taken when `simulate()`
was called. It holds the geometry, the wheels, magnetorquers and thrusters
(with their `name` and `enabled` flags), the sensors with their bias models,
the estimator, the controller, the ADCS state machine, the OBC with its state
machine and FDIR, and the satellite state machine. Each hardware object is an
entry `{"kind": "builtin", "name": <class>, "config": {...}}` whose fields are
the constructor arguments of the class, read from its attributes.

```python
result = SimulationResult.load("run_output.h5")
satellite = result.satellites["sat_000"].to_satellite()
again = simulate(satellite, environment, dynamics, state, solver, backend=result.backend, seed=seed)
```

The satellite is rebuilt with the classes of the backend that built it.
With built-in models, simulating it again from the same initial state and
seed gives the same samples, bit for bit. Before a block is stored, it is rebuilt and compared
with the satellite attribute by attribute; a part that would not come back
exactly is listed under `"unsaved"`, and `to_satellite()` raises
`NotSavedYetError` naming it (`to_satellite(partial=True)` rebuilds the rest).
`satellite_to_json(satellite)` and `satellite_from_json(text, backend=None)`
in `GenADCS.backends.shared.runconfig` write and read the block alone.

Files written by earlier 3.0 pre-releases stored some of these parts
as pickles. GenADCS no longer unpickles them: their samples still load, and
`to_satellite()` raises `ValueError` saying so. No released GenADCS wrote
these files.

## Several runs: `SimulationResults`

`SimulationResults(runs, configs=None, run_ids=None)` restores 0.2.2's
multi-run container, for example for a seed sweep. It has `len()`, iteration,
indexing, `first()`, `map(attr)` and `satellite()`, and stacks one
satellite's fields as `(runs, samples, width)` arrays:

| Method | Columns |
| --- | --- |
| `stack_time()` | sample times, `(runs, samples)` |
| `stack_state()` | `satellite_rate`, `satellite_attitude`, `satellite_wheel_momenta` (0.2.2's `[w, q, h]`) |
| `stack_estimated_state()` | `estimated_rate`, `estimated_attitude`, then any recorded bias or augmented estimates |
| `stack_control()` | `commanded_magnetic_dipole`, `commanded_wheel_torque` (the recorded ones) |
| `stack(field)` | any recorded field |

Runs with different sample counts, or a field that a run did not record, raise
`ValueError`. `save(path)` writes one HDF5 file with groups `run_000`,
`run_001`, ... (each laid out like a single result) and `load(path)` reads it.
The file has `schema_version = 5` and the root attribute
`layout = "SimulationResults"`; `SimulationResult.load()` refuses it and points
to `SimulationResults.load()`.
`plot()` accepts the container directly.

```python
from GenADCS import SimulationResults

runs = SimulationResults([simulate(..., seed=s) for s in range(10)], run_ids=list(range(10)))
w_q_h = runs.stack_state()           # shape (10, samples, 7 + wheels)
runs.save("sweep.h5")
```
