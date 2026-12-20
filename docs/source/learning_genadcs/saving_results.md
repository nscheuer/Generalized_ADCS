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

## Recording at intervals of `N * dt` with `ResultsFormat`

`ResultsFormat(N=1)` saves the initial state and every full `dt` interval.
It selects `satellite_attitude`, `satellite_rate` and `satellite_wheel_momenta`
by default. An estimator can request additional fields through `record`.
Increase `N` to store fewer rows. The spacing is `N * dt` seconds.

For example, with `dt=0.25` s, `N=2` and `tf=1.375` s, `sat.times_s` holds
0, 0.5 and 1 s. The solver advances to 1.375 s without adding a row for
the final partial interval, and `simulate()` warns once that the state at
`tf` is not in the result. Choose `tf` as a multiple of `N * dt` to record
it. See [solver timing](../backends/solver/index.md)
for endpoints near the recording grid.

Use `"atmospheric_density" in sat.fields` to check whether the run recorded
density. An omitted field returns `None`, which distinguishes it from a
recorded zero. An unknown attribute raises `AttributeError`.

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

`SimulationResult.save()` stores run metadata as root HDF5 attributes and
creates one HDF5 group per satellite (`sat_000`, `sat_001`, ..., `sat_1000`,
...). `load()` orders them by number, not by name, so `sat_1000` follows
`sat_999` and the satellites stay paired with their states. Each
satellite group holds a 1-D `times_s` dataset, one 2-D `float64` dataset per
recorded field, and a `configuration` group with the satellite's hardware.
A second `configuration` group beside the satellite groups holds the rest of
what `simulate()` was given:

```text
run_output.h5
├── attrs:
│   ├── schema_version = 5
│   ├── backend        = "Python" | "C" | "Rust"
│   ├── N              = 4
│   ├── epoch_jd       = 2461000.5
│   └── sampling       = "initial and every Nth full dt interval"
├── configuration/               the run, as simulate() received it
│   ├── attrs: version, genadcs_version, backend, object_backend,
│   │          constellation, one_satellite, seed, rerunnable (and reason)
│   ├── environment/             one group per model: planetary_body, atmosphere,
│   │                            magnetic_field, j_gravity, ephemeris, star_catalogue
│   ├── dynamics/                forces and torques, one group per model
│   ├── states/                  initial attitude, orbit and wheel momentum
│   ├── solver/                  solver, propagators, tolerances, tf
│   └── resultsformat/           the recorded fields and N
└── sat_000/
    ├── configuration/           geometry, wheels, magnetorquers, thrusters, sensors,
    │                            estimators, controller, state machines, OBC
    ├── times_s                  shape (M,)      float64
    ├── satellite_attitude       shape (M, 4)    float64
    ├── satellite_rate           shape (M, 3)    float64
    ├── satellite_wheel_momenta  shape (M, W)    float64
    └── ...                      (any other enabled ResultsFormat fields)
```

The `estimated_sensor_biases` dataset also names the sensor behind each
column in three attributes, one entry per column: `column_sensor` (the
sensor's index in `adcs.sensors`), `column_kind` (its class name) and
`column_axis` (`"x"`, `"y"`, `"z"`, or `""` for a sensor with one bias
column). `SatelliteResult.estimated_bias_sensors` holds the same record as a
list of `{"sensor", "kind", "axis"}` dictionaries. It is `None` for a file
written before the record existed, and when the run's filters do not share
one bias layout.

Inside a `configuration` group every object is a group with the attributes
`kind` and `name` (its class) and a `config` subgroup. Numbers, flags and text
are HDF5 attributes; arrays are datasets of their own dtype and shape; a list
of objects is a group with the attribute `list_length` and members `000000`,
`000001`, and so on. Floats are stored in binary, so every value reads back
with the same bits. Nothing in the file is pickled or a JSON document, and
loading never imports a class named in the file.

The file's schema version stays 5. A schema-5 file written before the
`configuration` groups existed still loads: its satellites keep the old
`satellite_config` dictionary, `configuration` is `None`, and `to_satellite()`
and `rerun()` say that the file does not hold what they need. A GenADCS that
predates the `configuration` groups cannot read a file that has them: it takes
the group for samples and raises `TypeError` ("Accessing a group is done with
bytes or str").

## Rebuilding the inputs and running again

The result knows how to rebuild what made it:

```python
reloaded = SimulationResult.load("run_output.h5")

satellite = reloaded.satellites["sat_000"].to_satellite()   # the satellite that ran
inputs = reloaded.to_inputs()     # satellite, environment, dynamics, state, solver,
                                  # backend, resultsformat, seed
again = reloaded.rerun()          # the same call, made again
```

`to_inputs()` returns the keyword arguments of the original call, as they were
when `simulate()` was entered, built with the same backend's classes. Change
one and pass them to `simulate(**inputs)` to run a variation. `rerun()` on the
same backend, GenADCS version and machine gives the saved samples bit for bit.
`to_inputs(backend="Rust")` and `rerun(backend="Rust")` build another backend's
objects instead. The numbers of such a run can differ in the last digits.
A device object listed twice in a satellite (one gyro appended twice to
`adcs.sensors`) is rebuilt as one object listed twice, so a mode, OBC mode or
telecommand that names it switches both places, as in the original run.

Some runs cannot be stored whole. `reloaded.rerunnable` is then `False`,
`reloaded.configuration["reason"]` says why, and `rerun()` raises
`NotStoredError` with that reason. Nothing is dropped silently:

- A custom controller or estimator law is Python code. Its settings are
  stored; attach the original law to the satellite from `to_inputs()` and call
  `simulate(**inputs)`.
- A class you defined yourself (a subclass of a GenADCS model, for example)
  is not stored. The part is named in the reason.
- A DE421 kernel other than the packaged one is stored by its file path on the
  Python backend and refused on the others, which do not keep the path.

A `MonteCarloResult` file keeps its own schema (6). Its satellites carry their
`configuration` group, so `to_satellite()` works on every run, but the file
does not hold the run part: a run loaded from it cannot `rerun()`. A run still
in memory can.

## Reading the HDF5 file directly with `h5py`

Because the file uses standard HDF5 groups and datasets, you can inspect or
extract arrays in any language or with `h5py` directly:

```python
import h5py

with h5py.File("run_output.h5", "r") as f:
    epoch_jd = f.attrs["epoch_jd"]
    backend = f.attrs["backend"]

    sat_group = f["sat_000"]
    times_s = sat_group["times_s"][:]
    quaternions = sat_group["satellite_attitude"][:]
    rates = sat_group["satellite_rate"][:]
    mass = sat_group["configuration/geometry"].attrs["mass"]
    inertia = sat_group["configuration/geometry/inertia"][:]

    seed = f["configuration"].attrs["seed"]
    field_model = f["configuration/environment/magnetic_field"].attrs["name"]
```
