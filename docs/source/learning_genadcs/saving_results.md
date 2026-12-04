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

`SimulationResult.save()` stores run metadata as root HDF5 attributes and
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
│   └── sampling       = "initial and every Nth full dt interval"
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
