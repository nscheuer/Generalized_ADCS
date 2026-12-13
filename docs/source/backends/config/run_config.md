# Run Configuration (`runconfig`)

`RunConfig` holds the full argument set of one `simulate()` or
`simulate_constellation()` call and writes it as versioned JSON
(`GenADCS.RunConfig`, version 1). The codec is shared Python code, so the
three backends write the same document and each can rebuild its own objects
from it. `save_run()` and `load_run()` are thin wrappers. `SimulationResult`
files embed the document as an optional attribute. The satellite part is its own
versioned block (`GenADCS.Satellite`, version 1), which
`SatelliteResult.to_satellite()` also reads; see
{doc}`../../learning_genadcs/saving_results`.

When the gravity model reports that it selected the bundled coefficients,
the environment block records `uses_default_coefficients: true` alongside
the values. Reloading selects the defaults and checks those values. An
unmarked `JGravityModel` array is treated as explicit, even if it happens
to match the defaults. This preserves the choice of reference radius when
constructing new zonal forces from a saved environment.

When recorded space weather is available, the NRLMSISE-00 entry saves
each pinned index, including zero, and the daily record used by the model.
The record includes its UTC start date as a Julian date, the F10.7, F10.7A
and Ap arrays and the flags identifying estimated days. Replay uses this
snapshot without reading the original CSV or downloading newer data.
A legacy empty entry still selects the default indices. Older documents
cannot recover values that were never saved.

With SGP4 installed, the solver saves supplied TLE lines or the original
fit options. A cached fit is recomputed on replay. An explicit zero B*
stays zero, while an omitted B* can be derived from drag panels. A state
returned by standalone SGP4 stepping also saves any fractional second lost
to rounding the public date as `sgp4_remainder_s`. Older states with only
a Julian date start at that date.

When several ADCS modes share one built-in attitude estimator, the satellite
block saves the instance once and refers to it from the other modes. This
lets filters that track history by instance keep that history on a mode
change. Separately constructed estimators stay distinct even if all their
settings match. Older files remain readable. If a file saved two copies
without recording the link between them, replay treats them as separate
estimators.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.shared.runconfig.run_config
   :members: RunConfig, RunConfigWarning, NotSavedYetError, save_run, load_run
   :undoc-members: false

.. automodule:: GenADCS.backends.shared.runconfig.codecs
   :members: environment_to_json, environment_from_json
   :undoc-members: false

.. automodule:: GenADCS.backends.shared.runconfig.satellite_codec
   :members: satellite_to_json, satellite_from_json, encode_satellite, decode_satellite
   :undoc-members: false

.. automodule:: GenADCS.backends.shared.simulationresult.simulation_results
   :members: SimulationResults
   :undoc-members: false
```

:::

:::{tab-item} C++
:sync: cpp

The C++ backend exports the same `RunConfig`, `save_run`, `load_run` and
`SimulationResults` from `GenADCS.backends.cpp`. `Environment.to_json()` and
the static `Environment.from_json(text, allow_custom=False)` are pybind11
methods that forward to the shared codec; no production C++ changes.
Saving a run is orchestration, like `simulate()` itself, which is Python in
every backend; the numerics stay native. There is no C++-only serializer.

:::

:::{tab-item} Rust
:sync: rust

The Rust backend exports the same `RunConfig`, `save_run`, `load_run` and
`SimulationResults` from `GenADCS.backends.rust`. `Environment.to_json()` and
`Environment.from_json(text, allow_custom=False)` are methods of its Python
`Environment` class. The augmented estimators expose `sensor_bias_psd` as
it was given (scalar, vector or matrix) so the satellite block can save it. As for C++, there is no Rust-only
serializer.

:::

::::
