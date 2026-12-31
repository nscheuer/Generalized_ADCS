# Adding an output field

An output field is one array in a `SatelliteResult`, switched on by a boolean
of the same name in `ResultsFormat`. Both classes are shared, so the three
backends offer the same fields. Each field has one `FieldSpec` in
`shared/simulationresult/field_specs.py` whose `source` says who produces it:
the shared recorder computes it after the run, or each backend logs it inside
its loop. Read the [code layout](code_layout.md) first.

Trace a derived field such as `lunisolar_force` and a logged one such as
`reference_torque` from the repository root.

```sh
git grep -n 'reference_torque' -- GenADCS/backends
```

Paths in the checklist start at `GenADCS/backends/`.

**Without editing the library** compute the quantity from the recorded
arrays: `result.satellites["sat_000"].fields` holds every requested field
with one row per recorded tick, on the same time grid on all three backends.
`Subplot("<field>")` draws any recorded field. A new field is needed only
when the value exists inside the loop and cannot be rebuilt from the state,
such as a controller's internal signal.

## Specification

1. **Specify the field.** Fix its name, width, unit and frame, the tick it is
   sampled on, and its value when nothing produced it (`NaN`, zero, or an
   error at setup). Decide the source:

   | `source` | Produced by |
   |---|---|
   | `state` | A slice of the integrator state. Set `start` |
   | `derived` | `record_samples` in `shared/simulationresult/record.py`, after the run, from the state, the environment and the models. One implementation serves all backends |
   | `sensor` | The sensor samplers. See [Adding a sensor](adding_a_sensor.md) |
   | `estimate`, `diagnostic`, `augmented`, `orbit` | The estimator tick of each backend |
   | `control`, `mode` | The control loop of each backend |

## Shared

2. **Registry.** Add the `FieldSpec` to `FIELD_SPECS` in `field_specs.py`. A
   width that depends on the hardware is a string (`"wheels"`, `"sensors"`).
   A logged field with a fixed position in its packed row sets `start`.
3. **Switch.** Add `<name>: bool = False` to `ResultsFormat` in
   `shared/simulationresult/resultsformat.py`, after the existing fields.
   Positional construction is supported, so a field inserted earlier changes
   what existing calls select.
4. **Recorder.** For a derived field, compute it in `record_samples` and add
   any precondition (an ephemeris, an atmosphere, a state machine) to
   `check_requested_fields`. A force or torque term also belongs in an
   aggregate. See [Adding a force or torque model](adding_a_force_or_torque.md).
   A derived field needs no native code. The steps for Python, C++ and Rust
   below apply to logged fields only.

## Python

5. Give the spec a free `python_bit`. `shared/simulationresult/control_log.py`
   and `estimator_log.py` turn the bits into constants for Numba. Write the
   value where the bit is set, in `python/propagation/_control_loop.py` for a
   control field or `python/propagation/coupled_propagators/_estimator_tick.py`
   for an estimator field. `python/simulate.py` obtains the masks from
   `python_log_flags`.

## C++

6. C++ selects logged fields by name (`requested_diagnostics`). For a control
   field, in `cpp/propagation/control_loop.cpp` add a constant to
   `control_log`, allocate the array when the name is requested and write the
   row. Add the name to the list in
   `cpp/propagation/attitude_propagators/simulation_sampling.cpp` that
   separates control and mode fields from estimator fields: a name missing
   from it is taken for an estimator field. For an estimator field, write it
   with the other diagnostics in that file.

## Rust

7. For a control field, give the spec a free `rust_bit` (a power of two not
   used by another control field) and run
   `python tools/generate_runtime_spec.py`, which rewrites
   `rust/propagation/coupled_propagators/control_mask.rs` from the registry.
   Write the value under that mask in `control_loop.rs`. The fixed control
   columns share one scratch row with a literal length. Return the array in
   `attach_control_logs_to_pydict` in `control_loop_py.rs`. The estimator
   columns are sliced by `estimate_columns` in `sensor_sampling_py.rs`.

## Plots, viewer and saved files

8. **Plot.** `Subplot("<name>")` works once the field is in the registry. For
   a dedicated figure add a class to `shared/plotting/plot.py`, export it in
   `shared/plotting/__init__.py` and add its page under
   `docs/source/backends/shared/plots/`.
9. **Viewer.** The viewer reads fields by name in
   `shared/viewer/from_results.py`. It shows a new field only if you add it
   there.
10. **Saved files.** `SatelliteResult` and the `ResultsFormat` codec accept
    only names in the registry, so a saved run with the new field needs no
    further edit.

## Tests and docs

11. `GenADCS/tests/conformance/config/test_field_specs.py` checks the
    registry against `ResultsFormat`, the masks and the packed column order.
    `test_results_format_positional_order.py` holds the original order. Add a
    test that requests the field on all three backends and compares it with
    an independent value. Describe the field in
    [simulation results](../backends/shared/simulationresult.rst).

## If you forget a step

| Forgotten step | What happens | Loud or silent |
|---|---|---|
| `FieldSpec` without the `ResultsFormat` field, or the reverse | | Loud: `test_all_backends_publish_every_recording_option` |
| Field inserted before the end of `ResultsFormat` | Positional calls select another field | Loud: `test_original_fields_keep_their_positions`, for the original fields only |
| Regenerate after adding a `rust_bit` | `control_mask.rs` is stale | Loud: `test_compiled_tables_match_the_specification` |
| Repeated or invalid `rust_bit` | The generator stops | Loud: `ValueError` |
| Repeated `python_bit` | Two fields are logged together | Silent. Some existing fields share a bit on purpose |
| Native logging on one backend for a control field | That backend returns no array | Loud: `was requested but not recorded by the backend` |
| Derived field not computed in `record_samples` | The request fails | Loud: `KeyError` |
| Name missing from the C++ control-field list | C++ treats it as an estimator field | Silent or loud, depending on the estimator |
| Precondition not in `check_requested_fields` | The request fails later, with a less clear message, or returns `NaN` | Depends on the field |
| Test on three backends | Nothing compares the values | Silent |
