# Adding a sensor

A sensor is a class with the same name and constructor in all three
backends, one kind in the generated specification, a record that every
simulator reads once at setup, and one branch in each backend's sampler. The
filters, the results, the plots and the viewer each name the sensors they
know, so they need an entry too. Read the [code layout](code_layout.md)
first.

Start with an existing sensor whose reading has the same shape. For a pair of
angles, trace `FineEarthSensor` from the repository root.

```sh
git grep -nE 'FineEarthSensor|fine_earth_sensor|FINE_EARTH_SENSOR' -- GenADCS tools
```

Paths in the checklist start at `GenADCS/backends/`. Each backend has a
`hardware/ADCS_subsystem/sensors/` directory.

**Without editing the library** you can use the built-in sensor classes with
your own mounting, noise, bias model and field of view. There is no custom
sensor. All three backends reject a subclass during setup with
`NotImplementedError` (`sensor_kind` in `shared/sensor_records.py`), because
the compiled samplers would not call its overrides.

## Specification

1. **Specify the measurement.** Define the ideal reading, its frame and units,
   the noise covariance, when no reading is available (`NaN` in the results)
   and the Jacobian with respect to a body-frame attitude error.
2. **Register the kind.** Append an entry to `sensors` in
   `tools/runtime_spec.json` with the next `kind`, the class name `cls`, the
   field name `name`, the reading `width` and the `residual_width` (they
   differ only for a quaternion reading). The order is also the order of the
   C++ variant, so append and never reorder. Run
   `python tools/generate_runtime_spec.py` and commit the generated files.

## Shared

3. **Record.** In `shared/sensor_records.py`, add the kind to `SPECS` with a
   typed record. Reuse a record when its fields match. Add the kind to
   `_BIAS_WIDTHS` if an attitude filter may estimate its bias. Add a branch
   to `build_sensor`, which builds a backend's class from a record: its last
   `else` is the star tracker constructor. Constructors resolve defaults, so
   every record field must exist on the object.
4. **Validation and replay.** Add the noise size to `_NOISE_SIZES` in
   `shared/validation.py` unless it is 3. Add the class to the sensor loop
   near `_OVERRIDES` in `shared/simulationresult/configuration/satellite_codec.py`.

## Python

5. **Class.** Implement it in `python/hardware/ADCS_subsystem/sensors/`, give
   it a tag in `StandaloneStream` in `sensor.py`, and export it in that
   directory's `__init__.py`, in `python/__init__.py` and in the
   `_SensorConfig` union in `python/hardware/ADCS_subsystem/adcs_subsystem.py`.
6. **Sampler.** In `sensors/sensor_sampling.py`, pack the record in
   `prepare_sensors` and add a branch to `sample_sensors`. Every kind has its
   own branch, and the last `else` raises `unknown sensor kind`.
   `prepare_sensors` raises `TypeError` for a record type it does not know.
   Check `attitude_references` and the expected-reading helpers if a filter
   uses the sensor.

## C++

7. **Class and binding.** Add `<name>.hpp` (named after the specification's
   `name`, so the generated variant can include it), `<name>.cpp`,
   `<name>_py.cpp` and the `<name>.py` shim. Add a tag to `sensor_stream.hpp`.
   Declare and call the `bind_sensors_<name>` function in
   `cpp/hardware/ADCS_subsystem/module_py.cpp`, export the class in both
   `__init__.py` files, and add the name to every sensor `component` list and
   source list in `cpp/CMakeLists.txt`.
8. **Conversion.** Three functions turn a Python object into the variant by
   an `isinstance` chain: `as_sensor` in
   `cpp/hardware/ADCS_subsystem/adcs_subsystem_py.cpp`, a second `as_sensor`
   in `cpp/propagation/uncoupled_py.cpp` and the loop in
   `cpp/propagation/coupled_propagators/integrate_py.cpp`. Test a derived
   class before its base. `uncoupled_py.cpp` also has a type-name chain and a
   width chain. `cpp/simulate.py` needs no edit: it calls `build_sensor`.
9. **Sampler.** Add the branch in
   `cpp/propagation/coupled_propagators/sensor_sampling.cpp` and the field
   name in `cpp/propagation/attitude_propagators/simulation_sampling.cpp`. In
   both the last `else` holds a `static_assert` that names the sensors
   allowed to reach it, so a new class without a branch does not compile.

## Rust

10. **Class and binding.** Add `<name>.rs` and `<name>_py.rs`, declare and
    export them in `sensors/mod.rs`, add the class in its `register`, add a
    tag to `noise_stream.rs` and export the class in the `__init__.py` files.
11. **Sampler.** Under `rust/propagation/coupled_propagators/`, read the
    record in `sensor_spec` (`sensor_sampling_py.rs`). The per-kind arrays in
    `sensor_sampling_py.rs` and `simulation_sampling.rs` have
    `SENSOR_KIND_COUNT` entries. It is the length of the generated
    `SENSOR_WIDTH` table, so there is no count to edit. Add the arm to the
    `match` in `store_measurement` and in `sensor_available`
    (`sensor_sampling_py.rs`), and to the ones in the sampler and in
    `scaled_bias` in `simulation_sampling.rs`. Every kind has its own arm,
    and the last arm, `_`, is an error.

## Estimators, results and plots

12. **Estimators.** Add the measurement update to each filter that should use
    the sensor: `attitude_mekf`, `attitude_ekf`, `attitude_sequential_ukf`,
    `attitude_sequential_srukf`, `attitude_batched_ukf`, the three
    `augmented_attitude_*` filters and `attitude_determination`, under
    `hardware/ADCS_subsystem/estimator/attitude_estimator/` in each backend,
    with `direction_updates.py` and `direction_correction.{hpp,rs}`. Most C++
    and Rust filter updates accept the kinds from `SENSOR_GYROSCOPE` to
    `SENSOR_FINE_EARTH_SENSOR` as a range, and a new kind lies outside it. A
    reference direction that needs the orbit also belongs in the lists in
    `python/propagation/coupled_propagators/_estimator_tick.py` and the two
    `simulation_sampling` files. `sensor_code` in the C++ `handoff_py.cpp`
    maps class names to kinds.
13. **Results.** Add `<name>_clean` and `<name>_reading` at the end of
    `ResultsFormat` in `shared/simulationresult/resultsformat.py` and a
    `_sensor(...)` entry in `field_specs.py`. See
    [Adding an output field](adding_an_output_field.md).
14. **Plots and viewer.** In `shared/plotting/plot.py` add the bias unit and,
    if wanted, a plot class exported in `shared/plotting/__init__.py`. For
    the viewer see `shared/viewer/fov.py`, `shared/viewer/from_results.py`
    and `viewer/src/overlays/sensors_viz.gd`.

## Tests and docs

15. Add a unit test per backend, and register the C++ and Rust ones. Check
    the reading against a geometry worked out by hand in
    `GenADCS/tests/conformance/hardware/ADCS_subsystem/` and extend
    `test_sensor_records.py` there. Add the sensor to `OUTPUT` and to
    `_satellite` in `GenADCS/tests/conformance/hardware/test_every_device.py`.
    Add a phrase to `README.md` and to `COVERED` in
    `GenADCS/tests/backends/shared/docs/test_readme_features.py`. Update the
    [sensors guide](../backends/hardware/sensors.md).

The simulation noise streams use the sensor's position in the satellite's
list, so a new sensor placed last leaves the other readings unchanged. The
stream tags are for direct calls on one sensor.

## If you forget a step

| Forgotten step | What happens | Loud or silent |
|---|---|---|
| Regenerate after editing the specification | Generated files are stale | Loud: `test_compiled_tables_match_the_specification` |
| Compare a kind with an integer | Works until codes change | Loud for `kind == 3`, `1 in code` and similar (`test_backends_compare_codes_by_name`). Silent for a name table such as `sensor_code` |
| `SPECS` entry | Setup rejects the class | Loud: `NotImplementedError` |
| `build_sensor` branch | A Python sensor passed to C++ is built with the star tracker arguments | Loud only if a field is missing or the constructor rejects them |
| Python `prepare_sensors` packing for a new record type | Setup stops | Loud: `TypeError` (`unknown sensor record`) |
| Python `sample_sensors` branch | The run stops at the first sample | Loud: `ValueError` (`unknown sensor kind`) |
| C++ `sensor_sampling.cpp` branch or `simulation_sampling.cpp` field name | The extension does not build | Loud: `static_assert` (`unknown sensor kind`) |
| C++ `isinstance` chain | The run stops during setup | Loud: `TypeError` |
| Rust `match` arm | The run stops at the first sample | Loud: `unknown sensor kind`, as an error from the sampler in `simulation_sampling.rs` and as a panic (`unreachable!`) from the other arms |
| Filter update | The filter skips the reading | Silent: each filter passes over kinds it does not handle |
| `_BIAS_WIDTHS` | `estimate_bias=True` adds no bias state | Silent |
| `_NOISE_SIZES` | The covariance is checked as 3x3 | Loud only for another size |
| `ResultsFormat` and `field_specs.py` out of step | | Loud: `test_all_backends_publish_every_recording_option` |
| `test_every_device.py` | | Loud: `test_native_cpp_device_replay` compares `OUTPUT` with the specification |
| `README.md` phrase | | Loud: `test_readme_features.py` |
