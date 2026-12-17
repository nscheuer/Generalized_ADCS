# Adding a sensor

Start with an existing sensor whose reading has the same shape. For a pair of
angles, trace `FineEarthSensor` from the repository root.

```sh
git grep -nE 'FineEarthSensor|fine_earth_sensor' -- GenADCS/backends
```

Paths in the checklist start at `GenADCS/backends/`. Each backend has a
`hardware/ADCS_subsystem/sensors/` directory.

1. **Specify the measurement.** Define the ideal reading, its frame and units,
   the noise covariance, when no reading is available (`NaN` in the results)
   and the Jacobian with respect to a body-frame attitude error. Implement the
   Python class and export it in that directory's `__init__.py` and in
   `python/__init__.py`.
2. **Register the sensor.** Add an integer kind, the number of independent
   error components and a typed record to `shared/sensor_records.py`. Reuse an
   existing record when its fields match. All three simulators accept the exact
   exported classes and read only the record, once, before the run starts.
   Constructors resolve defaults, so every field must exist. A Python subclass
   cannot change a reading by overriding a method.
3. **Sample it in Python.** In
   `python/hardware/ADCS_subsystem/sensors/sensor_sampling.py`, add the name and
   the reading width, pack the record in `prepare_sensors` and add the branch to
   `sample_sensors`.
4. **Sample it in C++.** Add the class and its binding, include new sources in
   `cpp/CMakeLists.txt` and extend the sensor variant in
   `adcs_subsystem.hpp`. Build the native sensor from the record in
   `cpp/simulate.py`, cast it in `cpp/propagation/uncoupled_py.cpp` and update
   `cpp/propagation/coupled_propagators/sensor_sampling.cpp`.
5. **Sample it in Rust.** Add the class, its `mod.rs` export and its binding.
   Read the record in `sensor_spec` and add the branch in
   `simulation_sampling.rs`, both under `rust/propagation/coupled_propagators/`.
6. **Decide what the estimators do with it.** Add the measurement update to
   each filter that should use the sensor. An augmented filter also needs the
   width of its bias states.
7. **Record, save and plot it.** Add the `_clean` and `_reading` fields to
   `shared/simulationresult/resultsformat.py` and `field_specs.py`, and the
   class to `shared/simulationresult/configuration/satellite_codec.py`. Save and
   reload an example, then compare its readings.
8. **Test it.** Check the reading against a geometry worked out by hand in
   `GenADCS/tests/conformance/hardware/ADCS_subsystem/`, extend
   `test_sensor_records.py` there, and update the
   [sensors guide](../backends/hardware/sensors.md).

The noise streams use the sensor's position in the list, so a new sensor
placed at the end leaves the readings of the others unchanged.
