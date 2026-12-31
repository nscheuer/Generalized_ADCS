# Adding an environment model

An environment model supplies a quantity that the dynamics, the sensors, the
filters and some goals all read during a run: the magnetic field or the
atmospheric density. The user passes one object in `Environment`. At setup
each backend reduces it to a kind code from the generated specification plus
coefficient arrays, and every compiled consumer selects its kernel from that
code. A new model therefore needs one kernel per backend and one branch in
each consumer. Read the [code layout](code_layout.md) first.

This page follows the magnetic field model `WMM` and its code
`MAGNETIC_WMM`. The atmosphere follows the same pattern with fewer consumers
and is summarized at the end.

```sh
git grep -nE 'WMM|wmm' -- GenADCS/backends tools pyproject.toml
```

Paths in the checklist start at `GenADCS/backends/`. Each backend has an
`environment/magnetic_field_model/` directory.

**Without editing the library** choose `IGRF14`, `CHAOS8` or `WMM`. A class
of your own as `environment.magnetic_field` raises `ValueError` during setup
on all three backends (`check_magnetic_model` in `shared/magnetic_setup.py`),
and so does a subclass, because the compiled kernels would not call it. For
the atmosphere, `SMADAtmosphere(altitude_range, rho_range)` takes your own
density table on every backend. Compiled drag accepts no other atmosphere
class.

## Specification

1. **Specify the model.** State the source and its validity interval, the
   frame and units of the result, the epoch handling, and what happens
   outside the interval. Put the coefficient file under
   `GenADCS/kernels/environment/magnetic_field_model/<model>/` and declare it
   as package data in `pyproject.toml`.
2. **Register the kind.** Add a new integer to `magnetic` in
   `tools/runtime_spec.json`, run `python tools/generate_runtime_spec.py` and
   commit the generated files.

## Shared

3. **Selection check.** Add the class name and its kind to
   `_MAGNETIC_KINDS` in `shared/magnetic_setup.py`. `check_magnetic_model`
   and `magnetic_kind` in that file both read this table, and every backend
   takes the kind from `magnetic_kind`. Several error messages list the
   supported names (`IGRF14, CHAOS8 or WMM`); search for that text and update
   each.
4. **Save and reload.** In `shared/simulationresult/configuration/codecs.py`,
   add the class to `_ENV_MODELS` (role, encoder, decoder), its saved
   attributes to `_ENV_KNOWN` and its private caches to `RUNTIME_STATE`.

## Python

5. **Class and kernel.** Add the class and a Numba field function under
   `python/environment/magnetic_field_model/<model>/`. Export the class in
   `python/environment/__init__.py` and `python/__init__.py`.
6. **Consumers.** Each of these selects the kernel with its own `if` chain on
   `magnetic_kind`. Add a branch to every one:
   - `python/propagation/coupled_propagators/_coupled_dynamics.py`:
     `_magnetic_tables` (the coefficient arrays of the class; the kind comes
     from `magnetic_kind`) and the field evaluation in the derivative;
   - `python/hardware/ADCS_subsystem/sensors/sensor_sampling.py`, in two
     places. Their last `else` raises `unknown magnetic field kind`;
   - `python/hardware/ADCS_subsystem/estimator/runtime.py` (`estimator_inputs`);
   - `python/hardware/ADCS_subsystem/goals/_bfield_kernels.py` and
     `require_goal_field_model` in `state_machine.py`.

## C++

7. **Class and binding.** Add `<model>.hpp`, `<model>.cpp`, `<model>_py.cpp`
   and the `<model>.py` shim, declare and call the binding in
   `cpp/environment/module_py.cpp`, add the native class to
   `cpp/environment/native_models.hpp`, and list the source in every target
   of `cpp/CMakeLists.txt` that lists `wmm.cpp`.
8. **Consumers.** The setup adapter
   `cpp/propagation/coupled_propagators/_coupled_dynamics.py` takes the kind
   from the shared `magnetic_kind`, so it needs no edit. Add a member to
   `Runtime` in `_coupled_dynamics.hpp` and construct the model in
   `_coupled_dynamics.cpp`, in `sensor_sampling.cpp`, in
   `cpp/propagation/attitude_propagators/simulation_sampling.cpp` and, for
   the field goals, in `cpp/propagation/uncoupled_py.cpp` and
   `cpp/hardware/ADCS_subsystem/goals/goals_py.cpp`. Add the member to the
   two chains that evaluate the field, in the derivative and in
   `sensor_sampling.cpp`. Their last `else` throws
   `unknown magnetic field kind`.

## Rust

9. **Class and binding.** Add `<model>.rs`, `<model>_py.rs` and the
   `<model>.py` wrapper, declare them in
   `rust/environment/magnetic_field_model/lib.rs`, and add a variant and a
   constructor to `NativeMagneticField` in `native.rs`.
10. **Consumers.** The adapter
    `rust/propagation/coupled_propagators/_coupled_dynamics.py` also takes
    the kind from `magnetic_kind` and needs no edit. Add the kind to the
    `match` in `_coupled_dynamics_py.rs`, in `sensor_sampling_py.rs` and in
    `rust/hardware/ADCS_subsystem/goals/_bfield_goal.rs`.

## Tests and docs

11. Add a unit test per backend, registering the C++ and Rust ones. Compare
    the field with the published test values of the model in
    `GenADCS/tests/conformance/environment/magnetic_field_model/`. Run one
    closed-loop case with a magnetometer, magnetorquers and a field goal on
    all three backends, as
    `GenADCS/tests/differential/solver/test_chaos8_simulate_differential.py`
    does. Extend
    `GenADCS/tests/conformance/configuration/test_environment_exports.py`.
    Update the [magnetic field guide](../backends/environment/magnetic_field_model.md)
    and cite the model in [citations](citations.rst).

## Atmosphere models

The codes are `atmosphere` in the specification. Python selects the kind
in `_compiled_environment` and its tables in `_coupled_dynamics.py`, and the
density kernel is chosen in the derivative there and in `estimator_inputs`
in `estimator/runtime.py`. The C++ and Rust adapters map the class name
through `_ATMOSPHERE_KINDS` in their `_coupled_dynamics.py`. The native
branches are in `_coupled_dynamics.cpp`, `runtime_python_py.hpp` and
`cpp/propagation/attitude_propagators/simulation_sampling.cpp`, and in
`_coupled_dynamics_py.rs`. The Python and C++ density chains and the Rust
`match` name the kinds they accept and reject any other with
`drag requires NRLMSISE00 or SMADAtmosphere`.
Space weather inputs go through `shared/space_weather.py`. Update the
[atmosphere guide](../backends/environment/atmosphere.md).

## If you forget a step

| Forgotten step | What happens | Loud or silent |
|---|---|---|
| `_MAGNETIC_KINDS` entry | Setup rejects the class on all three backends | Loud: `ValueError` (`environment.magnetic_field must be IGRF14, CHAOS8 or WMM`) |
| Python `_magnetic_tables` branch | The kind is set but the coefficient arrays stay empty | Silent at setup |
| Python derivative or `estimator_inputs` branch | The run stops when the field is needed | Loud: `ValueError` (`magnetic torque requires environment.magnetic_field`, `unknown magnetic field kind`) |
| Python `sensor_sampling.py` branch | The run stops when a magnetometer is sampled | Loud: `ValueError` (`unknown magnetic field kind`) |
| Python `_bfield_kernels.py` branch | A field goal stops the run | Loud: `ValueError` |
| C++ construction in `_coupled_dynamics.cpp` | Setup stops when a dipole or torquer needs the field | Loud: `unsupported magnetic model` |
| C++ construction in `sensor_sampling.cpp` or `simulation_sampling.cpp` | The run stops when a magnetometer or a filter needs the model | Loud: `magnetometer requires a magnetic model`, `unknown magnetic field kind` |
| Rust `match` arms | Setup stops | Loud: an error for the unsupported or missing model |
| Atmosphere class in `_compiled_environment` or `_ATMOSPHERE_KINDS` | With drag in the dynamics, setup stops. With drag only in a filter, the kind is `ATMOSPHERE_NONE` and the filter uses NRLMSISE-00 with the default indices | Loud with drag in the dynamics: `compiled drag requires environment.atmosphere=NRLMSISE00() or SMADAtmosphere()`. Silent for a filter |
| Atmosphere branch in a density chain or in the Rust `match` | Drag stops the run | Loud: `drag requires NRLMSISE00 or SMADAtmosphere` |
| `_ENV_MODELS` and `_ENV_KNOWN` | The run is saved as not rerunnable | Silent at save time. Loud on rerun |
| Package data in `pyproject.toml` | An installed wheel lacks the coefficient file | Silent in an editable checkout |
