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

3. **Selection check.** Add the class name to `check_magnetic_model` in
   `shared/magnetic_setup.py`. Several error messages list the supported
   names (`IGRF14, CHAOS8 or WMM`); search for that text and update each.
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
     `_magnetic_tables` (class to kind and arrays) and the field evaluation
     in the derivative;
   - `python/hardware/ADCS_subsystem/sensors/sensor_sampling.py`, in two
     places. Their last `else` is CHAOS-8;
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
   `cpp/propagation/coupled_propagators/_coupled_dynamics.py` maps the class
   name to the kind. Its last `else` is `MAGNETIC_IGRF14`. Add a member to
   `Runtime` in `_coupled_dynamics.hpp` and construct the model in
   `_coupled_dynamics.cpp`, in `sensor_sampling.cpp`, in
   `cpp/propagation/attitude_propagators/simulation_sampling.cpp` and, for
   the field goals, in `cpp/propagation/uncoupled_py.cpp` and
   `cpp/hardware/ADCS_subsystem/goals/goals_py.cpp`.

## Rust

9. **Class and binding.** Add `<model>.rs`, `<model>_py.rs` and the
   `<model>.py` wrapper, declare them in
   `rust/environment/magnetic_field_model/lib.rs`, and add a variant and a
   constructor to `NativeMagneticField` in `native.rs`.
10. **Consumers.** The adapter
    `rust/propagation/coupled_propagators/_coupled_dynamics.py` maps the
    class name to the kind. Its last `else` is `MAGNETIC_NONE`. Add the kind
    to the `match` in `_coupled_dynamics_py.rs`, in `sensor_sampling.rs`
    and in `rust/hardware/ADCS_subsystem/goals/_bfield_goal.rs`.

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
branches are in `_coupled_dynamics.cpp` and `runtime_python.hpp`, and in
`_coupled_dynamics_py.rs`. Space weather inputs go through
`shared/space_weather.py`. Update the
[atmosphere guide](../backends/environment/atmosphere.md).

## If you forget a step

| Forgotten step | What happens | Loud or silent |
|---|---|---|
| `check_magnetic_model` name | Setup rejects the class | Loud: `ValueError` |
| Python `_magnetic_tables` branch | The kind is `MAGNETIC_NONE` | Silent unless a consumer checks the kind |
| Python derivative or `estimator_inputs` branch | No branch runs and the field keeps its placeholder value | Silent |
| Python `sensor_sampling.py` branch | The magnetometer is sampled with the CHAOS-8 kernel on the new coefficients | Silent |
| Python `_bfield_kernels.py` branch | A field goal stops the run | Loud: `ValueError` |
| C++ adapter name | The run uses IGRF-14 | Silent |
| C++ construction in `_coupled_dynamics.cpp` | Setup stops when a dipole or torquer needs the field | Loud: `unsupported magnetic model` |
| Rust adapter name | The kind is `MAGNETIC_NONE` | Loud where a consumer needs the field (`unsupported magnetic model`, `magnetometer requires a magnetic model`) |
| Rust `match` arms | Setup stops | Loud: an error for the unsupported or missing model |
| Atmosphere branch, Python derivative or Rust `match` | The run uses NRLMSISE-00 | Silent |
| Atmosphere branch, C++ | Drag stops the run | Loud: `drag requires NRLMSISE00 or SMADAtmosphere` |
| `_ENV_MODELS` and `_ENV_KNOWN` | The run is saved as not rerunnable | Silent at save time. Loud on rerun |
| Package data in `pyproject.toml` | An installed wheel lacks the coefficient file | Silent in an editable checkout |
