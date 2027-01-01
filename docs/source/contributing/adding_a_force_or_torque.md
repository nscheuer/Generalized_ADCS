# Adding a force or torque model

A force or torque model has two parts. The class a user puts in
`dynamics.forces` or `dynamics.torques` holds the parameters and an
`evaluate` method. The compiled derivative never calls that method: at setup
each backend turns the list of models into flags and arrays on its runtime
record, and the kernel adds the term when its flag is set. A new model
therefore needs a kernel function per backend, a flag, and a line in each
sum. Read the [code layout](code_layout.md) first.

Trace `LunisolarForceModel` and its flag `third_body` from the repository
root.

```sh
git grep -nEi 'Lunisolar|third_body' -- GenADCS/backends
```

Paths in the checklist start at `GenADCS/backends/`. Each backend has a
`dynamics/<model>/` directory and
`propagation/coupled_propagators/_coupled_dynamics.*`.

**Without editing the library** use `ConstantTorqueModel` or
`BodyFixedForceModel` for a known disturbance, which are summed when listed
more than once, or the built-in models with your own geometry and
coefficients. There is no custom force. A subclass, or any other class, in
the lists raises `TypeError` during setup on all three backends, because the
kernels would not call its `evaluate`.

## Specification

1. **Specify the model.** State the equation, frames and units, whether it is
   a force (inertial, at the centre of mass) or a torque (body frame), which
   environment inputs it needs (Sun, Moon, field, density), and whether it is
   gravitational. A model has no entry in `tools/runtime_spec.json`.

## Python

2. **Kernel and class.** Under `python/dynamics/<model>/`, add a Numba
   function for the term and the class with `evaluate`. Export both in the
   model directory's `__init__.py` and in `python/dynamics/__init__.py`.
3. **Runtime.** In `python/propagation/coupled_propagators/_coupled_dynamics.py`:
   add the class to `supported` in `_check_model_types` and to its force or
   torque tuple, to the single-instance tuple in `_check_model_counts` unless
   instances add up, and to `_SelectedModels` and `_select_models`. Add the
   flag and any arrays to the runtime record and fill them where the record
   is built. Add the term to the derivative. The file has more than one
   derivative kernel, and each sums the terms separately. If the model needs
   the Sun, Moon, field or density, extend `environment_requirements`.

## C++

4. **Kernel and class.** Add `<name>.hpp`, `<name>.cpp` and `<name>_py.cpp`
   under `cpp/dynamics/<model>/`, declare and call its `bind_...` function in
   `cpp/dynamics/module_py.cpp`, and list the source in every target of
   `cpp/CMakeLists.txt` that lists `lunisolar.cpp`. The user-facing class is
   a Python class in `<name>.py` that calls the bound function.
5. **Runtime.** Add the flag to `Runtime` in `_coupled_dynamics.hpp`, read it
   in `runtime_python_py.hpp`, and add the term in `_coupled_dynamics.cpp`. In
   the setup adapter `cpp/propagation/coupled_propagators/_coupled_dynamics.py`,
   add the name to `_SUPPORTED_FORCE_NAMES` or `_SUPPORTED_TORQUE_NAMES`, to
   the single-instance tuple, and set the flag.

## Rust

6. **Kernel and class.** Add `<name>.rs` and `<name>_py.rs` under
   `rust/dynamics/<model>/`, include them in `rust/dynamics/lib.rs` and
   register the function there. The class is again a Python class in
   `<name>.py`.
7. **Runtime.** Add the flag to `Runtime` in `_coupled_dynamics.rs` and the
   term to the derivative, read the flag in `_coupled_dynamics_py.rs`, and
   update `_FORCE_NAMES` or `_TORQUE_NAMES` and the flag in the adapter
   `rust/propagation/coupled_propagators/_coupled_dynamics.py`.

## Shared

8. **Split solver.** A split solver advances the orbit without the coupled
   forces, so each backend refuses force flags it would drop:
   `require_two_body_orbit` and `require_sgp4_orbit` in
   `python/propagation/uncoupled.py`, `cpp/propagation/uncoupled.cpp` and
   `rust/propagation/separate_solver.rs`. Add a new orbital force to both
   functions in all three.
9. **Accelerometer.** The samplers subtract gravity from the acceleration to
   get specific force. A new gravitational force must be subtracted as the
   lunisolar term is, in `sensor_sampling.py`, `sensor_sampling.cpp`, and the
   Rust `sensor_sampling_py.rs` and `simulation_sampling.rs`.
10. **Results.** Add the per-term field to `ResultsFormat` and
    `field_specs.py`, to `ENVIRONMENT_FORCE_FIELDS` or
    `ENVIRONMENT_TORQUE_FIELDS` in `shared/simulationresult/record.py`, and
    to the `force_models` or `torque_models` map in `record_samples`, which
    calls the class's `evaluate` after the run. Add the name to
    `_SINGLE_FORCE_MODELS` or `_SINGLE_TORQUE_MODELS` if it applies. See
    [Adding an output field](adding_an_output_field.md).
11. **Save, reload and Monte Carlo.** Add the fields to `_DYNAMICS_FIELDS` in
    `shared/simulationresult/configuration/codecs.py`. If the model copies
    mass, inertia or panels from the geometry, add it to
    `_GEOMETRY_MODEL_FIELDS` and `_rebuild_geometry_model` in
    `shared/montecarlo.py`.
12. **Estimators (optional).** A dynamics-based filter includes a torque only
    when its name is in the estimator's `process_model` list
    (`DISTURBANCE_TORQUES` in Python and Rust, `kDisturbanceNames` in C++).
    Leave it out unless you add it there in all three.

## Tests and docs

13. Add a unit test per backend under `GenADCS/tests/backends/`, registering
    the C++ and Rust ones, a binding test under
    `GenADCS/tests/bindings/dynamics/`, an independent value and a simulated
    run under `GenADCS/tests/conformance/dynamics/<model>/`, and a
    three-backend comparison under `GenADCS/tests/differential/dynamics/<model>/`.
    Add a page under `docs/source/backends/dynamics/`, link it from the
    [dynamics index](../backends/dynamics/index.md) and cite the source in
    [citations](citations.rst).

## If you forget a step

| Forgotten step | What happens | Loud or silent |
|---|---|---|
| `supported` in Python, or the name sets in the C++ and Rust adapters | That backend refuses the model | Loud: `TypeError` |
| Flag or term in one derivative kernel | The model is accepted and has no effect in that kernel | Silent. Only a test that compares the trajectory finds it |
| Single-instance tuple | A second instance is accepted and dropped | Silent |
| Split-solver rejection | The split solver drops the force | Silent |
| Accelerometer gravity term | The accelerometer reads a gravitational force as specific force | Silent |
| `ENVIRONMENT_*_FIELDS` | `environmental_*` and `total_*` omit the term | Silent |
| `force_models` or `torque_models` map | The per-term field cannot be computed | Loud when the field is requested |
| `_DYNAMICS_FIELDS` | The codec raises `NotStoredError` for the model, and the run is saved as not rerunnable | Silent at save time. Loud on rerun |
| `_GEOMETRY_MODEL_FIELDS` | A Monte Carlo draw of mass or geometry does not reach the model | Silent |
| Estimator disturbance list | The filter does not model the torque | Silent, and intended unless you opt in |
