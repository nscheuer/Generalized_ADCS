# Adding an attitude estimator

A built-in attitude estimator is a class with the same name and constructor
in all three backends, one `EST_*` kind in the generated specification and
one name in `shared/estimator_records.py`. Each backend then selects its
compiled update from the class: Python by a kind code in
`estimator/runtime.py`, C++ by `dynamic_cast` in the simulation sampler, and
Rust by the class name and an `enum`. Read the [code layout](code_layout.md)
first.

Trace the newest one, `AttitudeREQUEST`, from the repository root. It shares
`attitude_determination.*` with QUEST and TRIAD. For a filter with a
covariance and a process model, trace `AttitudeSequentialUKF` as well.

```sh
git grep -nE 'AttitudeREQUEST|EST_REQUEST|Request\b' -- GenADCS tools
```

Paths in the checklist start at `GenADCS/backends/`. Each backend has a
`hardware/ADCS_subsystem/estimator/attitude_estimator/` directory.

**Without editing the library** wrap your update in
[`CustomEstimator`](../backends/hardware/custom_estimator.md), attach it to
`ADCSSubsystem` and run on the Python backend. C++ and Rust raise
`NotImplementedError` for it during setup. All three backends reject a
subclass of a built-in estimator (`estimator_kind` in
`shared/estimator_records.py`), because the compiled kernel would ignore its
overrides.

## Specification

1. **Specify the estimator.** Define the state and its error state, the
   covariance size, which sensor kinds it uses, the prediction (constant rate
   or dynamics), what it returns before it has a solution and when it fails.
2. **Register the kind.** Add a new integer to `estimators` in
   `tools/runtime_spec.json`, after the last built-in (`CUSTOM` is 100), run
   `python tools/generate_runtime_spec.py` and commit the generated files.

## Shared

3. **Identity.** Add the class name to `ATTITUDE_ESTIMATORS` in
   `shared/estimator_records.py`. `shared/validation.py` then accepts the
   exported class on every backend. `shared/estimator_overrides.py` handles
   `estimator_models` for any estimator and needs no edit.
4. **Name lists.** Some shared helpers name classes. `_predicts_wheels` in
   `shared/onboard_inputs.py` lists the determination methods that do not
   predict with wheels. `_estimator_step` in `shared/validation.py` lists the
   filters that get the large-step warning. Search `shared/` for
   `AttitudeMEKF` and `AttitudeQUEST` and decide for each list.

## Python

5. **Class and kernel.** Add the class, with `prepare()`, and its Numba
   kernels. Export it in the directory's `__init__.py`, in
   `python/hardware/ADCS_subsystem/__init__.py` and in `python/__init__.py`.
6. **Runtime.** In `python/hardware/ADCS_subsystem/estimator/runtime.py`:
   alias the code (`EST_REQUEST = runtime_codes.EST_REQUEST`), add the class
   to `_ESTIMATOR_KINDS`, to `_PROCESS_ESTIMATORS` if it predicts with
   dynamics, and add a branch to `update_estimator`. Pack options the kernel
   needs in `prepare_ukf_params`. A filter with its own prediction needs a
   branch in `_predict_span`, whose last `else` is the UKF prediction. A
   method without a prior belongs in the determination lists
   (`EST_QUEST, EST_TRIAD, EST_REQUEST`) in `switch_estimator` and in
   `python/propagation/coupled_propagators/_estimator_tick.py`.

## C++

7. **Class and binding.** Add `<name>.hpp`, `<name>.cpp` and `<name>_py.cpp`,
   call its binding from `module_py.cpp` in the same directory, export the
   class in the `__init__.py` files, and add the source to
   `attitude_estimator_native`, the binding to `_attitude_estimator` and the
   test to the `component` list in `cpp/CMakeLists.txt`.
8. **Simulation.** `_to_cpp_estimator` in `cpp/simulate.py` copies an
   estimator object of another backend into the C++ class of the same name. Add a branch, and add
   the name to `_PROCESS_ESTIMATORS` there if it takes a process model. In
   `cpp/propagation/attitude_propagators/simulation_sampling.cpp`, add the
   `dynamic_cast` flag where an estimator is loaded, the branch in the
   update, and the name in `estimator_name()`.

## Rust

9. **Class and binding.** Add `<name>.rs` and `<name>_py.rs` and declare,
   export and register them in the directory's `mod.rs`. Export the class in
   the `__init__.py` files.
10. **Simulation.** Add a variant to `EstimateState` in
    `rust/propagation/coupled_propagators/simulation_sampling.rs` and, for an
    estimator a mode may select, to `ModeEstimator` in
    `rust/hardware/ADCS_subsystem/state_machine.rs`. The compiler then lists
    every `match` without a `_` arm. Three functions match on the Python
    class name instead and the compiler cannot check them:
    `estimate_state_from_py` and `filter_options` in `sensor_sampling_py.rs`,
    and `extract_mode_estimator` in `control_loop_py.rs`.

## Results, tests and docs

11. **Results.** The estimate and covariance columns are fixed by
    `shared/simulationresult/field_specs.py`. A different covariance size
    needs the Rust `covariance_size` and `estimate_columns` and the C++ and
    Python logs to agree. See [Adding an output field](adding_an_output_field.md).
12. **Tests.** Add a unit test per backend, registering the C++ and Rust
    ones, and a binding test in
    `GenADCS/tests/bindings/hardware/ADCS_subsystem/`. Check the estimate
    against an independent value in
    `GenADCS/tests/conformance/hardware/ADCS_subsystem/estimators/` and add
    the class to `test_estimator_identity.py` there. Compare the backends in
    `GenADCS/tests/differential/hardware/ADCS_subsystem/` and in
    `GenADCS/tests/differential/simulate_parity/test_estimator_loop_parity.py`.
    Add a phrase to `README.md` and `COVERED` in `test_readme_features.py`.
13. **Docs.** Update the [estimator guide](../backends/hardware/estimator.md)
    and [filter selection](../backends/hardware/filter_selection.md), and
    cite the source in [citations](citations.rst).

## If you forget a step

| Forgotten step | What happens | Loud or silent |
|---|---|---|
| `ATTITUDE_ESTIMATORS` entry | Setup rejects the class | Loud: `NotImplementedError` |
| Python `_ESTIMATOR_KINDS` entry | Setup stops | Loud: `TypeError("unsupported estimator")` |
| Python `update_estimator` branch | The first sensor tick stops the run | Loud: `unsupported estimator kind` |
| Python `_predict_span` branch | A filter that is not MEKF, EKF or SRUKF is predicted as a UKF | Silent |
| Python determination lists | A method without a prior is handled as a filter with a prior in `switch_estimator` and in the estimator tick | Silent |
| `_to_cpp_estimator` branch | Setup stops for a non-native object | Loud: `TypeError` |
| C++ `dynamic_cast` flag | Setup stops | Loud: `unsupported native attitude estimator` |
| C++ `estimator_name()` | Messages name the estimator `AttitudeMEKF` | Silent |
| Rust `estimate_state_from_py` or `extract_mode_estimator` arm | Setup stops | Loud: `unsupported Rust estimator` / `unsupported ADCSMode estimator` |
| Rust `filter_options` arm | The filter gets no process model and predicts at constant rate | Silent |
| A sensor kind in the new update | The estimator ignores that sensor | Silent. See [Adding a sensor](adding_a_sensor.md) |
| Loop parity test | Nothing compares the backends in a closed loop | Silent |
