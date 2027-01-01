# Adding a controller

A built-in control law is a class with the same name and constructor in all
three backends, one `CTRL_*` kind in the generated specification, a record in
`shared/controller_records.py`, a row in each backend's controller table and
one branch in each backend's control step. This page is for a complete law
such as `WisniewskiPD`. Feedback, allocation and desaturation stages of
`AttitudeController` follow the same pattern through `_STAGES` in the record
module. Read the [code layout](code_layout.md) first.

Trace `WisniewskiPD` from the repository root.

```sh
git grep -nE 'WisniewskiPD|WISNIEWSKI_PD|wisniewski_pd' -- GenADCS tools
```

Paths in the checklist start at `GenADCS/backends/`. Each backend has a
`hardware/ADCS_subsystem/controllers/` directory.

**Without editing the library** wrap your law in
[`CustomController`](../backends/hardware/controllers/custom.md) and run it
on the Python backend. Numba compiles the function, or
`CustomController.from_python` calls ordinary Python. C++ and Rust reject a
`CustomController`, and any class that is not an exported built-in, with
`NotImplementedError` during setup (`_identify` in
`shared/controller_records.py`). A subclass of a built-in law is rejected
too: on Python with a `TypeError` that points to `CustomController`.

## Specification

1. **Specify the law.** Define its inputs (estimate or truth, which sensor
   readings), the goal kinds it accepts, the commands it writes (wheel
   torque, dipole), its gains with units, and what it does without a reading.
2. **Register the kind.** Add a new integer to `controllers` in
   `tools/runtime_spec.json`, run `python tools/generate_runtime_spec.py` and
   commit the generated files. `controller_param_width` is the length of the
   parameter row. Raise it only if the law needs more than eight scalars.

## Shared

3. **Record.** In `shared/controller_records.py`, add the class name to
   `_CONTROLLERS`. Add a branch to `snapshot_controller`, which rebuilds the
   law through the Python constructor so that edited gains are validated
   again, and to `lower_controller`, which returns the record the native
   adapters read. Reuse a record (`Stabilization` holds `kp`, `kd`,
   `epsilon`, `gyro_compensation`) or add one. The record's `kind` is the
   class name, not the integer.
4. **Inputs.** `shared/onboard_inputs.py` decides which estimates a law
   needs. It lists the laws that need none (`NoController`, `BDot`,
   `BCross`) and reads `gyro_compensation` to decide about wheel momentum.

## Python

5. **Law.** Add `<law>.py` with the class and a Numba `step` kernel. The
   class sets `kind` to the generated code and defines `to_params`,
   `validate_sensors` and, for matrix gains, `to_matrices`. Export it in the
   `__init__.py` of the directory, of `ADCS_subsystem/` and of `hardware/`,
   and in `python/__init__.py`. Alias the code in `controller.py`.
6. **Table and step.** In `controllers/runtime.py`, `ControllerTable.register`
   copies `to_params()` into the row and takes `kp` and `kd` from
   `to_matrices()` only for the classes it names: add yours. Add the branch
   to `step_controller`. Document the slot layout next to `to_params`. For
   `WisniewskiPD` slot 1 is the gyro compensation flag, and other code reads
   that slot by position.
7. **Wheel momentum.** `python/propagation/_control_loop.py` names the laws
   that read wheel momentum (`uses_wheels`), so that a missing measurement is
   reported. `step_controller` names the laws that get the gyroscopic
   torque. Add the law to both if it compensates.

## C++

8. Add `<law>.hpp` and `<law>.cpp`, include the header in `controllers.hpp`,
   bind the class in `controllers_py.cpp`, export it in the `__init__.py`
   files and list the source in every target of `cpp/CMakeLists.txt` that
   lists `wisniewski_pd.cpp`. The class overrides `kind()` and `to_params()`.
9. In `controllers/runtime.cpp`, add the class to the cast chain in
   `ControllerTable::register_controller` (it supplies `kp` and `kd`) and
   the branch to the step function. Build the law from the record in
   `extract_controller` in `cpp/propagation/uncoupled_py.cpp`. Add it to
   `needs_wheel_momentum` in `cpp/propagation/control_loop.cpp` if it
   compensates.

## Rust

10. Add `<law>.rs`, declare and export it in `controllers/mod.rs`, bind it in
    `controllers_py.rs` and export it in the `__init__.py` files. Implement
    the `Controller` trait: `kind`, `to_params`, `validate_sensors` and
    `feedback_matrices` (the default returns `None`, which the table stores
    as zero gains).
11. Add the branch to the step function in `controllers/runtime.rs`. Build
    the law from the record in `extract_controller` in
    `rust/propagation/coupled_propagators/control_loop_py.rs`. Add the
    binding class to the list that `ADCSMode` accepts in
    `rust/hardware/ADCS_subsystem/state_machine_py.rs`. Add it to
    `needs_wheel_momenta` in `control_loop.rs` if it compensates.

## Tests and docs

12. Add a unit test per backend and register the C++ one in the `ctrl_test`
    list of `cpp/CMakeLists.txt` and the Rust one in `controllers/mod.rs`.
    Extend `test_controller_records.py` and add a closed-loop check in
    `GenADCS/tests/conformance/hardware/ADCS_subsystem/`. Add the law to
    `GenADCS/tests/differential/simulate_parity/test_controllers_parity.py`.
    Add a phrase to `README.md` and `COVERED` in `test_readme_features.py`.
    Add a page under `docs/source/backends/hardware/controllers/`, link it
    from that directory's `index.md`, and cite the source in
    [citations](citations.rst).

## If you forget a step

| Forgotten step | What happens | Loud or silent |
|---|---|---|
| `_CONTROLLERS` entry | Setup rejects the class on every backend | Loud: `TypeError` on Python, `NotImplementedError` on C++ and Rust |
| `snapshot_controller` or `lower_controller` branch | Setup stops | Loud: `NotImplementedError` (`No setup record`, `No native adapter`) |
| Step branch | The first control tick stops the run | Loud: `unknown controller code` on all three |
| Python `register` class tuple, C++ cast chain or Rust `feedback_matrices` | The table holds zero `kp` and `kd`. The law commands no torque | Silent |
| `extract_controller` branch (C++ or Rust) | Setup stops | Loud: `unsupported Controller` / `unsupported controller type` |
| Rust `state_machine_py.rs` list | `ADCSMode(controller=...)` is refused | Loud: `TypeError` |
| "Uses wheel momentum" lists | On that backend, a missing wheel momentum measurement is not reported for this law, and the control step still runs | Silent |
| Gyroscopic torque list in the step | `gyro_compensation=True` has no effect | Silent |
| More parameters than `CTRL_PARAM_WIDTH` | C++ and Rust copy the first eight and drop the rest | Silent |
| Parity test | Nothing compares the backends for this law | Silent |
