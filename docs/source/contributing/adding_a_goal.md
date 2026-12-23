# Adding a pointing goal

A goal turns the state and the epoch into a reference attitude and rate. It
is a class with the same name in all three backends, one `GOAL_*` kind in
the generated specification and one record in `shared/goal_records.py`.
Python evaluates goals from a numeric table inside the compiled loop. C++ and
Rust build a native goal object from the record and call its `reference`.
Read the [code layout](code_layout.md) first.

Start with an existing goal that takes similar inputs. For an orbit-relative
direction, trace `NadirGoal` and `GOAL_NADIR` from the repository root.

```sh
git grep -nE 'NadirGoal|GOAL_NADIR' -- GenADCS/backends
```

Paths in the checklist start at `GenADCS/backends/`. Each backend has a
`hardware/ADCS_subsystem/goals/` directory.

**Without editing the library** you can point any body axis with `boresight`
on [the goals that take it](../backends/hardware/goals.md), or give a fixed
attitude, rate or pair of vectors. There is no custom goal. All three
backends reject a subclass with `NotImplementedError` during setup
(`goal_kind` in `shared/goal_records.py`), even when it inherits
`reference()` unchanged.

## Specification

1. **Specify the reference.** Define inputs, frames, units, boresight, roll,
   target rate and behavior for degenerate inputs.
2. **Register the kind.** Add a new integer to `goals` in
   `tools/runtime_spec.json`, run `python tools/generate_runtime_spec.py` and
   commit the generated files. Compare against the generated `GOAL_*` name,
   never against the integer.

   The position of the code matters. Python selects two families by range:
   `GOAL_NADIR <= kind <= GOAL_SUN` for the orbit-frame goals and
   `GOAL_BFIELD <= kind <= GOAL_PERP_BFIELD` for the magnetic-field goals, in
   `pointing_roll`, `evaluate_goal` and `require_goal_field_model` in
   `python/hardware/ADCS_subsystem/state_machine.py`. Existing codes cannot
   move, so a new goal gets a code after the last one and belongs to neither
   family. Give it its own branch in those three functions.

## Shared

3. **Record.** In `shared/goal_records.py`, add the kind to `SPECS` with a
   typed record. Reuse a record when its fields match. Constructors resolve
   defaults before registration, so every field must exist, including fields
   whose value may be `None`.
4. **Does it need the orbit?** A goal is taken to need position and velocity
   unless it is listed as independent of them, in four places:
   `shared/onboard_inputs.py` (the setup check for a missing orbit
   estimator), `_orbital_goal` in `python/propagation/_control_loop.py`,
   `needs_orbit` in `cpp/propagation/control_loop.cpp`, and the Rust goal's
   own `requires_orbit` (the trait default is `true`).
5. **Replay.** Check the goal entries in
   `shared/simulationresult/configuration/satellite_codec.py`. Save and reload
   an example, then evaluate its reference again.

## Python

6. **Class.** Implement it under `python/hardware/ADCS_subsystem/goals/` and
   export it in that directory's `__init__.py` and in `python/__init__.py`.
7. **Table and kernel.** In `python/hardware/ADCS_subsystem/state_machine.py`,
   pack the record in `GoalTable.register` (its last `else` is the
   two-vector record) and add the numerical branch to `evaluate_goal`. The
   Python row has ten slots: seven parameters, then the pointing axis that
   `goal_pointing_axis` reads. Check both direct references and mode changes.

## C++

8. Add the header and implementation in `cpp/hardware/ADCS_subsystem/goals/`,
   include the header in `goals.hpp`, register the binding in `goals_py.cpp`,
   list new sources in `cpp/CMakeLists.txt` and export the class in the
   `__init__.py` files. Add the class to the cast chain in
   `GoalTable::register_goal` in `cpp/hardware/ADCS_subsystem/state_machine.cpp`
   and build it from the record in `extract_goal` in
   `cpp/propagation/uncoupled_py.cpp`. The native parameter row has four
   slots (`goal_param_width` in the specification; the C++ table types it as
   `Eigen::Vector4d`), not Python's ten. The goal object holds the rest.

## Rust

9. Add the implementation in `rust/hardware/ADCS_subsystem/goals/`, its
   `mod.rs` export, the `goals_py.rs` binding and the `__init__.py` exports.
   Build it from the record in `extract_goal` in
   `rust/propagation/coupled_propagators/control_loop_py.rs`, which also
   fills the `GOAL_PARAM_WIDTH` row.

## Tests and docs

10. Add a known direction and rate in
    `GenADCS/tests/conformance/hardware/ADCS_subsystem/` (see
    `test_quaternionpd_and_goals_simulate.py` for a controller-level check)
    and extend `goals/test_goal_records.py` there. Extend
    `GenADCS/tests/differential/hardware/ADCS_subsystem/test_goals.py` for
    three-backend agreement. Add a phrase to `README.md` and to `COVERED` in
    `GenADCS/tests/backends/shared/docs/test_readme_features.py`. Update the
    [goals guide](../backends/hardware/goals.md).

## If you forget a step

| Forgotten step | What happens | Loud or silent |
|---|---|---|
| Regenerate after editing the specification | Generated files are stale | Loud: `test_compiled_tables_match_the_specification` |
| `SPECS` entry | Setup rejects the class | Loud: `NotImplementedError` |
| Python `evaluate_goal` branch | The first evaluation stops the run | Loud: `ValueError("unknown goal code")` |
| Renumber codes to place the new goal inside a family range | Every later goal changes family, and saved runs change meaning | Silent in the kernels. `test_controller_goal_and_estimator_codes_are_stable` pins only three goal codes |
| Python `GoalTable.register` branch | The record is packed as a two-vector goal | Loud only because the fields are missing (`AttributeError`) |
| `pointing_roll` branch | Roll is reported as not applicable (`-1`) | Silent |
| C++ `register_goal` or `extract_goal` | Setup stops | Loud: `unsupported Goal` or `unsupported goal kind` |
| Rust `extract_goal` arm | Setup stops | Loud: `unsupported goal kind` |
| "Independent of the orbit" lists | The goal is treated as needing the orbit, on that backend only | Silent until a run has no orbit estimate. Then the backends differ |
| A fifth native parameter | It does not fit the four-slot row | Loud: a compile error in both. Keep it in the goal object |
| Differential test | Nothing compares the backends for this goal | Silent |
