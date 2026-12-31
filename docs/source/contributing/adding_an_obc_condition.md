# Adding an OBC condition

An on-board computer condition is a trigger class that a `Transition` tests,
such as `SunAngleBelow`. At setup each backend compiles the triggers of a
state machine into a list of opcodes with parameters, in reverse Polish
order, and evaluates that list on every OBC tick. A new condition needs a
`COND_*` opcode in the generated specification, a class with the same name
in all three backends, a compile branch and an evaluate branch per backend.
Read the [code layout](code_layout.md) first.

Trace `SunAngleBelow` and `COND_SUN_ANGLE_BELOW` from the repository root.

```sh
git grep -nE 'SunAngleBelow|SUN_ANGLE_BELOW' -- GenADCS tools
```

Paths in the checklist start at `GenADCS/backends/`. Each backend has a
`hardware/OBC_subsystem/` directory with `state_machine.*` (the classes) and
`runtime.*` (compile and evaluate).

**Without editing the library** combine the built-in triggers with `&`, `|`,
`Not`, `HoldFor` and `Unavailable`, or drive a transition with a
`Telecommand` or the timeline. There is no custom condition. All three
backends reject a subclass of a trigger with `NotImplementedError` during
setup (`trigger_kind` in `shared/mission.py`), because the compiled table
cannot run a Python override. See the
[OBC guide](../backends/hardware/obc_subsystem.md).

## Specification

1. **Specify the condition.** State the quantity, its unit and source (truth
   or which estimate), the comparison, and the result when the input is
   missing. A condition has three values: true, false and unknown. `Not`,
   `And`, `Or` and `Unavailable` treat unknown in a defined way, so decide
   which missing input makes yours unknown.
2. **Register the opcode.** Add the next integer to `conditions` in
   `tools/runtime_spec.json`. The codes must stay contiguous from 1. Run
   `python tools/generate_runtime_spec.py` and commit the generated
   `condition_codes.{hpp,rs}` and `shared/_runtime_spec.py`.
   `CONDITION_CODE_MAX` follows.

## Shared

3. **Identity.** `trigger_kind` accepts a class listed in `__all__` of a
   backend's `hardware/OBC_subsystem/__init__.py`, so the exports in the steps
   below are also the registration.
4. **Diagram.** Add the label to `format_trigger` in `shared/obc_puml.py`.
   Check the trigger entries in
   `shared/simulationresult/configuration/satellite_codec.py` and save and
   reload a state machine that uses the condition.

## Python

5. **Class.** Add the class to `python/hardware/OBC_subsystem/state_machine.py`
   with its argument checks. Export it in `OBC_subsystem/__init__.py` and in
   `python/hardware/__init__.py`.
6. **Compile and evaluate.** In `python/hardware/OBC_subsystem/runtime.py`:
   import the generated code, add a branch to `_ConditionCompiler.compile`
   that emits the opcode with its parameter, and a branch to `_eval_cond_rpn`
   that pushes the result. After the evaluation chain the same function
   records which missing input made a result unknown: add the opcode there.
   Add it to `unavailable_signal`, which names that input in the error
   message. `_check_condition_stack` counts every opcode as an operand except
   the operators it names. Add a new operator there.

## C++

7. **Class and binding.** Add the class to `state_machine.hpp` and
   `state_machine.cpp`, bind it in `obc_py.cpp` and export it in
   `cpp/hardware/OBC_subsystem/__init__.py` and `cpp/hardware/__init__.py`.
8. **Compile and evaluate.** In `cpp/hardware/OBC_subsystem/runtime.cpp`, add
   the class to the cast chain that emits opcodes and a `case` to the
   evaluation `switch` and to the missing-input `switch` after it. Build the
   native trigger from the Python object, by class name, in the trigger
   converter in `cpp/propagation/uncoupled_py.cpp`. Name the input in the
   `switch` in `cpp/propagation/control_loop.cpp`.

## Rust

9. **Class and binding.** Add the struct and a variant of `Trigger` to
   `state_machine.rs`, re-export it in `lib.rs`, and in `obc_py.rs` add the
   binding class, its arm in `extract_trigger` and its `add_class` line.
   Export it in the `__init__.py` files.
10. **Compile and evaluate.** In `rust/hardware/OBC_subsystem/runtime.rs`, add
    the arm that emits the opcode and the arms in the evaluation `match` and
    the missing-input `match`. Build the trigger by class name in
    `extract_obc_trigger` in
    `rust/propagation/coupled_propagators/control_loop_py.rs`, and name the
    input in `unavailable_signal` in `control_loop.rs`.

## Tests and docs

11. Add native tests under `GenADCS/tests/backends/{python,cpp,rust}/hardware/OBC_subsystem/`.
    Extend `test_obc_conditions_conformance.py` and
    `test_unavailable_conditions.py` in
    `GenADCS/tests/conformance/hardware/OBC_subsystem/` with a case where the
    condition fires at a time worked out by hand and one where its input is
    missing. Add it to `GenADCS/tests/differential/hardware/test_obc_state_machine_parity.py`.
    Update the [OBC guide](../backends/hardware/obc_subsystem.md).

## If you forget a step

| Forgotten step | What happens | Loud or silent |
|---|---|---|
| Regenerate after editing the specification | Generated files are stale | Loud: `test_compiled_tables_match_the_specification` |
| A gap or repeat in the codes | The generator stops | Loud: `ValueError` |
| Export in `__all__` | Setup rejects the class | Loud: `NotImplementedError` (`Unsupported OBC trigger`) |
| Compile branch | Setup stops | Loud: `unsupported condition trigger` on all three |
| Evaluate branch | The run stops when the condition is evaluated. A condition that has a branch still gives unknown when its input is missing | Loud: `unknown OBC condition opcode`, as a `ValueError` in Python and C++ and as a panic (`unreachable!`) in Rust |
| Missing-input branch | An unknown result is attributed to the wrong input, or to none | Silent |
| Name-keyed converter (C++ `uncoupled_py.cpp`, Rust `control_loop_py.rs`) | Setup stops when a simulation uses the trigger | Loud: `unsupported Trigger` / `unsupported trigger type` |
| `unavailable_signal` and the C++ input `switch` | The error for a missing input says `condition input` instead of naming it | Silent |
| `format_trigger` | The diagram shows the bare class name | Silent |
| Conformance case with a missing input | The three backends may disagree on unknown | Silent |
