# Adding a pointing goal

Start with an existing goal that takes similar inputs. For an orbit-relative
direction, trace `NadirGoal` and `GOAL_NADIR` from the repository root.

```sh
git grep -nE 'NadirGoal|GOAL_NADIR' -- GenADCS/backends
```

Paths in the checklist start at `GenADCS/backends/`. Each backend has a
`hardware/ADCS_subsystem/` directory.

1. **Specify the reference.** Define inputs, frames, units, boresight, roll,
   target rate and behavior for degenerate inputs. Implement the Python
   class under `python/hardware/ADCS_subsystem/goals/`. Export it in that directory's
   `__init__.py` and `python/__init__.py`.
2. **Register the goal.** Add a distinct integer kind to the `goals` table in
   `tools/runtime_spec.json` at the repository root, run
   `python tools/generate_runtime_spec.py` and commit all generated files. The
   generated `GOAL_*` name is the only spelling of the code; compare against it,
   never against the integer. Add a typed record to
   `shared/goal_records.py`. Reuse an existing record when its fields match.
   All three simulators accept the exact exported classes. A Python subclass
   cannot install a new reference law by overriding `reference()`. Constructors
   resolve defaults before registration. Every field must exist, including
   fields whose value may be `None`. In
   `python/hardware/ADCS_subsystem/state_machine.py`, pack the record and
   add the numerical branch to `evaluate_goal`. Check both direct references
   and mode changes.
3. **Add the native implementations.** In `cpp/hardware/ADCS_subsystem/goals/` add the header
   and implementation, register the binding in `goals_py.cpp` and include
   new sources in `cpp/CMakeLists.txt`. Update `cpp/hardware/ADCS_subsystem/state_machine.hpp`,
   `cpp/hardware/ADCS_subsystem/state_machine.cpp` and the conversion in
   `cpp/propagation/uncoupled_py.cpp`.
   In `rust/hardware/ADCS_subsystem/goals/`, add the implementation, `mod.rs` export and
   `goals_py.rs` binding. Check `rust/hardware/ADCS_subsystem/state_machine.rs` and
   `rust/propagation/coupled_propagators/control_loop_py.rs`. Update both
   native `goals/__init__.py` exports.
4. **Check setup and replay.** Extend the record tests and update
   `shared/simulationresult/configuration/satellite_codec.py`. Save and
   reload an example, then check its reference again.
5. **Test the geometry independently.** Add a known direction and rate in
   `GenADCS/tests/conformance/hardware/ADCS_subsystem/`. See
   `test_quaternionpd_and_goals_simulate.py` for a controller-level check.
   Extend `GenADCS/tests/differential/hardware/ADCS_subsystem/test_goals.py`
   for three-backend agreement and update the [goals guide](../backends/hardware/goals.md).
