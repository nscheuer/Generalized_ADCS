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
2. **Connect the state machine.** In `python/hardware/ADCS_subsystem/state_machine.py`, assign
   a distinct kind, pack the goal parameters and add the numerical branch
   to `evaluate_goal`. Check both direct references and mode changes.
3. **Add the native implementations.** In `cpp/hardware/ADCS_subsystem/goals/` add the header
   and implementation, register the binding in `goals_py.cpp` and include
   new sources in `cpp/CMakeLists.txt`. Update `cpp/hardware/ADCS_subsystem/state_machine.hpp`,
   `cpp/hardware/ADCS_subsystem/state_machine.cpp` and the conversion in
   `cpp/propagation/uncoupled_py.cpp`.
   In `rust/hardware/ADCS_subsystem/goals/`, add the implementation, `mod.rs` export and
   `goals_py.rs` binding. Check `rust/hardware/ADCS_subsystem/state_machine.rs` and
   `rust/propagation/coupled_propagators/control_loop_py.rs`. Update both
   native `goals/__init__.py` exports.
4. **Check setup and replay.** Update `shared/validation.py` and
   `shared/simulationresult/configuration/satellite_codec.py`. Save and
   reload an example, then check its reference again.
5. **Test the geometry independently.** Add a known direction and rate in
   `GenADCS/tests/conformance/hardware/ADCS_subsystem/`. See
   `test_quaternionpd_and_goals_simulate.py` for a controller-level check.
   Extend `GenADCS/tests/differential/hardware/ADCS_subsystem/test_goals.py`
   for three-backend agreement and update the [goals guide](../backends/hardware/goals.md).
