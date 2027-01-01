# Code layout

Read this page before one of the checklists for adding a built-in type. It
says where each backend keeps the code for one task, how the shared integer
codes are generated, and where each kind of test goes. Paths start at
`GenADCS/backends/` unless they start with `tools/` or `GenADCS/tests/`.

## One domain tree, three times

`python/`, `cpp/` and `rust/` each hold the same directories: `bias`,
`config`, `dynamics`, `environment`, `hardware`, `helpers`, `noise`,
`propagation`, `solver` and `state`, plus `simulate.py` and
`simulate_constellation.py`. A class in
`python/hardware/ADCS_subsystem/goals/` has its counterpart in the same
directory under `cpp/` and `rust/`.

`shared/` is Python used by all three: setup records (`sensor_records.py`,
`goal_records.py`, `controller_records.py`, `estimator_records.py`,
`actuator_records.py`), validation (`validation.py`, `onboard_inputs.py`,
`magnetic_setup.py`), results (`simulationresult/`), plotting and the viewer.
The C++ and Rust simulators call these Python helpers once during setup and
read the records they return.

A few tasks do not sit at the same path in every backend.

| Task | Python | C++ | Rust |
|---|---|---|---|
| Forces, torques, environment inputs per step | `python/propagation/coupled_propagators/_coupled_dynamics.py` | `cpp/propagation/coupled_propagators/_coupled_dynamics.cpp`, set up by `_coupled_dynamics.py` | `rust/propagation/coupled_propagators/_coupled_dynamics.rs`, set up by `_coupled_dynamics.py` and `_coupled_dynamics_py.rs` |
| Sample sensors | `python/hardware/ADCS_subsystem/sensors/sensor_sampling.py` | `cpp/propagation/coupled_propagators/sensor_sampling.cpp` | `rust/propagation/coupled_propagators/sensor_sampling_py.rs` and `simulation_sampling.rs` |
| Run the estimator on a sensor tick | `python/propagation/coupled_propagators/_estimator_tick.py` | `cpp/propagation/attitude_propagators/simulation_sampling.cpp` | `rust/propagation/coupled_propagators/simulation_sampling.rs` |
| Modes, masks and the control step | `python/propagation/_control_loop.py` | `cpp/propagation/control_loop.cpp` | `rust/propagation/coupled_propagators/control_loop.rs` |
| Convert Python objects for the control loop | not needed | `cpp/propagation/uncoupled_py.cpp` | `rust/propagation/coupled_propagators/control_loop_py.rs` |
| Split (separate orbit and attitude) solver | `python/propagation/uncoupled.py` | `cpp/propagation/uncoupled.cpp` | `rust/propagation/separate_solver.rs` |

The [simulation loop page](../learning_genadcs/simulation_loop.md) follows
one run through the tick order and names the Python functions for each step.

## Bindings

- **C++.** A module is `name.hpp`, `name.cpp`, `name_py.cpp` (pybind11) and a
  `name.py` shim that re-exports the compiled class. Only `name_py.cpp` may
  use Python or pybind11 types. Several bindings share one extension: a
  `module_py.cpp` (for example `cpp/hardware/ADCS_subsystem/module_py.cpp`)
  declares and calls one `bind_...` function per class. List new sources,
  bindings and tests in `cpp/CMakeLists.txt`. A source file can be listed in
  more than one target there, so search for a neighbouring file name and add
  yours in each place.
- **Rust.** A module is `name.rs` and `name_py.rs` (PyO3). The directory's
  `mod.rs`, or the crate's `lib.rs`, declares both and adds the class to the
  Python module. Crates are members of the workspace in `rust/Cargo.toml`,
  and `rust/build_extensions.sh` builds and installs the extensions.
- **Python.** Export the class in its directory's `__init__.py` and in the
  package `__init__.py` files above it that list its neighbours. Hardware and
  environment classes are also listed in `python/__init__.py`. The `cpp/` and
  `rust/` packages have matching `__init__.py` export lists.

## Generated codes

`tools/runtime_spec.json` at the repository root holds the integer codes and
widths that the three backends must share: sensor kinds and widths, goal,
controller and estimator kinds, magnetic and atmosphere model kinds, OBC
condition and FDIR monitor codes, state offsets and the Earth constants.
After editing it, run

```sh
python tools/generate_runtime_spec.py
python tools/generate_runtime_spec.py --check
```

and commit the generated files with the specification. They are
`shared/_runtime_spec.py`, `runtime_codes.{hpp,rs}`, `state_layout.{hpp,rs}`
and `sensor_layout.{hpp,rs}` for the ADCS,
`condition_codes.{hpp,rs}` under `hardware/OBC_subsystem/`,
`earth_constants.{hpp,rs}` under `helpers/`, and
`rust/propagation/coupled_propagators/control_mask.rs`. The last one is
generated from `shared/simulationresult/field_specs.py`, so also regenerate
after changing a control field there. Never edit a generated file.

Keep existing codes unchanged. Compare against the generated names
(`SENSOR_GNSS`, `GOAL_NADIR`, `EST_MEKF`), never against the integer.
`GenADCS/tests/backends/shared/test_runtime_spec.py` fails when a generated
file is out of date and when a backend source compares a variable named
`kind`, `code` or `policy` with an integer literal, including a literal on
the left of `in` (`7 in code`). The scan does not see every form. For
example it misses a table that returns the literal for a class name.

## Tests

| Directory under `GenADCS/tests/` | Purpose | Run by |
|---|---|---|
| `backends/python/`, `backends/shared/` | Python implementation and shared helpers | pytest |
| `backends/cpp/` | Native C++ API, without Python | CTest |
| `backends/rust/` | Native Rust API | `cargo test` |
| `bindings/` | Conversion between Python and the native API | pytest |
| `conformance/` | The same public behavior on every backend, against an independent value | pytest |
| `differential/` | Backend results compared with each other for the same inputs | pytest |

- pytest collects any `test_*.py`. Keep the file in the directory that
  mirrors the source path.
- A C++ test is built only when `cpp/CMakeLists.txt` names it. Most are
  entries in a `foreach(component ...)` list that builds
  `test_<component>.cpp`. Others have their own `add_executable` and
  `add_test`.
- A Rust test file lives under `GenADCS/tests/backends/rust/` and runs only
  when the crate includes it with `#[cfg(test)]`, a `#[path = "..."]`
  attribute and a `mod` line, in `lib.rs` or the directory's `mod.rs`.

Run `just -f build.python.just test`, `just -f build.cpp.just test` and
`just -f build.rust.just test`. The conformance and differential suites need
the C++ and Rust extensions built from the same checkout.

## The three backends stay equal

A built-in type is finished when all three backends accept it, give the same
numbers and reject the same invalid inputs. Python is the reference
implementation. The numerical loop stays in Numba kernels in Python, in
`name.cpp` in C++ and in `name.rs` in Rust. A Python callback, or a binding
type, inside the loop is a defect. The backends agree only for the cases
written into the conformance and differential tests, so add your type there.

## Checklists

- [Adding a sensor](adding_a_sensor.md)
- [Adding a pointing goal](adding_a_goal.md)
- [Adding a controller](adding_a_controller.md)
- [Adding an attitude estimator](adding_an_estimator.md)
- [Adding a force or torque model](adding_a_force_or_torque.md)
- [Adding an environment model](adding_an_environment_model.md)
- [Adding an output field](adding_an_output_field.md)
- [Adding an OBC condition](adding_an_obc_condition.md)
