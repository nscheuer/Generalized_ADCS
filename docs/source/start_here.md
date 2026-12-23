# Follow a simulation through the code

Run `python GenADCS/examples/quickstart.py` from an installed checkout.
The [quickstart walkthrough](learning_genadcs/index.md) uses the same script.
Pass `C` or `Rust` as the last argument to run a built native backend.
See [frames, units and glossary](CONVENTIONS.md) to interpret the result.

## One coupled run

```text
simulate()
  ├─ Validate the configuration and prepare models
  ├─ Initialize modes, masks, estimates and commands at t = 0
  ├─ Repeat until the end time
  │  ├─ Propagate with the held commands
  │  ├─ On due ticks, step the on-board computer, then ADCS modes
  │  ├─ On an ADCS tick, sample sensors → update estimates → command actuators
  │  └─ On a recording tick, save a row
  └─ Assemble the requested fields into SimulationResult
```

The on-board computer sees the **previous estimate**. A mode switch can
change which sensors sample and which estimator and controller run on this
same tick. For example, with a 0.25 s step, `adcs.N=4` and
`ResultsFormat.N=20`, the controller updates five times between saved rows.
Changing the recording interval does not schedule extra control updates.

## Source map

Paths below start at `GenADCS/backends/`. Follow one column for a coupled
Runge–Kutta (RK4) run. Each backend calls `shared/validation.py` during
setup and returns the common result type in
`shared/simulationresult/simulationresult.py`.

| Task | Python | C++ | Rust |
|---|---|---|---|
| Prepare inputs and return results | `python/simulate.py` | `cpp/simulate.py` | `rust/simulate.py` |
| Advance the state | `python/propagation/coupled_propagators/coupled_rk4_propagator.py` | `cpp/propagation/coupled_propagators/integrate.cpp` | `rust/propagation/coupled_propagators/integrate.rs` |
| Apply modes and masks | `python/propagation/_control_loop.py` | `cpp/propagation/control_loop.cpp` | `rust/propagation/coupled_propagators/control_loop.rs` |
| Sample sensors | `python/hardware/ADCS_subsystem/sensors/sensor_sampling.py` | `cpp/propagation/attitude_propagators/simulation_sampling.cpp` | `rust/propagation/coupled_propagators/simulation_sampling.rs` |
| Update estimates | `python/propagation/coupled_propagators/_estimator_tick.py` | `cpp/propagation/attitude_propagators/simulation_sampling.cpp` | `rust/propagation/coupled_propagators/simulation_sampling.rs` |
| Compute commands | `python/hardware/ADCS_subsystem/controllers/runtime.py` | `cpp/hardware/ADCS_subsystem/controllers/runtime.cpp` | `rust/hardware/ADCS_subsystem/controllers/runtime.rs` |

For the individual calls see the [loop walkthrough](learning_genadcs/simulation_loop.md).
To extend a reference direction, follow the
[goal checklist](contributing/adding_a_goal.md). The
[code layout](contributing/code_layout.md) lists the other checklists and
the files whose path differs between backends.
