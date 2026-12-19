# Propagation Backends

The `propagation` domain provides orbital, attitude, and coupled 6-DOF numerical integrators, along with uncoupled simulation orchestration, sensor sampling, and closed-loop control execution across Python, C++, and Rust.

```{image} /_static/diagrams/solvers_propagators-light.svg
:class: only-light
:alt: Which propagators the coupled and split solvers use.
```

```{image} /_static/diagrams/solvers_propagators-dark.svg
:class: only-dark
:alt: Which propagators the coupled and split solvers use.
```

Each step of every propagator runs the same closed-loop sequence:

```{image} /_static/diagrams/simulation_loop-light.svg
:class: only-light
:alt: Each step propagates the state, samples sensors and updates the estimator on ADCS ticks, runs the state machines and controller, and records on record ticks.
```

```{image} /_static/diagrams/simulation_loop-dark.svg
:class: only-dark
:alt: Each step propagates the state, samples sensors and updates the estimator on ADCS ticks, runs the state machines and controller, and records on record ticks.
```

See {doc}`/learning_genadcs/simulation_loop` for the clocks and recording options.

For repeated standalone `step()` calls, pass the returned state to the next
call. The orbit retains the small fraction of a second lost when rounding
its UTC Julian date. Near modern dates, two adjacent representable dates are
about 40 microseconds apart. Shorter steps may display the same date before
the accumulated time advances it. Changing `julian_date` to a different
value starts a new sequence. The saved simulation configuration preserves
the remainder. A bare `State.to_record()` omits time, so `from_record()`
starts from the date you supply.

```{toctree}
:maxdepth: 2

uncoupled
attitude_propagators
orbital_propagators
coupled_propagators
```

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Control Loop <../python_reference/propagation/_control_loop>
Propagator <../python_reference/propagation/propagator>
```

<!-- Python module pages: generated end -->
