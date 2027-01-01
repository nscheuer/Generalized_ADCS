---
myst:
  html_meta:
    description: "How GenADCS works: one Python model, three simulation backends (Python, C++, Rust), with diagrams and runnable examples."
---

# Learning GenADCS

GenADCS simulates a spacecraft's orbit and attitude together with its attitude
determination and control system (ADCS). You describe the spacecraft once, in
Python, and choose where the simulation runs:

- **Python**: Numba-compiled, easy to read and step through;
- **C++** and **Rust**: native cores for long or repeated runs.

All three take the same model and return the same `SimulationResult`.

```{image} /_static/diagrams/backend_switching-light.svg
:class: only-light
:alt: Your model goes into simulate(), which dispatches to the Python, C++ or Rust backend; all three return a SimulationResult.
```

```{image} /_static/diagrams/backend_switching-dark.svg
:class: only-dark
:alt: Your model goes into simulate(), which dispatches to the Python, C++ or Rust backend; all three return a SimulationResult.
```

## Quickstart

Every simulation has the same five parts: a **satellite**, an **environment**
and **dynamics** (which forces and torques act), an initial **state**, and a
**solver**. Then `simulate()` runs them on the backend you pick.

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/quickstart.py
:language: python
:start-at: import sys
```

Run it from the repository root, once per backend:

```console
$ python GenADCS/examples/learning_genadcs/quickstart.py
Python: 22,709 samples
final attitude quaternion: [ 0.746253 -0.434755  0.003847  0.504063]
$ python GenADCS/examples/learning_genadcs/quickstart.py C
C: 22,709 samples
final attitude quaternion: [ 0.746253 -0.434755  0.003847  0.504063]
$ python GenADCS/examples/learning_genadcs/quickstart.py Rust
Rust: 22,709 samples
final attitude quaternion: [ 0.746253 -0.434755  0.003847  0.504063]
```

The three backends agree to the printed precision. The C++ and Rust backends
need a native build first; see {doc}`/local_build`.

:::{admonition} Backend names are case-sensitive
:class: tip

`simulate()` accepts `"Python"`, `"C"` (or `"cpp"`) and `"Rust"` (or `"rust"`).
Any other name, including lowercase `"python"`, raises `ValueError` with the
list of valid names.
:::

## What's in this section

```{toctree}
:maxdepth: 1

backend_architecture
simulation_setup
building_a_satellite
simple_control_loop
simulation_loop
state_machines
solvers_and_propagators
saving_results
plotting_results
viewer
constellations
monte_carlo_simulations
```

Mission-specific examples will be added under `docs/source/learning_genadcs/examples/`.
Every script referenced on these pages lives in
[`GenADCS/examples/learning_genadcs/`](https://github.com/nscheuer/Generalized_ADCS/tree/main/GenADCS/examples/learning_genadcs),
written to run on all three backends. For the full class reference, see
{doc}`/backends/index`.
