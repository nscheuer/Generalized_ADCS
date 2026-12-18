# Simulate Constellation

`GenADCS.backends.python.simulate_constellation`

The API below is generated from the module and function docstrings, including any equations they contain.

`model_satellites` is one model satellite (broadcast), or one per state with `None` for "no model"; see {ref}`the model satellite <model-satellite>`.

Coupled RK4 advances the fleet together. DOP853 and split solvers run one
complete simulation per satellite in input order on Python, C++ and Rust.
All members share the initial epoch and output interval. Each member keeps
its own sensor schedule, model and noise seed.

Python checks the whole fleet's estimator configurations before the first
member starts. Give each member one subsystem attitude estimator. Use
coupled RK4 when Python callbacks need to run in chronological order across
the fleet.

## API

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.simulate_constellation
   :members:
   :undoc-members: false
   :show-inheritance:
   :no-index:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. automodule:: GenADCS.backends.cpp.simulate_constellation
   :members:
   :undoc-members: false
   :show-inheritance:
   :no-index:
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. automodule:: GenADCS.backends.rust.simulate_constellation
   :members:
   :undoc-members: false
   :show-inheritance:
   :no-index:
```

:::

::::
