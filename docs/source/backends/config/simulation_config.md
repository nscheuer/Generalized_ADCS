# Simulation Configuration (`simulation_config`)

The `SimulationConfig` class stores configuration values. Pass the satellite, environment, dynamics, initial state and solver separately to `simulate()`. Its `backend` is a stored label, `"Python"`, `"C"` or `"Rust"`; any other value raises `ValueError`. It does not select the backend of `simulate()`, which takes its own `backend` argument.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.config.simulation_config
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::config

.. cpp:class:: SimulationConfig

   Stored simulation configuration holding a backend label.

   .. cpp:function:: explicit SimulationConfig(std::string backend = "Python")

      Construct a SimulationConfig with the given backend name.

   .. cpp:function:: const std::string &backend() const noexcept

      Get the configured backend name.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: enum SimulationBackend

   Backend selection for simulation execution (``Python``, ``C``, ``Rust``).

.. describe:: fn SimulationBackend::parse(value: &str) -> Result<Self, &'static str>

   Parse a backend identifier string into a ``SimulationBackend``.

.. describe:: fn SimulationBackend::as_str(self) -> &'static str

   Return the canonical string representation of the backend.

.. describe:: struct SimulationConfig

   Stored simulation configuration holding a backend label and epoch.

   :field backend: ``String`` — Canonical execution backend name.
   :field julian_date: ``f64`` — Initial simulation epoch as a Julian date.

.. describe:: fn SimulationConfig::new(backend: &str, julian_date: f64) -> Result<Self, &'static str>

   Create a new ``SimulationConfig``, validating the backend identifier.
```

:::

::::
