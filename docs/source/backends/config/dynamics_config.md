# Dynamics Configuration (`dynamics_config`)

The `dynamics_config` module groups the active force and torque model collections used to evaluate spacecraft translational and rotational dynamics:

$$
\mathbf{F}_{\text{total}} = \sum_{i} \mathbf{F}_i, \qquad \boldsymbol{\tau}_{\text{total}} = \sum_{j} \boldsymbol{\tau}_j
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.config.dynamics_config
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::config

.. cpp:class:: template <typename Force, typename Torque = Force> BasicDynamicsConfig

   Configured force and torque model collections for a simulation.

   .. cpp:member:: std::vector<Force> forces

      Force model instances.

   .. cpp:member:: std::vector<Torque> torques

      Torque model instances.

.. cpp:type:: DynamicsConfig = BasicDynamicsConfig<double>

   Default DynamicsConfig using double-precision values.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct DynamicsConfigCore

   Native summary of configured force and torque model kinds.

   :field force_model_kinds: ``Vec<String>`` — Names of configured force model kinds.
   :field torque_model_kinds: ``Vec<String>`` — Names of configured torque model kinds.

.. describe:: fn DynamicsConfigCore::new(force_model_kinds: Vec<String>, torque_model_kinds: Vec<String>) -> Self

   Create a new ``DynamicsConfigCore`` from force and torque model kind lists.
```

:::

::::
