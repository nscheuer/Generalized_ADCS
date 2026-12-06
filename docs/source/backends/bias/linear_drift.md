# Linear Drift (`linear_drift`)

The `linear_drift` module models an additive scalar bias that grows linearly with time across Python (`linear_drift.py`), C++ (`linear_drift.hpp`), and Rust (`linear_drift.rs`).

## Mathematical Model

Given an initial bias $b_0 \in \mathbb{R}$, a drift rate $\dot{b}$ (in units of $\text{bias} / \text{s}$) and elapsed time $t \ge 0$ seconds, the biased measurement is:

$$
\mathbf{y} = \mathbf{y}_{\text{nom}} + \left(b_0 + \dot{b}\,t\right)\mathbf{1}_n
$$

Pass it as the `bias` of a sensor, for example `Gyroscope(..., bias=LinearDrift(rate=2e-6, initial_value=1e-3))`; `simulate()` then advances the drift once per sensor tick.

---

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.bias.linear_drift
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::bias

.. cpp:struct:: LinearDrift : Bias

   Linearly drifting sensor bias model defined in ``GenADCS/backends/cpp/bias/linear_drift.hpp``.

   .. cpp:function:: explicit LinearDrift(double rate, double initial_value = 0.0)

      Construct a drifting bias model with a rate per second and initial value.

   .. cpp:member:: double rate

      Drift rate in sensor output units per second.

   .. cpp:member:: double initial_value

      Initial scalar bias value.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub struct LinearDrift

   Additive bias that grows linearly with elapsed time, defined in ``GenADCS/backends/rust/bias/linear_drift.rs``.

   :field rate: ``f64`` — Drift rate in sensor output units per second.
   :field initial_value: ``f64`` — Initial scalar bias value.

   .. describe:: pub fn new(rate: f64, initial_value: f64) -> Result<Self, &'static str>

      Construct a new ``LinearDrift``, returning an error if a value is not finite.

   .. describe:: pub fn to_bias(&self, length: usize) -> Bias

      The model record a ``length``-output sensor owns.

   .. describe:: pub fn apply(&self, values: &[f64], elapsed_seconds: f64) -> Result<Vec<f64>, &'static str>

      Add ``initial_value + rate * elapsed_seconds`` to each element of ``values``.
```
:::

::::
