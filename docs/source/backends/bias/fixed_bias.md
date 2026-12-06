# Fixed Bias (`fixed_bias`)

The `fixed_bias` module models a constant, time-invariant scalar additive bias across Python (`fixed_bias.py`), C++ (`fixed_bias.hpp`), and Rust (`fixed_bias.rs`).

## Mathematical Model

Given a constant scalar bias $b \in \mathbb{R}$ and a nominal measurement vector $\mathbf{y}_{\text{nom}} \in \mathbb{R}^n$, the biased measurement is:

$$
\mathbf{y} = \mathbf{y}_{\text{nom}} + b\,\mathbf{1}_n
$$

Pass it as the `bias` of a sensor, for example `Gyroscope(..., bias=FixedBias(1e-3))`; it gives the same readings as the constant vector `np.full(3, 1e-3)`.

---

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.bias.fixed_bias
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::bias

.. cpp:struct:: FixedBias : Bias

   Constant additive sensor bias model defined in ``GenADCS/backends/cpp/bias/fixed_bias.hpp``.

   .. cpp:function:: explicit FixedBias(double value)

      Construct a fixed bias model with a constant scalar value.

   .. cpp:member:: double value

      Constant scalar bias value.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub struct FixedBias

   Constant additive bias applied to a measurement, defined in ``GenADCS/backends/rust/bias/fixed_bias.rs``.

   :field value: ``f64`` — Constant scalar bias value.

   .. describe:: pub fn new(value: f64) -> Result<Self, &'static str>

      Construct a new ``FixedBias``, returning an error if ``value`` is not finite.

   .. describe:: pub fn to_bias(&self, length: usize) -> Bias

      The model record a ``length``-output sensor owns.

   .. describe:: pub fn apply(&self, values: &[f64]) -> Vec<f64>

      Add the constant bias to each element of ``values``.
```
:::

::::
