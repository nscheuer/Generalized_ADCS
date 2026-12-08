# Scale-Factor Error (`scale_factor_error`)

The `scale_factor_error` module models a fractional gain error of a sensor across Python (`scale_factor_error.py`), C++ (`scale_factor_error.hpp`), and Rust (`scale_factor_error.rs`).

## Mathematical Model

Given a fractional error $f \in \mathbb{R}$ (for example $0.01$ for a 1 % gain error) and a nominal measurement vector $\mathbf{y}_{\text{nom}} \in \mathbb{R}^n$, the measurement is:

$$
\mathbf{y} = (1 + f)\,\mathbf{y}_{\text{nom}}
$$

Pass it as the `bias` of a sensor, for example `Gyroscope(..., bias=ScaleFactorError(0.01))`. The factor multiplies the ideal value before bias, noise and saturation; the recorded `*_clean` reading does not contain it. The fraction must be finite and greater than $-1$, so the gain $1 + f$ is positive, as 0.2.2 required of `scale_factor`.

---

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.bias.scale_factor_error
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::bias

.. cpp:struct:: ScaleFactorError : Bias

   Fractional gain error model defined in ``GenADCS/backends/cpp/bias/scale_factor_error.hpp``.

   .. cpp:function:: explicit ScaleFactorError(double fraction)

      Construct a scale-factor model (0.01 is a 1 % gain error).

   .. cpp:member:: double fraction

      Fractional scale-factor error.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub struct ScaleFactorError

   Multiplicative scale-factor error, defined in ``GenADCS/backends/rust/bias/scale_factor_error.rs``.

   :field fraction: ``f64`` — Fractional scale-factor error.

   .. describe:: pub fn new(fraction: f64) -> Result<Self, &'static str>

      Construct a new ``ScaleFactorError``, returning an error if ``fraction`` is not finite.

   .. describe:: pub fn to_bias(&self, length: usize) -> Bias

      The model record a ``length``-output sensor owns.

   .. describe:: pub fn apply(&self, values: &[f64]) -> Vec<f64>

      Multiply each element of ``values`` by ``1 + fraction``.
```
:::

::::
