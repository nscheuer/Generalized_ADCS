# Quantization Noise

## Mathematical Model

Quantization with step size $\Delta \ge 0$ rounds each component to the nearest integer multiple of $\Delta$, producing bounded quantization error $e_i \in [-\Delta/2, \Delta/2]$:

$$
y_i = \Delta \operatorname{round}\!\left(\frac{x_i}{\Delta}\right)
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.noise.quantization_noise
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
No standalone C++ class is defined for ``QuantizationNoise``.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct GenADCS::noise::quantization_noise::QuantizationNoise

   Configuration for bounded-step quantization noise.

   :field step_size: ``f64`` — Quantization step size.

.. describe:: fn QuantizationNoise::new(step_size: f64) -> Result<Self, &'static str>

   Construct a ``QuantizationNoise`` configuration with a finite non-negative ``step_size``.
```
:::

::::
