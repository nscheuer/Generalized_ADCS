# Flicker Noise

## Mathematical Model

Flicker ($1/f$ or pink) noise is characterized by a power spectral density inversely proportional to frequency $f$, parameterized by a characteristic amplitude $A$:

$$
S(f) \propto \frac{A^2}{f}
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.noise.flicker_noise
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
No standalone C++ class is defined for ``FlickerNoise``.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct GenADCS::noise::flicker_noise::FlickerNoise

   Configuration for flicker noise.

   :field amplitude: ``f64`` — Characteristic flicker noise amplitude.

.. describe:: fn FlickerNoise::new(amplitude: f64) -> Self

   Construct a ``FlickerNoise`` configuration.
```
:::

::::
