# Gauss-Markov Noise

## Mathematical Model

A first-order Gauss-Markov process with steady-state standard deviation $\sigma$ and correlation time $\tau > 0$ evolves in discrete time $\Delta t$ as:

$$
x_{k+1} = e^{-\Delta t / \tau} x_k + \sigma \sqrt{1 - e^{-2 \Delta t / \tau}}\, z_k, \qquad z_k \sim \mathcal{N}(0, 1)
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.noise.gauss_markov_noise
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
No standalone C++ class is defined for ``GaussMarkovNoise``.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct GenADCS::noise::gauss_markov_noise::GaussMarkovNoise

   Configuration for first-order Gauss-Markov noise.

   :field standard_deviation: ``f64`` — Steady-state standard deviation.
   :field correlation_time: ``f64`` — Correlation time constant in seconds.

.. describe:: fn GaussMarkovNoise::new(standard_deviation: f64, correlation_time: f64) -> Self

   Construct a ``GaussMarkovNoise`` configuration.
```
:::

::::
