# Uniform Noise

## Mathematical Model

Additive uniform noise on a closed interval $[a, b]$ ($a \le b$) is distributed as:

$$
w_i \sim \mathcal{U}(a, b), \qquad \mathbf{y} = \mathbf{x} + \mathbf{w}
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.noise.uniform_noise
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
No standalone C++ class is defined for ``UniformNoise``.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct GenADCS::noise::uniform_noise::UniformNoise

   Configuration for additive uniform noise on a closed interval.

   :field lower: ``f64`` — Lower bound of the uniform interval.
   :field upper: ``f64`` — Upper bound of the uniform interval.

.. describe:: fn UniformNoise::new(lower: f64, upper: f64) -> Result<Self, &'static str>

   Construct a ``UniformNoise`` configuration with finite bounds ``lower <= upper``.
```
:::

::::
